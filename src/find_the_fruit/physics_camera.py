"""RGB and optical depth from live PhysX collision geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
import torch
from numba import njit
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from trimesh.creation import icosphere

from .assets import TEXTURES_DIR
from .domain_randomization import BACKGROUND_TEXTURES, DomainConditions

if TYPE_CHECKING:
    from .find_the_fruit_env import FindTheFruitEnv


@njit
def rasterize(points, faces, color, intrinsics, clip, rgb, depth):
    """Z-buffer projected triangles using perspective-correct optical depth."""
    height, width = depth.shape
    for face in faces:
        p = points[face]
        if p[:, 2].min() < clip[0] or p[:, 2].min() > clip[1]:
            continue
        x = intrinsics[0, 0] * p[:, 0] / p[:, 2] + intrinsics[0, 2]
        y = intrinsics[1, 1] * p[:, 1] / p[:, 2] + intrinsics[1, 2]
        denominator = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(denominator) < 1e-8:
            continue
        for j in range(
            max(0, int(np.floor(y.min()))), min(height, int(np.ceil(y.max())) + 1)
        ):
            for i in range(
                max(0, int(np.floor(x.min()))), min(width, int(np.ceil(x.max())) + 1)
            ):
                a = (
                    (y[1] - y[2]) * (i + 0.5 - x[2]) + (x[2] - x[1]) * (j + 0.5 - y[2])
                ) / denominator
                b = (
                    (y[2] - y[0]) * (i + 0.5 - x[2]) + (x[0] - x[2]) * (j + 0.5 - y[2])
                ) / denominator
                c = 1 - a - b
                if min(a, b, c) >= 0:
                    z = 1 / (a / p[0, 2] + b / p[1, 2] + c / p[2, 2])
                    if z <= clip[1] and z < depth[j, i]:
                        depth[j, i] = z
                        rgb[j, i] = color


def tensor_array(t):
    return t.detach().cpu().numpy()


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True).as_matrix()


def link_surfaces(env):
    """Construct a convex silhouette of each link from its own USD mesh points."""
    stage = env.sim.get_initial_stage()
    root = stage.GetPrimAtPath(env.scene.env_prim_paths[0] + "/mybuddy")
    transforms = UsdGeom.XformCache()
    surfaces = []
    bodies = env._robot.body_names
    grouped = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        parent = prim.GetParent()
        while parent and parent != root and parent.GetName() not in bodies:
            parent = parent.GetParent()
        if not parent or parent.GetName() not in bodies:
            continue
        matrix = np.asarray(transforms.ComputeRelativeTransform(prim, parent)[0])
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        grouped.setdefault(parent.GetName(), []).append(
            points @ matrix[:3, :3] + matrix[3, :3]
        )
    for name, arrays in grouped.items():
        points = np.unique(np.vstack(arrays), axis=0)
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 3:
            continue
        hull = ConvexHull(points)
        indices, faces = np.unique(hull.simplices, return_inverse=True)
        surfaces.append((bodies.index(name), points[indices], faces.reshape(-1, 3)))
    if not surfaces:
        raise ValueError("no robot link geometry found in the USD scene")
    return surfaces


class PhysicsCamera:
    """Pinhole camera with the benchmark calibration and a collision-mesh renderer."""

    def __init__(self, env: FindTheFruitEnv):
        self.env = env
        cfg = env.cfg.tiled_camera
        self.width, self.height = cfg.width, cfg.height
        if cfg.spawn is None:
            raise ValueError("physics camera requires a configured pinhole camera")
        self.clip = tuple(cfg.spawn.clipping_range)
        focal = self.width * cfg.spawn.focal_length / cfg.spawn.horizontal_aperture
        self.k = np.array(
            [[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1]]
        )
        self.optical = rotation(cfg.offset.rot) @ np.diag([1.0, -1.0, -1.0])
        self.textures = {}
        if env.domain_conditions is not None:
            for name in BACKGROUND_TEXTURES:
                with Image.open(TEXTURES_DIR / name) as image:
                    self.textures[name] = np.asarray(image.convert("RGB").resize((256, 256)))
        n = env.num_envs

        def batch(value):
            return torch.as_tensor(
                value, device=env.device, dtype=torch.float32
            ).repeat(n, 1)

        self.pos_w = env.scene.env_origins + batch(cfg.offset.pos)
        self.quat_w_opengl = batch(cfg.offset.rot)
        self.quat_w_ros = batch(
            Rotation.from_matrix(self.optical).as_quat(scalar_first=True)
        )
        self.intrinsic_matrices = batch(self.k.reshape(-1)).reshape(n, 3, 3)
        sphere = icosphere(subdivisions=2, radius=0.03)
        self.sphere = sphere.vertices, sphere.faces
        self.links = link_surfaces(env)
        self.plants = []
        for stalk in env.deformable_objects_list:
            view = stalk.root_physx_view
            tets = tensor_array(view.get_element_indices())[0].reshape(-1, 4)
            faces = tets[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
            unique, counts = np.unique(
                np.sort(faces, axis=1), axis=0, return_counts=True
            )
            self.plants.append((view, unique[counts == 1].astype(np.int64)))
        # PhysX resets the simulation tetrahedra immediately, but updates the
        # derived collision mesh only on the next physics step. Preserve the
        # initial collision surface for observations in that reset interval.
        self._initial_nodes = {
            id(view): tensor_array(view.get_nodal_positions()).copy()
            for view, _ in self.plants
        }
        self._reset_pending = np.zeros(n, dtype=bool)

    def mark_reset(self, env_ids):
        self._reset_pending[tensor_array(env_ids).astype(np.int64)] = True

    def physics_will_advance(self):
        self._reset_pending[:] = False

    def plant_nodes(self, view):
        nodes = tensor_array(view.get_nodal_positions())
        if self._reset_pending.any():
            nodes = nodes.copy()
            nodes[self._reset_pending] = self._initial_nodes[id(view)][self._reset_pending]
        return nodes

    @property
    def data(self):
        return self

    @property
    def output(self):
        return self.render(self.env.domain_conditions)

    def render(self, conditions: tuple[DomainConditions, ...] | None):
        """Render live poses; callers can vary appearance without advancing physics."""
        env = self.env
        origins = tensor_array(self.pos_w)
        env_origins = tensor_array(env.scene.env_origins)
        body = tensor_array(env._robot.data.body_link_state_w)
        fruits = [tensor_array(f.data.root_pos_w) for f in env.goal_cubes]
        plants = [
            (self.plant_nodes(view), faces)
            for view, faces in self.plants
        ]
        colors = [(230, 38, 32), (35, 232, 52), (50, 60, 235)]
        images, depths = [], []
        for index, origin in enumerate(origins):
            condition = None if conditions is None else conditions[index]
            rgb = np.full((self.height, self.width, 3), 42, np.uint8)
            depth = np.full((self.height, self.width), np.inf, np.float32)
            y, x = np.indices(depth.shape)
            ray_x = (x + 0.5 - self.k[0, 2]) / self.k[0, 0]
            ray_y = (y + 0.5 - self.k[1, 2]) / self.k[1, 1]
            rays_z = (
                ray_x * self.optical[2, 0] + ray_y * self.optical[2, 1] + self.optical[2, 2]
            )
            with np.errstate(divide="ignore"):
                ground = -origin[2] / rays_z
            valid = (ground >= self.clip[0]) & (ground <= self.clip[1])
            depth[valid] = ground[valid]
            if condition is None:
                rgb[valid] = (125, 125, 125)
            else:
                # The surface renderer repeats the existing texture every 0.4 m
                # on its analytic ground plane, using positions in the local scene.
                rays = np.stack((ray_x[valid], ray_y[valid], np.ones(valid.sum())), axis=1)
                xy = (rays @ self.optical[:2].T) * ground[valid][:, None] + (
                    origin - env_origins[index]
                )[:2]
                texture = self.textures[condition.background_texture]
                u, v = np.floor((xy / 0.4) % 1 * [texture.shape[1], texture.shape[0]]).astype(int).T
                rgb[valid] = texture[v, u]

            def draw(vertices, faces, color):
                rasterize(
                    (vertices - origin) @ self.optical,
                    faces,
                    np.asarray(color, dtype=np.uint8),
                    self.k,
                    self.clip,
                    rgb,
                    depth,
                )

            plant_color = (54, 108, 30) if condition is None else tuple(
                round(channel * 255) for channel in condition.leaf_color
            )
            for nodes, faces in plants:
                draw(nodes[index], faces, plant_color)
            for j, points, faces in self.links:
                pose = body[index, j]
                draw(points @ rotation(pose[3:7]).T + pose[:3], faces, (95, 130, 172))
            points, faces = self.sphere
            for j, centers in enumerate(fruits):
                draw(points + centers[index], faces, colors[j % len(colors)])
            if condition is not None:
                # Approximate light intensity in RGB only. The z-buffer is untouched.
                exposure = condition.light_intensity / 3000.0
                rgb = np.rint(np.clip(rgb * exposure, 0, 255)).astype(np.uint8)
            images.append(rgb)
            depths.append(depth[..., None])
        return {
            "rgb": torch.as_tensor(np.stack(images), device=env.device),
            "depth": torch.as_tensor(np.stack(depths), device=env.device),
        }
