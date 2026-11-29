# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict, cast

import numpy as np
import omni.usd
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.envs.common import VecEnvObs
from isaaclab.sensors import ContactSensor, ContactSensorCfg, TiledCamera
from isaaclab.utils.math import sample_uniform
from jaxtyping import Bool, Float32, Int64
from torch import Tensor

from .domain_randomization import (
    DomainConditions,
    augment_policy_image,
    camera_noise_seed,
    sample_conditions,
    sample_fruit,
)
from .env_cfg import MASK_SIZE, FindTheFruitEnvCfg
from .rewards import AuditScoreCache, compute_reward
from .scene_builder import add_plant, apply_scene_conditions, spawn_goal, spawn_scene_geometry
from .vision_utils import audit_camera_projection, camera_projection, policy_image, project_audit_masks, project_goal_masks


class PolicyObservation(TypedDict):
    rgb: Float32[Tensor, "env height width 5"]
    joints: Float32[Tensor, "env joints"]
    ee_position: Float32[Tensor, "env 3"]


class TaskObservation(TypedDict):
    policy: PolicyObservation


class FindTheFruitEnv(DirectRLEnv):
    cfg: FindTheFruitEnvCfg

    def __init__(self, cfg: FindTheFruitEnvCfg, render_mode: str | None = None, **kwargs: object) -> None:
        if cfg.score_version == "square_depth_band_v2" and not cfg.physics_camera:
            raise NotImplementedError("audit frame freshness for RTX has not been verified")
        if cfg.score_version == "square_depth_band_v2" and cfg.fitted_reward_weights:
            raise ValueError("legacy fitted rewards are incompatible with audit scoring")
        self._domain_seed = cfg.seed if cfg.domain_randomization else None
        if cfg.domain_randomization and self._domain_seed is None:
            raise ValueError("domain randomization requires an explicit seed")
        self._augmentation = cfg.augmentation.resolve(cfg.domain_randomization)
        self._augmentation_seed = cfg.seed if self._augmentation.mode != "none" else None
        if self._augmentation.mode != "none" and self._augmentation_seed is None:
            raise ValueError("policy augmentation requires an explicit seed")
        super().__init__(cfg, render_mode, **kwargs)
        self._domain_episodes = [-1] * self.num_envs
        self._arm_joint_ids, _ = self._robot.find_joints(self.cfg.arm_dof_name)
        if self.domain_conditions is not None:
            effort_limits = torch.tensor(
                [item.effort_limit_nm for item in self.domain_conditions],
                dtype=torch.float32,
                device=self.device,
            )
            self._robot.write_joint_effort_limit_to_sim(
                effort_limits.unsqueeze(1).expand(-1, len(self._arm_joint_ids)), joint_ids=self._arm_joint_ids
            )
        (self._end_effector_id,), _ = self._robot.find_bodies(["left_arm_l6"])
        self._initial_angles = torch.tensor(
            [0, -90, 0, 120, -120, 180], dtype=torch.float32, device=self.device
        ).deg2rad()
        if self.cfg.physics_camera:
            from .physics_camera import PhysicsCamera

            self._camera = PhysicsCamera(self)
            self._physics_camera = self._camera
        camera = self._camera.data
        self._projection = camera_projection(camera.intrinsic_matrices, camera.quat_w_opengl, camera.pos_w)
        self._goal_home = torch.stack([cube.data.root_com_state_w for cube in self.goal_cubes], dim=1)
        self._goal_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._goal_masks = torch.zeros(
            (self.num_envs, self.cfg.tiled_camera.height, self.cfg.tiled_camera.width, self.cfg.num_goal_cubes),
            dtype=torch.float32,
            device=self.device,
        )
        self._visibility_streak = torch.zeros_like(self._goal_index)
        if self.cfg.score_version == "square_depth_band_v2":
            self._audit_cache = AuditScoreCache(self.num_envs, self.device)
            self._audit_episode_ids = torch.full_like(self._goal_index, -1)
            self._audit_projection = audit_camera_projection(camera.intrinsic_matrices, camera.quat_w_ros, camera.pos_w)
            self._audit_frame: dict[str, Tensor] | None = None
            self._audit_frame_tick = -1
        if self.cfg.fitted_reward_weights:
            self._fitted_streak = torch.zeros_like(self._goal_index)
            self._fitted_weights = torch.tensor(self.cfg.fitted_reward_weights, device=self.device)

    @property
    def _image_size(self) -> tuple[int, int]:
        return self.cfg.tiled_camera.height, self.cfg.tiled_camera.width

    def _setup_scene(self) -> None:
        stage = self.sim.get_initial_stage()
        self._robot = Articulation(self.cfg.robot_cfg)
        if not self.cfg.physics_camera:
            self._camera = TiledCamera(self.cfg.tiled_camera)
        spawn_scene_geometry()
        self.goal_cubes = [spawn_goal(index) for index in range(self.cfg.num_goal_cubes)]
        self._contact_sensors = [
            ContactSensor(ContactSensorCfg(
                prim_path=f"{self.cfg.robot_cfg.prim_path}/{link}",
                update_period=0.0,
                history_length=6,
                debug_vis=True,
            ))
            for link in self.cfg.link_dof_name
        ]

        self.scene.clone_environments(copy_from_source=True)
        self.scene.filter_collisions(global_prim_paths=[])
        self.domain_conditions: tuple[DomainConditions, ...] | None = None
        seed = self._domain_seed
        if seed is not None:
            self.domain_conditions = tuple(sample_conditions(seed, i, yaw_range_deg=self.cfg.domain_yaw_range_deg) for i in range(self.num_envs))
            for env_path, condition in zip(self.scene.env_prim_paths, self.domain_conditions, strict=True):
                apply_scene_conditions(stage, env_path, condition)
        material_path = omni.usd.get_stage_next_free_path(stage, "/plant_material", True)
        self.deformable_objects_list = add_plant(
            stage, self.scene.env_prim_paths, material_path, self.domain_conditions
        )

        self.scene.articulations["robot"] = self._robot
        if not self.cfg.physics_camera:
            self.scene.sensors["tiled_camera"] = cast(TiledCamera, self._camera)
        for index, sensor in enumerate(self._contact_sensors):
            self.scene.sensors[f"contact_sensor_{index}"] = sensor
        for index, cube in enumerate(self.goal_cubes):
            self.scene.rigid_objects[f"goal_cube_{index}"] = cube
        for index, stalk in enumerate(self.deformable_objects_list):
            self.scene.deformable_objects[f"stalk_{index}"] = stalk

    def _pre_physics_step(self, actions: Float32[Tensor, "env joints"]) -> None:
        if self.cfg.score_version == "square_depth_band_v2":
            self._physics_camera.physics_will_advance()
        self._bounded_actions = actions.clamp(-1, 1)
        joint_positions = self._robot.data.joint_pos[:, self._arm_joint_ids]
        self._joint_targets = joint_positions + self._bounded_actions * self.step_dt * self.cfg.action_scale
        self._joint_targets[:, 0].clamp_(-1.0, 0.7)

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target(self._joint_targets, joint_ids=self._arm_joint_ids)

    def _selected_mask(self) -> Float32[Tensor, "env height width 1"]:
        indices = self._goal_index[:, None, None, None].expand(-1, *self._image_size, 1)
        return self._goal_masks.gather(-1, indices)

    def _audit_camera_output(self) -> dict[str, Tensor]:
        if self._audit_frame is None or self._audit_frame_tick != self.common_step_counter:
            self._audit_frame = self._camera.data.output
            self._audit_frame_tick = self.common_step_counter
        return self._audit_frame

    def _get_observations(self) -> VecEnvObs:
        images = self._audit_camera_output() if self.cfg.score_version == "square_depth_band_v2" else self._camera.data.output
        depth = images["depth"]
        self._depth = torch.where(torch.isfinite(depth), depth, 0.0)
        mask = self._selected_mask()
        if self.cfg.policy_mask_mode == "none":
            mask = torch.zeros_like(mask)
        image = policy_image(images["rgb"], mask, self._depth)
        seed = self._augmentation_seed
        if seed is not None:
            image = torch.stack([
                augment_policy_image(image[env_id], self._augmentation, camera_noise_seed(seed, env_id, episode, tick))
                for env_id, (episode, tick) in enumerate(
                    zip(self._domain_episodes, self.episode_length_buf.tolist(), strict=True)
                )
            ])
        robot = self._robot.data
        policy: PolicyObservation = {
            "rgb": image,
            "joints": robot.joint_pos[:, self._arm_joint_ids].float(),
            "ee_position": (robot.body_com_pos_w[:, self._end_effector_id] - robot.root_com_pos_w).float(),
        }
        return {"policy": cast(dict[str, Tensor], policy)}

    def _get_dones(self) -> tuple[Bool[Tensor, "env"], Bool[Tensor, "env"]]:
        readings = [sensor.data.net_forces_w for sensor in self._contact_sensors]
        if any(reading is None for reading in readings):
            raise RuntimeError("A contact sensor did not initialize before the physics step.")
        forces = torch.cat(cast(list[Tensor], readings), dim=1)
        self._in_contact = (forces != 0).any(dim=(1, 2))
        if self.cfg.score_version == "square_depth_band_v2":
            images = self._audit_camera_output()
            poses = torch.stack([cube.data.root_pos_w for cube in self.goal_cubes], dim=1)
            camera_spawn = self.cfg.tiled_camera.spawn
            assert camera_spawn is not None
            near, far = camera_spawn.clipping_range
            self._goal_masks = project_audit_masks(
                self._audit_projection, poses, self._image_size, 40, near=near, far=far,
            )
            depth = images["depth"]
            self._audit_cache.update(
                self.episode_length_buf, self._selected_mask(), depth, self._bounded_actions,
                self._in_contact, near=near, far=far, sustained_steps=self.cfg.maxlen,
            )
            self._visibility_streak = self._audit_cache.streak
            self._success = (self._visibility_streak >= self.cfg.maxlen) & ~self._in_contact
            terminated = self._in_contact | (self._success & self.cfg.terminate_on_audit_success)
            return terminated, (self.episode_length_buf >= self.max_episode_length) & ~terminated
        self._success = (self._visibility_streak >= self.cfg.maxlen) & ~self._in_contact
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return self._in_contact | self._success, time_out

    def _get_rewards(self) -> Float32[Tensor, "env"]:
        # Isaac Lab evaluates dones, rewards, resets, then observations.
        if self.cfg.score_version == "square_depth_band_v2":
            self.extras["log"] = {
                "Visible target fraction": (self._visibility_streak > 0).float().mean(),
                "Completed episodes per step": self.reset_buf.sum(),
                "Successful episodes per step": self._success.sum(),
                "Contact terminations per step": self._in_contact.sum(),
            }
            self.extras["audit"] = {
                "env_id": torch.arange(self.num_envs, device=self.device),
                "episode_id": self._audit_episode_ids.clone(),
                "tick": self.episode_length_buf.clone(),
                "target_generation": torch.zeros_like(self._goal_index),
                "target_id": self._goal_index.clone(),
                "visible_pixels": self._audit_cache.visible_pixels.clone(),
                "in_frame_pixels": self._audit_cache.area.clone(),
                "invalid_pixels": self._audit_cache.invalid_pixels.clone(),
                "streak": self._audit_cache.streak.clone(),
                "success": self._success.clone(),
                "contact": self._in_contact.clone(),
            }
            return self._audit_cache.reward.clone()
        mask = self._selected_mask()
        reward, self._visibility_streak = compute_reward(
            mask, self._depth, self._bounded_actions, self._in_contact, self._visibility_streak,
            mask_size=MASK_SIZE, sustained_steps=self.cfg.maxlen,
        )
        self.extras["log"] = {
            "Visible target fraction": (self._visibility_streak > 0).float().mean(),
            "Completed episodes per step": self.reset_buf.sum(),
            "Successful episodes per step": self._success.sum(),
            "Contact terminations per step": self._in_contact.sum(),
        }
        if self.cfg.fitted_reward_weights:
            depth = self._camera.data.output["depth"]
            mask_pixels = mask > 0.5
            valid = torch.isfinite(depth) & (depth > 0)
            exposed = valid & ~((depth >= 0.1) & (depth <= 0.4))
            area = mask_pixels.sum(dim=(1, 2, 3))
            nominal_area = (2 * (MASK_SIZE // 2) + 1) ** 2
            visibility = torch.where(
                area >= nominal_area / 2,
                (mask_pixels & exposed).sum(dim=(1, 2, 3)) / area.clamp_min(1),
                0.0,
            )
            self._fitted_streak = torch.where(visibility >= 0.90, self._fitted_streak + 1, 0)
            features = torch.stack((
                visibility,
                (self._fitted_streak >= self.cfg.maxlen).float(),
                -self._bounded_actions.square().mean(dim=1).sqrt(),
                -self._in_contact.float(),
            ), dim=1)
            return features @ self._fitted_weights
        return reward

    def _reset_idx(self, env_ids: Sequence[int] | Int64[Tensor, "reset"] | None) -> None:
        if env_ids is None:
            indices = torch.arange(self.num_envs, device=self.device)
        else:
            indices = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        # Isaac Lab's reset/write annotations use Sequence[int]; its GPU path passes a tensor.
        asset_indices = cast(Sequence[int], indices)
        super()._reset_idx(asset_indices)
        self._reset_robot(indices)
        for stalk in self.deformable_objects_list:
            stalk.write_nodal_state_to_sim(stalk.data.default_nodal_state_w[indices], asset_indices)
        if self._domain_seed is not None or self._augmentation_seed is not None:
            for env_id in indices.tolist():
                self._domain_episodes[env_id] += 1
        self._reset_goals(indices)
        self._visibility_streak[indices] = 0
        if self.cfg.score_version == "square_depth_band_v2":
            self._physics_camera.mark_reset(indices)
            self._audit_cache.reset(indices)
            self._audit_frame = None
            self._audit_episode_ids[indices] += 1
            if hasattr(self, "_bounded_actions"):
                self._bounded_actions[indices] = 0
                self._joint_targets[indices] = self._robot.data.joint_pos[indices][:, self._arm_joint_ids]
            if hasattr(self, "_success"):
                self._success[indices] = False
                self._in_contact[indices] = False
        if self.cfg.fitted_reward_weights:
            self._fitted_streak[indices] = 0

    def _reset_robot(self, indices: Int64[Tensor, "reset"]) -> None:
        joint_pos = self._robot.data.default_joint_pos[indices][:, self._arm_joint_ids] + self._initial_angles
        limits = (-0.52, -0.17) if np.random.uniform() < 0.5 else (0.2, 0.3)
        joint_pos[:, 2] = sample_uniform(*limits, joint_pos[:, 2].shape, self.device)
        asset_indices = cast(Sequence[int], indices)
        self._robot.set_joint_position_target(joint_pos, self._arm_joint_ids, env_ids=asset_indices)
        self._robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), self._arm_joint_ids, asset_indices)

    def _reset_goals(self, indices: Int64[Tensor, "reset"]) -> None:
        poses = self._goal_home[indices, :, :7]
        seed = self._domain_seed
        if seed is None:
            self._goal_index[indices] = torch.randint(self.cfg.num_goal_cubes, (len(indices),), device=self.device)
            poses[..., 0] += sample_uniform(0.0, 0.15, poses[..., 0].shape, self.device)
        else:
            targets, offsets = [], []
            for env_id in indices.tolist():
                target, displacement = sample_fruit(seed, env_id, self._domain_episodes[env_id], self.cfg.num_goal_cubes)
                targets.append(target)
                offsets.append(displacement)
            self._goal_index[indices] = torch.as_tensor(targets, dtype=torch.long, device=self.device)
            poses[..., 0] += torch.as_tensor(offsets, dtype=poses.dtype, device=self.device).reshape_as(poses[..., 0])
        velocity = torch.zeros((len(indices), 6), dtype=poses.dtype, device=self.device)
        asset_indices = cast(Sequence[int], indices)
        for index, cube in enumerate(self.goal_cubes):
            cube.write_root_pose_to_sim(poses[:, index], asset_indices)
            cube.write_root_velocity_to_sim(velocity, asset_indices)
        if self.cfg.score_version == "square_depth_band_v2":
            camera_spawn = self.cfg.tiled_camera.spawn
            assert camera_spawn is not None
            near, far = camera_spawn.clipping_range
            self._goal_masks[indices] = project_audit_masks(
                self._audit_projection[indices], poses[..., :3], self._image_size, 40, near=near, far=far,
            )
        else:
            self._goal_masks[indices] = project_goal_masks(self._projection[indices], poses[..., :3], self._image_size, MASK_SIZE)
