"""Connect the tool protocol to a single instance of the existing fruit task."""

from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from isaaclab.utils.io import dump_yaml
from torch import Tensor

from .. import TASK_ID
from ..env_cfg import MASK_SIZE, FindTheFruitEnvCfg
from ..find_the_fruit_env import FindTheFruitEnv
from .protocol import MAX_TICKS, Motion
from .recording import Recording, Snapshot, capture_files, scene_fingerprints
from .scoring import estimated_visibility


class BenchEnv(FindTheFruitEnv):
    """Capture the final state before Isaac Lab automatically resets it."""

    before_reset: Callable[[], None] | None = None

    def _reset_idx(self, env_ids: Sequence[int] | Tensor | None) -> None:
        if self.before_reset is not None:
            self.before_reset()
        super()._reset_idx(env_ids)

    def snapshot(self) -> Snapshot:
        robot = self._robot.data
        camera = self._camera.data
        forces = [sensor.data.net_forces_w for sensor in self._contact_sensors]
        if any(force is None for force in forces):
            raise RuntimeError("contact sensor is not initialized")
        return Snapshot(
            scene={
                kind: {
                    name: {key: value.detach().cpu().numpy() for key, value in arrays.items()}
                    for name, arrays in entities.items()
                }
                for kind, entities in self.scene.get_state(is_relative=False).items()
            },
            rgb=array(camera.output["rgb"][0]),
            depth_m=array(camera.output["depth"][0, :, :, 0]),
            q_rad=array(robot.joint_pos[0, self._arm_joint_ids]),
            dq_rad_s=array(robot.joint_vel[0, self._arm_joint_ids]),
            world_from_base=array(robot.root_link_pose_w[0]),
            world_from_ee=array(robot.body_link_pose_w[0, self._end_effector_id]),
            world_from_camera=array(torch.cat((camera.pos_w[0], camera.quat_w_ros[0]))),
            intrinsics=array(camera.intrinsic_matrices[0]),
            contact_n=array(torch.cat(cast(list[Tensor], forces), dim=1)[0]),
            target_mask=array(self._selected_mask()[0, :, :, 0]),
        )

    def action_order(self) -> list[str]:
        return [self._robot.joint_names[index] for index in self._arm_joint_ids]

    def limits_rad(self) -> np.ndarray:
        limits = array(self._robot.data.soft_joint_pos_limits[0, self._arm_joint_ids])
        limits[0] = max(limits[0, 0], -1.0), min(limits[0, 1], 0.7)
        return limits

    def applied_target_rad(self) -> np.ndarray:
        return array(self._joint_targets[0])


def array(tensor: Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().copy()


def start(seed: int, device: str, physics_camera: bool = False) -> BenchEnv:
    cfg = FindTheFruitEnvCfg()
    cfg.physics_camera = physics_camera
    cfg.seed = seed
    cfg.sim.device = device
    cfg.scene.num_envs = 1
    cfg.num_rerenders_on_reset = 1
    env = BenchEnv(cfg)
    env.reset()
    return env


class BenchRobot:
    def __init__(self, env: BenchEnv, directory: Path, *, seed: int, record_observations: bool) -> None:
        self.env = env
        self.directory = directory
        self.tick = 0
        self.outcome: str | None = None
        self.streak = 0
        self.cached = env.snapshot()
        self.final: Snapshot | None = None
        self.limits = env.limits_rad()
        target_color = ("red", "green", "blue")[int(env._goal_index[0]) % 3]
        self.description = {
            "task": TASK_ID,
            "instruction": f"Expose the {target_color} fruit and keep it visible.",
            "action_joint_names": env.action_order(),
            "joint_limits_rad": self.limits.tolist(),
            "contact_link_names": env.cfg.link_dof_name,
            "max_ticks_per_request": MAX_TICKS,
            "physics_dt_s": env.physics_dt,
            "decimation": env.cfg.decimation,
            "control_dt_s": env.step_dt,
            "clock": "step",
            "pose_format": "x_y_z_qw_qx_qy_qz",
            "camera_frame": "optical_x_right_y_down_z_forward",
            "depth_type": "optical_z_m",
        }
        dump_yaml(str(directory / "env.yaml"), env.cfg)
        self.recording = Recording(
            directory,
            {
                **self.description,
                "seed": seed,
                "versions": {name: version(name) for name in ("isaacsim", "isaaclab", "torch")},
                "scene_sha256": scene_fingerprints(),
                "renderer": "physx_surface" if env.cfg.physics_camera else "rtx",
                "score_version": "guarded_depth_band_v1",
                "record_observations": record_observations,
            },
            record_observations=record_observations,
        )
        self.recording.state(0, self.cached)
        self.env.before_reset = self.record_terminal

    def describe(self) -> dict[str, Any]:
        return self.description

    def log(self, event: dict[str, Any]) -> None:
        self.recording.log(event)

    def record_terminal(self) -> None:
        self.final = self.env.snapshot()

    def observe(self) -> dict[str, Any]:
        state = self.cached
        return {
            "tick": self.tick,
            "sim_time_s": self.tick * self.env.step_dt,
            "outcome": self.outcome,
            "q_rad": state.q_rad.tolist(),
            "dq_rad_s": state.dq_rad_s.tolist(),
            "world_from_base": state.world_from_base.tolist(),
            "world_from_ee": state.world_from_ee.tolist(),
            "world_from_camera": state.world_from_camera.tolist(),
            "intrinsics": state.intrinsics.tolist(),
            "contact_n": state.contact_n.tolist() if self.tick > 0 else None,
            "images": capture_files(self.directory / "inputs", self.tick, state),
        }

    def execute(self, motion: Motion) -> None:
        values = np.asarray(motion.values, dtype=np.float32)
        if motion.mode == "joint_target_rad" and (
            (values < self.limits[:, 0]) | (values > self.limits[:, 1])
        ).any():
            raise ValueError("joint_target_rad exceeds the advertised limits")
        try:
            self._step_ticks(motion, values)
        except Exception as exc:
            raise RuntimeError("physics or recording failed after motion was accepted") from exc

    def _step_ticks(self, motion: Motion, values: np.ndarray) -> None:
        step_scale = self.env.step_dt * self.env.cfg.action_scale
        for _ in range(motion.ticks):
            requested = values if motion.mode == "normalized_delta" else (values - self.cached.q_rad) / step_scale
            q = self.cached.q_rad
            target = np.clip(q + requested.clip(-1.0, 1.0) * step_scale, self.limits[:, 0], self.limits[:, 1])
            command = ((target - q) / step_scale).clip(-1.0, 1.0).astype(np.float32)
            self.final = None
            _, reward, terminated, truncated, _ = self.env.step(
                torch.as_tensor(command, device=self.env.device).unsqueeze(0)
            )
            self.cached = self.final if self.final is not None else self.env.snapshot()
            score = estimated_visibility(
                self.cached.depth_m, self.cached.target_mask, nominal_area=(2 * (MASK_SIZE // 2) + 1) ** 2
            )
            self.streak = self.streak + 1 if score is not None and score >= 0.90 else 0
            contact = bool((self.cached.contact_n != 0).any())
            if contact:
                self.outcome = "contact"
            elif self.streak >= self.env.cfg.maxlen:
                self.outcome = "visible"
            elif bool(terminated[0]):
                self.outcome = "native_termination"
            elif bool(truncated[0]):
                self.outcome = "timeout"
            self.recording.transition(
                self.tick, command, self.env.applied_target_rad(),
                reward_native=float(reward[0]), native_terminated=bool(terminated[0]),
                native_truncated=bool(truncated[0]), visibility=score,
                visibility_streak=self.streak, contact=contact, outcome=self.outcome,
            )
            self.tick += 1
            self.recording.state(self.tick, self.cached)
            if self.outcome is not None:
                break

    def close(self, *, status: str, reason: str) -> None:
        self.env.before_reset = None
        self.recording.close(status=status, outcome=self.outcome or reason, ticks=self.tick)
