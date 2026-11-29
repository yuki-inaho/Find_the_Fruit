"""Probe the initial audited environment in a single Kit session."""
import argparse
from collections.abc import Sequence
from typing import Any, cast
import json
from pathlib import Path
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, enable_cameras=False, device="cuda:0", fast_shutdown=True).app
from omni.kit.app import get_app
import torch
import numpy as np

from find_the_fruit.env_cfg import FindTheFruitEnvCfg
from find_the_fruit.find_the_fruit_env import FindTheFruitEnv, TaskObservation

result = 1
env = None
try:
    cfg = FindTheFruitEnvCfg()
    cfg.physics_camera = True
    cfg.score_version = "square_depth_band_v2"
    cfg.scene.num_envs = 2
    cfg.seed = 101
    cfg.policy_mask_mode = "none"
    cfg.episode_length_s = 0.1
    env = FindTheFruitEnv(cfg)
    obs, _ = env.reset(seed=101)
    assert torch.count_nonzero(cast(TaskObservation, obs)["policy"]["rgb"][..., 3]) == 0
    assert env._selected_mask().sum() > 0

    class CountingCamera:
        def __init__(self, original: Any):
            self.data = self
            self.original = original
            self.reads = 0

        @property
        def output(self):
            self.reads += 1
            return self.original.data.output

    counting = CountingCamera(env._camera)
    env._camera = cast(Any, counting)
    env._audit_frame = None
    env._get_observations()
    env._get_observations()
    assert counting.reads == 1, f"same control update rendered {counting.reads} times"
    assert len(env.deformable_objects_list) == 7
    camera = counting.original
    reference_surfaces = [camera.plant_nodes(view).copy() for view, _ in camera.plants]
    reference_image = {key: value.clone() for key, value in camera.output.items()}
    reference_joints = env._robot.data.joint_pos.clone()
    reference_goals = [goal.data.root_state_w.clone() for goal in env.goal_cubes]
    for _ in range(2):
        env.step(torch.zeros((2, 6), device=env.device))
    assert any(
        np.max(np.abs(camera.plant_nodes(view) - reference)) > 1e-6
        for (view, _), reference in zip(camera.plants, reference_surfaces, strict=True)
    ), "the pre-reset simulation did not exercise a changed collision surface"
    recordings = {}
    for selected in (1, 0):
        indices = torch.tensor([selected], device=env.device)
        other = 1 - selected
        before_nodes = []
        before_surfaces = [camera.plant_nodes(view).copy() for view, _ in camera.plants]
        for stalk in env.deformable_objects_list:
            defaults = stalk.data.default_nodal_state_w
            modified = defaults[indices].clone()
            modified[..., 0] += 0.01
            modified[..., 3] = 0.02
            stalk.write_nodal_state_to_sim(modified, cast(Sequence[int], indices))
            before_nodes.append(torch.cat((stalk.data.nodal_pos_w[other], stalk.data.nodal_vel_w[other]), dim=-1).clone())
            assert (stalk.data.nodal_pos_w[selected, :, 0] - defaults[selected, :, 0]).abs().max() > .009
        env._audit_cache.streak[:] = torch.tensor([3, 7], device=env.device)
        previous_other = env._audit_cache.streak[other].clone()
        for index, stalk in enumerate(env.deformable_objects_list):
            recordings[f"env{selected}_part{index}_before"] = torch.cat(
                (stalk.data.nodal_pos_w, stalk.data.nodal_vel_w), dim=-1).cpu().numpy().copy()
        env._reset_idx(indices)
        assert env._audit_cache.streak[selected] == 0
        assert env._audit_cache.streak[other] == previous_other
        for before, stalk in zip(before_nodes, env.deformable_objects_list, strict=True):
            actual = torch.cat((stalk.data.nodal_pos_w, stalk.data.nodal_vel_w), dim=-1)
            index = env.deformable_objects_list.index(stalk)
            recordings[f"env{selected}_part{index}_after"] = actual.cpu().numpy().copy()
            recordings[f"env{selected}_part{index}_default"] = stalk.data.default_nodal_state_w.cpu().numpy().copy()
            torch.testing.assert_close(actual[other], before, atol=0, rtol=0)
            torch.testing.assert_close(actual[selected], stalk.data.default_nodal_state_w[selected], atol=1e-6, rtol=0)
        for index, ((view, _), reference, before) in enumerate(zip(
            camera.plants, reference_surfaces, before_surfaces, strict=True
        )):
            surface = camera.plant_nodes(view)
            recordings[f"env{selected}_surface{index}_before"] = before
            recordings[f"env{selected}_surface{index}_after"] = surface.copy()
            recordings[f"env{selected}_surface{index}_reference"] = reference
            np.testing.assert_array_equal(surface[other], before[other])
            np.testing.assert_array_equal(surface[selected], reference[selected])
    env._robot.write_joint_state_to_sim(reference_joints, torch.zeros_like(reference_joints))
    env._robot.set_joint_position_target(reference_joints)
    for goal, state in zip(env.goal_cubes, reference_goals, strict=True):
        goal.write_root_pose_to_sim(state[:, :7])
        goal.write_root_velocity_to_sim(state[:, 7:])
    env.scene.write_data_to_sim()
    env.sim.forward()
    reset_image = camera.output
    torch.testing.assert_close(reset_image["rgb"], reference_image["rgb"], atol=0, rtol=0)
    torch.testing.assert_close(reset_image["depth"], reference_image["depth"], atol=1e-6, rtol=0)
    np.savez_compressed(args.output / "nodes-before-after.npz", **recordings)
    env._audit_cache.reset(torch.tensor([0, 1], device=env.device))
    ticks = []
    for step in range(3):
        reads_before = counting.reads
        obs, rewards, terminated, truncated, info = env.step(torch.zeros((2, 6), device=env.device))
        if step == 0:
            assert not camera._reset_pending.any()
            for view, _ in camera.plants:
                np.testing.assert_array_equal(camera.plant_nodes(view), view.get_nodal_positions().cpu().numpy())
        assert counting.reads - reads_before == (2 if step == 2 else 1)
        before = env._audit_cache.streak.clone()
        if step < 2:
            env._get_dones()
            assert torch.equal(before, env._audit_cache.streak)
        ticks.append(dict(step=step + 1, tick=env.episode_length_buf.tolist(),
                          streak=before.tolist(), reward=rewards.tolist(),
                          terminated=terminated.tolist(), truncated=truncated.tolist(),
                          mask_area=env._selected_mask().sum((1, 2, 3)).tolist()))
    assert ticks[0]["truncated"] == [False, False]
    assert ticks[1]["truncated"] == [False, False]
    assert ticks[2]["truncated"] == [True, True]
    (args.output / "ticks.json").write_text(json.dumps(ticks, indent=2))
    result = 0
except Exception:
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    print(f"probe exit {result}", flush=True)
    get_app().post_uncancellable_quit(result)
    app.update()
    app.close(wait_for_replicator=False)
