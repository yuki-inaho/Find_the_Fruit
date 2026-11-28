"""Exercise live motion, replay and offline export through the local tools."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep
from typing import Any

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TOOL = ["just", "robot-bench"]


def call(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*TOOL, *args], cwd=ROOT, capture_output=True, text=True, timeout=180, check=False)


def test_robot_bench_records_and_rerenders(tmp_path: Path) -> None:
    episode = tmp_path / "episode"
    socket = episode / "control.sock"

    def request(payload: dict[str, Any], *, expected_ok: bool = True) -> dict[str, Any]:
        run = call("request", str(socket), json.dumps(payload))
        assert run.returncode == (0 if expected_ok else 1), run.stdout + run.stderr
        response = json.loads(run.stdout)
        assert response["ok"] is expected_ok
        return response["result"] if expected_ok else response

    log_path = tmp_path / "serve.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [*TOOL, "serve", str(episode), "--seed", "42", "--record-observations"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            deadline = monotonic() + 150
            while not socket.exists() and proc.poll() is None and monotonic() < deadline:
                sleep(0.1)
            assert socket.exists(), log_path.read_text()[-5000:]
            robot = request({"op": "describe"})
            assert len(robot["action_joint_names"]) == 6
            assert len(robot["contact_link_names"]) == 5
            assert robot["control_dt_s"] == 1 / 30
            obs = request({"op": "observe"})
            assert obs["tick"] == 0
            assert obs["goal_reached"] is False
            assert obs["contact_n"] is None
            assert len(obs["world_from_base"]) == len(obs["world_from_camera"]) == 7
            image_ref = obs["images"]["rgb"]
            rgb_path = Path(image_ref["path"])
            assert hashlib.sha256(rgb_path.read_bytes()).hexdigest() == image_ref["sha256"]
            depth = np.load(obs["images"]["depth"]["path"], allow_pickle=False)
            assert depth.dtype == np.float32 and depth.shape == (256, 256)
            assert (np.isfinite(depth) & (depth > 0)).any()
            motion = {
                "op": "step", "expected_tick": 0, "request_id": "move-1",
                "mode": "normalized_delta", "values": [0.5, 0, 0, 0, 0, 0], "ticks": 3,
            }
            receipt = request(motion)
            assert receipt["end_tick"] == 3, receipt
            assert receipt["goal_reached"] is False
            assert request(motion) == receipt
            assert "current tick" in request({**motion, "request_id": "stale"}, expected_ok=False)["error"]
            final = request({"op": "observe"})
            assert final["tick"] == 3
            assert len(final["contact_n"]) == 5
            assert request({"op": "finish"}) == {"tick": 3, "outcome": "operator_stop", "goal_reached": False}
            assert proc.wait(timeout=40) == 0, log_path.read_text()[-5000:]
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)

    manifest = json.loads((episode / "episode.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["ticks"] == 3
    assert manifest["goal_reached"] is False
    with h5py.File(episode / "trajectory.h5", "r") as file:
        assert len(file["states"]) == 4
        assert len(file["transitions"]) == 3
        plants = file["states/000003/scene/deformable_object"]
        assert len(plants) == 7
        assert all(np.isfinite(stalk["nodal_position"][...]).all() for stalk in plants.values())
        assert np.isfinite(file["states/000003/q_rad"][...]).all()
        assert np.isclose(file["transitions/000000/target_rad"][0], 0.5 / 30)
        assert not file["transitions/000002"].attrs["goal_reached"]

    replay = tmp_path / "replay"
    camera_pose = obs["world_from_camera"]
    alternate = [camera_pose[0] + 0.09, *camera_pose[1:]]
    result = call("replay", str(episode), str(replay), "--camera-pose", json.dumps(alternate))
    assert result.returncode == 0, (result.stdout + result.stderr)[-6000:]
    frames = json.loads((replay / "frames.json").read_text())
    assert frames["ticks"] == [0, 1, 2, 3]
    assert frames["fps"] == 30
    with Image.open(replay / "000000.png") as rerendered, Image.open(rgb_path) as original:
        assert rerendered.size == original.size == (256, 256)
        difference = np.abs(np.asarray(rerendered, dtype=float) - np.asarray(original, dtype=float)).mean()
        assert difference > 5.0

    dataset = tmp_path / "demos.h5"
    result = call("export", str(dataset), str(episode))
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(dataset, "r") as file, h5py.File(episode / "trajectory.h5", "r") as raw:
        demo = file["data/demo_0"]
        assert demo["actions"].shape == (3, 6)
        assert not demo.attrs["goal_reached"]
        assert demo["obs/rgb"].shape == (3, 256, 256, 3)
        np.testing.assert_array_equal(demo["next_obs/q_rad"][2], raw["states/000003/q_rad"][...])
        np.testing.assert_array_equal(demo["actions"][0], raw["transitions/000000/action_normalized"][...])
        np.testing.assert_array_equal(demo["dones"][...], [0, 0, 1])
