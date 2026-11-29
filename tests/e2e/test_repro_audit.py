"""GPU integration check for the audited environment."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def test_subset_reset_and_live_control_limit(tmp_path: Path) -> None:
    environment = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY"):
        environment.pop(key, None)
    environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
    if not environment.get("VK_DRIVER_FILES") and not environment.get("VK_ICD_FILENAMES"):
        for path in ("/usr/share/vulkan/icd.d/nvidia_icd.json", "/etc/vulkan/icd.d/nvidia_icd.json"):
            if Path(path).is_file():
                environment["VK_DRIVER_FILES"] = path
                break
    run = subprocess.run(
        [sys.executable, str(ROOT / "tests/e2e/repro_probe.py"), "--output", str(tmp_path)],
        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180, check=False,
    )
    assert run.returncode == 0, (run.stdout + run.stderr)[-8000:]
    ticks = json.loads((tmp_path / "ticks.json").read_text())
    assert [row["truncated"] for row in ticks] == [[False, False], [False, False], [True, True]]
    with np.load(tmp_path / "nodes-before-after.npz", allow_pickle=False) as arrays:
        for selected in (0, 1):
            for index in range(7):
                before = arrays[f"env{selected}_part{index}_before"]
                after = arrays[f"env{selected}_part{index}_after"]
                default = arrays[f"env{selected}_part{index}_default"]
                np.testing.assert_array_equal(before[1 - selected], after[1 - selected])
                np.testing.assert_allclose(after[selected], default[selected], atol=1e-6, rtol=0)
                before_surface = arrays[f"env{selected}_surface{index}_before"]
                after_surface = arrays[f"env{selected}_surface{index}_after"]
                reference = arrays[f"env{selected}_surface{index}_reference"]
                np.testing.assert_array_equal(after_surface[1 - selected], before_surface[1 - selected])
                np.testing.assert_array_equal(after_surface[selected], reference[selected])
