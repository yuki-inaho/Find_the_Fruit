---
name: find-the-fruit-robot-bench
description: Operate the simulated Find the Fruit robot through local observation and joint-control tools, record episodes, replay from a new camera, or export demonstrations. Use for this repository's occlusion-aware manipulation benchmark.
---

# Find the Fruit robot benchmark

Run from the repository root. Read [the capture format and commands](../../docs/TRAJECTORY_FORMAT.md) for replay, dataset export, and evaluation settings.

1. Start one Isaac Sim episode in a new directory with `just robot-bench serve .run-results/robot-<unique-id> --seed 42`. Keep the process running. Add `--record-observations` when collecting data for imitation learning.
2. Send `{"op":"describe"}` and then `{"op":"observe"}` via `just robot-bench request <run-dir>/control.sock '<JSON>'`. View the RGB PNG and the depth preview from the returned paths. Use the advertised task, ordered joint names, units, limits, and camera calibration. The depth preview uses a fixed 0–1 m scale. The NPY holds metric depth.
3. Send `step` with the observed tick, a unique `request_id`, six values in the advertised order, and at most 15 ticks. Use `joint_target_rad` for a bounded target, or `normalized_delta` for the task's native action. Re-observe after motion. If a request times out, resend its identical payload with the same ID before choosing another action.
4. Stop issuing motion when an outcome is returned. Send `{"op":"finish"}` so the service closes the trajectory. Use `episode.json` to distinguish visibility, contact, timeout, and an operator stop. Save claimable results from the recorded episode.

Use the public tool responses for benchmark decisions. The episode files contain simulator-only state for replay and offline analysis. Compare episodes using the same seeds, observation rules, and action budgets. The simulator clock advances only when a tool applies a command.
