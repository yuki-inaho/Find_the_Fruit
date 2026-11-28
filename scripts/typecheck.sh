#!/usr/bin/env bash
set -euo pipefail

# Lab and Kit add extension roots at startup. Supply those same paths to ty
# without starting the simulator or hard-coding a local checkout path.
site="$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
shopt -s nullglob
roots=(
    "$site"/isaaclab/source/{isaaclab,isaaclab_rl,isaaclab_tasks}
    "$site"/isaacsim/kit/kernel/py
    "$site"/isaacsim/extscache/{omni.usd-[0-9]*,omni.physx-[0-9]*,omni.usd.libs-[0-9]*,omni.usd.schema.physx-[0-9]*}
)
args=()
for root in "${roots[@]}"; do
    args+=(--extra-search-path "$root")
done
exec uv run --no-sync ty check "${args[@]}" "$@"
