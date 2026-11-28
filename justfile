set positional-arguments

default:
    @just --list

# Install the locked GPU training environment.
install:
    uv sync --locked

# Check the environment, task registration, and a CUDA kernel.
doctor:
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    uv sync --locked --check
    uv run --no-sync python scripts/doctor.py

# Run one PPO iteration on two RGB-D environments and keep the evidence.
smoke:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p .run-results
    result="$(mktemp -d .run-results/smoke.XXXXXX)"
    echo "Smoke results: $result"
    timeout --kill-after=15s 600s bash scripts/headless.sh --smoke --output "$result" 2>&1 | tee "$result/train.log"
    test -s "$result/smoke.json" && test -s "$result/policy.pt" || {
        echo "Smoke did not produce a verified update and checkpoint. See $result/train.log." >&2
        exit 1
    }

# Train the registered Find the Fruit task. Use 'just train --help' for options.
train *args:
    bash scripts/headless.sh "$@"
