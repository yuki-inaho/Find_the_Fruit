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
    uv run --no-sync python -m find_the_fruit.doctor

# Check Python types across the package and tests.
typecheck:
    bash scripts/typecheck.sh --error-on-warning

# Run CPU-only regression tests.
test:
    uv run --no-sync pytest -q tests/unit

# Verify the real GPU training workflow through the public commands.
test-e2e:
    uv run --no-sync pytest -q tests/e2e

# Open TensorBoard for saved and active training runs on this host.
tensorboard logdir=".run-results" port="6006":
    uv run --no-sync tensorboard --logdir "$1" --host 127.0.0.1 --port "$2"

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

# Train the same PPO task with AMUSE.
train-amuse *args:
    bash scripts/headless.sh "$@" --set optimizer=amuse

# Operate and replay a Find the Fruit robot over local tools.
robot-bench *args:
    bash scripts/headless.sh --robot-bench "$@"
