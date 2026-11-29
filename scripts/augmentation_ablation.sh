#!/usr/bin/env bash
# Paired one-update pilot. Each Kit process gets a fresh simulation.
set -euo pipefail
source_frames=${1:?pass the directory with the three domain probes and comparison.json}
result=$(mktemp -d .run-results/issue2-ablation.XXXXXXXX)
echo "Results: $result"
run() {
    local name=$1 rc=0
    shift
    "$@" > "$result/$name.log" 2>&1 || rc=$?
    echo "$rc" > "$result/$name.exit"
    echo "$name $rc"
    return "$rc"
}
run replay uv run --no-sync python scripts/augmentation_replay.py "$source_frames" "$result/replay.json"
arms=()
for seed in 42 43; do
    for mode in none depth_iid depth_field rgb_contrast; do
        arm=train-$seed-$mode
        arms+=("$arm")
        mkdir "$result/$arm"
        run "$arm" timeout --kill-after=15s 300s just train --profile domain_demo --physics-camera --smoke \
            --seed "$seed" --set "augmentation=$mode" --output "$result/$arm"
    done
done
run training-check uv run --no-sync python scripts/augmentation_report.py "$result" --training-only
for seed in 101 102; do
    for arm in hold "${arms[@]}"; do
        name=eval-$seed-$arm
        options=()
        if [[ $arm != hold ]]; then options+=(--trained "$result/$arm"); fi
        run "$name" timeout --kill-after=15s 300s bash scripts/headless.sh --augmentation-eval \
            --seed "$seed" --output "$result/$name" "${options[@]}"
    done
done
for seed in 101 102; do
    for control in repeat mask; do
        name=control-$seed-$control
        options=()
        if [[ $control == mask ]]; then options+=(--provide-mask); fi
        run "$name" timeout --kill-after=15s 300s bash scripts/headless.sh --augmentation-eval \
            --seed "$seed" --trained "$result/train-42-none" --output "$result/$name" "${options[@]}"
    done
done
run report uv run --no-sync python scripts/augmentation_report.py "$result"
