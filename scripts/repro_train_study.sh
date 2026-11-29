#!/usr/bin/env bash
set -euo pipefail
root=${1:?pass an existing results directory}
iterations=${2:-32}
if ! [[ $iterations =~ ^[1-9][0-9]*$ ]]; then echo "iterations must be a positive integer" >&2; exit 2; fi
sha256sum -c "$root/source.sha256" > "$root/source-verify.log"
for seed in 42 43 44 45 46; do
    for mode in none rgb_contrast; do
        name=train-$seed-$mode
        if [[ -f "$root/$name.exit" && $(cat "$root/$name.exit") == 0 ]]; then
            test -s "$root/$name/policy.pt"
            echo "$name already complete"
            continue
        fi
        if [[ -e "$root/$name" || -e "$root/$name.exit" ]]; then
            echo "$name is incomplete; preserve its directory and logs before retry" >&2
            exit 1
        fi
        mkdir "$root/$name"
        rc=0
        timeout --kill-after=20s 7200s just train --profile audit_sim --physics-camera --seed "$seed" \
            --num-envs 4 --iterations "$iterations" --set "augmentation=$mode" \
            --set logging.checkpoint_interval=0 --set logging.write_interval=128 --output "$root/$name" \
            > "$root/$name.log" 2>&1 || rc=$?
        echo "$rc" > "$root/$name.exit"
        echo "$name $rc"
        if (( rc != 0 )); then tail -25 "$root/$name.log"; exit "$rc"; fi
    done
    uv run --no-sync python scripts/repro_check_training.py "$root" --seed "$seed" --iterations "$iterations" \
        > "$root/pair-$seed.log" 2>&1
    echo "pair-$seed verified"
done
