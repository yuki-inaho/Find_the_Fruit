#!/usr/bin/env bash
set -euo pipefail
manifest=${1:?pass the frozen scenes.json}
training=${2:?pass the paired training results directory}
root=${3:?pass an existing results directory}
baseline_dir=${4:?pass the frozen per-scene-seed plant baselines directory}
sha256sum -c "$training/source.sha256" > "$root/source-verify.log"
sha256sum -c "${manifest%.json}.sha256" > "$root/manifest-verify.log"
for training_seed in 42 43 44 45 46; do
    test -s "$training/pair-$training_seed.json"
done
arms=(hold)
for seed in 42 43 44 45 46; do
    for mode in none rgb_contrast; do
        arms+=("train-$seed-$mode")
    done
done
mapfile -t scene_seeds < <(uv run --no-sync python - "$manifest" <<'PY'
import json
from pathlib import Path
import sys
manifest = json.loads(Path(sys.argv[1]).read_text())
print(*sorted({row["seed"] for group in manifest["groups"].values() for row in group}), sep="\n")
PY
)
mkdir -p "$root/baselines"
for seed in "${scene_seeds[@]}"; do
    sha256sum -c "$baseline_dir/$seed.sha256" > "$root/baselines/$seed-verify.log"
    if [[ -e "$root/baselines/$seed.npz" ]]; then
        cmp "$baseline_dir/$seed.npz" "$root/baselines/$seed.npz"
    else
        cp "$baseline_dir/$seed.npz" "$root/baselines/$seed.npz"
    fi
done
for arm in "${arms[@]}"; do
    mkdir -p "$root/$arm"
    for seed in "${scene_seeds[@]}"; do
        if [[ -f "$root/$arm/$seed.exit" && $(cat "$root/$arm/$seed.exit") == 0 ]]; then
            test -d "$root/$arm/$seed"
            echo "$arm scene-$seed already complete"
            continue
        fi
        if [[ -e "$root/$arm/$seed" || -e "$root/$arm/$seed.exit" ]]; then
            echo "$arm scene-$seed is incomplete; preserve its directory before retry" >&2
            exit 1
        fi
        options=()
        if [[ $arm != hold ]]; then options+=(--trained "$training/$arm"); fi
        mkdir "$root/$arm/$seed"
        pair_count=$(uv run --no-sync python - "$manifest" "$seed" <<'PY'
import json
import sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
rows = [r for group in manifest["groups"].values() for r in group if r["seed"] == int(sys.argv[2])]
print(max(sum(r["env"] == env for r in rows) for env in (0, 1)))
PY
        )
        for repeat in 0 1 2; do
            repeat_dir="$root/$arm/$seed/repeat-$repeat"
            mkdir "$repeat_dir"
            for ((pair=0; pair<pair_count; pair++)); do
                pair_dir="$repeat_dir/pair-$pair"
                rc=0
                timeout --kill-after=20s 7200s bash scripts/headless.sh --evaluate-scenes \
                    --manifest "$manifest" --seed "$seed" --pair-index "$pair" --repeat-index "$repeat" \
                    --baseline "$baseline_dir/$seed.npz" --output "$pair_dir" "${options[@]}" \
                    > "$pair_dir.log" 2>&1 || rc=$?
                echo "$rc" > "$pair_dir.exit"
                echo "$arm scene-$seed repeat-$repeat pair-$pair $rc"
                if (( rc != 0 )); then tail -25 "$pair_dir.log"; exit "$rc"; fi
                for file in "$pair_dir"/case-*; do
                    test -f "$file"
                    test ! -e "$repeat_dir/${file##*/}"
                    mv "$file" "$repeat_dir/"
                done
            done
        done
        echo 0 > "$root/$arm/$seed.exit"
    done
done
