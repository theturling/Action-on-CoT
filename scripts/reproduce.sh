#!/usr/bin/env bash
# Run in a fresh checkout with build-data installed. Optional Qwen and sim are separate.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${DEVICE:-cpu}
dest=${DEST:-runs/reproduction}
mkdir -p "$dest"/{ablation,repeats}
python scripts/fetch_g1.py --source wbt --video-shards 2
python scripts/fetch_g1.py --source box --video-shards 2
python -m aoc.windows --root data/wbt data/box --out data/mix > "$dest/windows.json"
python -m aoc.codec --data data/mix > "$dest/codec.json"
python -m aoc.video --root data/wbt data/box --data data/mix --shards 2 > "$dest/video.json"
for seed in 42 43 44; do
    for name in full latest no_prior no_rgb no_language pq; do
        args=(--ablation "$name")
        if [[ $name == pq ]]; then args=(--kind pq); fi
        if [[ $seed == 42 ]]; then path="$dest/ablation/$name.json"
        else path="$dest/repeats/${name}_$seed.json"; fi
        python -m aoc.train --steps 600 --seed "$seed" --device "$device" --out "$dest" "${args[@]}" > "$path"
    done
done
python -m aoc.evaluate --runs "$dest" > "$dest/test.json"
