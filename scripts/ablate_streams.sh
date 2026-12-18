#!/usr/bin/env bash
# 40 paired episodes. Keep the task sample, training start, and budget fixed.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
data=${DATA:-data/pilot}
out=${OUT:-runs/streams/ablate}
mkdir -p "$out"
python -u -m scripts.train_cadence --data "$data" --out "$out/cadence.json"
for seed in 42 43 44; do
    for variant in latent pose duplex; do
        flags=()
        case "$variant" in
            latent) flags=(--no-speech --pose-weight 0);;
            pose) flags=(--no-speech);;
        esac
        echo "$variant $seed"
        python -u -m scripts.train_duplex --data "$data" --micro --limit-gib 3 --steps 240 --save-every 240 --val-every 240 --val-per-task 24 --seed "$seed" --out "$out/${variant}_$seed" "${flags[@]}" > "$out/${variant}_$seed.log" 2>&1
    done
done
for segment in long extra; do
    start=duplex
    steps=1600
    if [[ $segment == extra ]]; then start=long; steps=3200; fi
    for seed in 42 43 44; do
        dest="$out/${segment}_$seed"
        mkdir -p "$dest"
        cp "$out/${start}_$seed/latest.pt" "$dest/latest.pt"
        python -u -m scripts.train_duplex --data "$data" --micro --limit-gib 3 --steps "$steps" --save-every 400 --val-every 400 --val-per-task 24 --seed "$seed" --out "$dest" --resume > "$dest.log" 2>&1
    done
done
python -m scripts.summarize_streams "$out" --out "$out/ablation.json"
python -m scripts.probe_streams "$data" "$out"/extra_{42,43,44} --out "$out/interventions.json"
