#!/usr/bin/env bash
# Assumes frozen runs/anchor/absolute and runs/latent from the anchor experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
: "${MM:?Set MM to the prepared MorphMimic directory}"
MM=$(cd "$MM" && pwd)
export PYTHONPATH="$project:$MM" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PY:-$(command -v python)}
simulate() { (cd "$MM"; "$py" -m "scripts.$1" "${@:2}"); }
for kind in pca_ref ae_ref; do
    for seed in 42 43 44; do
        settings=(--kind "$kind" --seed "$seed")
        simulate recovery_data "${settings[@]}"
        "$py" -m scripts.train_recovery "${settings[@]}"
        simulate recovery_eval "${settings[@]}" --split val --versions replay bridge
    done
done
"$py" -m scripts.recovery_scores --split val
"$py" -m scripts.summarize_recovery --val-only
for kind in pca_ref ae_ref; do
    for seed in 42 43 44; do
        simulate recovery_eval --kind "$kind" --seed "$seed" --split test
    done
done
"$py" -m scripts.recovery_scores --split test
"$py" -m scripts.summarize_recovery
