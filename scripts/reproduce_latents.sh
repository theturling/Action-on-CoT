#!/usr/bin/env bash
# Offline G1 benchmark. Run from this repo with the original data/mix and MM assets ready.
# No parallel jobs by default. Use absolute paths for MM, PY and RUN.
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
: "${MM:?Set MM to the pinned MorphMimic checkout with g1_amber assets}"
python_bin=${PY:-$(command -v python)}
work=${RUN:-"$project/runs/reproduce_latent"}
reports=${RES:-"$work/results"}
export PYTHONPATH="$project:$MM" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$work" "$reports/feedback"
# All paths under runs/<name> share the immutable original bundle.
[[ $(cd "$work/../.." && pwd) == "$project" ]] || { echo "RUN should be project/runs/<name>"; exit 1; }
mm_run() { (cd "$MM"; "$python_bin" -m "scripts.$1" "${@:2}"); }
refs=(pca pca_ref ae_full ae_ref knots)
all=("${refs[@]}" native ae_mm native_dense pca_mm)
"$python_bin" -c 'from aoc.latent import pose_file; import sys; pose_file("data/mix",sys.argv[1])' "$work"
for label in keys dense; do
    mm_run mm_latent "$work" --mode "$label"
done
"$python_bin" -m scripts.fit_latents --path "$work" --device "${AE_DEVICE:-cpu}"
"$python_bin" -m scripts.train_latents --path "$work" --results "$reports/train" --device "${POLICY_DEVICE:-cpu}"
offline() { mm_run latent_offline --path "$work" --mode "$1" --out "$reports/$2.json" "${@:3}"; }
offline offline offline_pca --kinds pca ae_ref raw_hold
offline offline offline_pca_ref --kinds pca_ref knots static
offline offline offline_ae_mm --kinds ae_mm pca_mm native native_dense knots_hold
offline offline offline_extra --kinds ae_full
offline trace trace
offline paired paired --kinds pca native ae_ref ae_mm pca_ref pca_mm knots native_dense raw raw_hold knots_hold static
offline paired paired_extra --kinds ae_full
offline benchmark benchmark --kinds pca ae_ref native ae_mm pca_ref pca_mm knots native_dense
offline benchmark benchmark_extra --kinds ae_full
rollouts() { mm_run latent_rollouts --path "$work" --video-only --out "$reports/$1" "${@:2}"; }
rollouts sim --kinds "${all[@]}" raw raw_hold knots_hold static
rollouts policy --kinds "${all[@]}" --seeds 42 43 44
rollouts full --kinds "${all[@]}" --seeds 42 43 44 --conditions 5,0 --blocks 0
rollouts full --kinds raw knots native ae_full --conditions 5,0 --blocks 0
for mode in replay pitch_online labels refresh2 refresh5 refresh10; do
    mm_run latent_feedback --path "$work" --out "$reports/feedback/$mode.json" --mode "$mode"
done
body_run() { mm_run latent_closed --path "$work" --out "$reports/$1" --kind "$2" --variant "$3" "${@:4}"; }
for kind in "${all[@]}"; do body_run closed "$kind" sim; done
for kind in "${all[@]}"; do
    body_run closed "$kind" logged
    body_run body_full "$kind" sim --blocks 0
done
for kind in "${refs[@]}"; do
    body_run closed "$kind" prior
    body_run closed "$kind" anchor
done
for kind in knots pca_ref ae_ref; do
    for mode in logged sim; do body_run hold "$kind" "$mode" --truncate; done
done
body_run static0 static sim --blocks 0
body_run static50 static sim
"$python_bin" -m scripts.summarize_latents --root "$reports"
