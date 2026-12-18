#!/usr/bin/env bash
# All simulation commands run inside MorphMimic. Only existing data/mix is read.
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
: "${MM:?Set MM to the pinned MorphMimic checkout}"
MM=$(cd "$MM" && pwd)
python_bin=${PY:-$(command -v python)}
work=${RUN:-"$project/runs/reproduce_anchors"}
mkdir -p "$work"
work=$(cd "$work" && pwd)
reports="$work/results"
export PYTHONPATH="$project:$MM" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$reports/raw"
train_pair() {
    "$python_bin" -m scripts.train_latents --path "$1" --results "$reports/train/$2" --kinds pca_ref ae_ref --device "${POLICY_DEVICE:-cpu}"
}
# BASE can point to the archived relative weights, with a separate output directory.
if [[ -z ${BASE:-} ]]; then
    BASE="$work"
    "$python_bin" -c 'from aoc.latent import pose_file; import sys; pose_file("data/mix",sys.argv[1])' "$BASE"
    "$python_bin" -m scripts.fit_anchors --base "$BASE" --out "$work/absolute" --fit-relative --device "${AE_DEVICE:-cpu}"
    train_pair "$BASE" relative
else
    BASE=$(cd "$BASE" && pwd)
    "$python_bin" -m scripts.fit_anchors --base "$BASE" --out "$work/absolute" --device "${AE_DEVICE:-cpu}"
fi
train_pair "$work/absolute" absolute
(cd "$MM"; "$python_bin" -m scripts.check_anchor_xy --base "$BASE") > "$reports/xy_probe.json"
simulate() {
    (cd "$MM"; "$python_bin" -m scripts.anchor_rollouts --data "$project/data/mix" --base "$BASE" --path "$work" --out "$reports/raw" "$@")
}
for k in pca_ref ae_ref; do
    for weight in 0 0.25 0.5 0.75; do
        simulate --split val --mode previous --gain "$weight" --kind "$k"
    done
done
gain=$("$python_bin" -m scripts.select_anchor "$reports")
for k in pca_ref ae_ref; do
    for delay in 0 5 9; do
        simulate --kind "$k" --mode current --delay "$delay"
        simulate --kind "$k" --mode absolute --delay "$delay"
        simulate --kind "$k" --mode previous --gain "$gain" --delay "$delay"
    done
    simulate --kind "$k" --mode previous --gain 0
    simulate --kind "$k" --mode previous_q --gain "$gain"
    for weight in 0 "$gain"; do
        simulate --kind "$k" --mode absolute_yaw --gain "$weight"
    done
done
for k in pca_ref ae_ref raw; do
    simulate --kind "$k" --mode current --oracle
    simulate --kind "$k" --mode absolute --oracle
    simulate --kind "$k" --mode previous --gain "$gain" --oracle
done
simulate --kind raw --mode previous --gain 0 --oracle
simulate --kind raw --mode absolute_yaw --gain 0 --oracle
"$python_bin" -m scripts.summarize_anchors --out "$reports" --raw "$reports/raw" --traces "$work/traces"
