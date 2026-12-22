#!/usr/bin/env bash
# Run from a fresh Git checkout. All downloads use the pinned public HF releases.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-train}
if (( $# )); then shift; fi
case "$mode" in train|prepare|smoke|eval|probe) ;; *) echo "usage: $0 [train|prepare|smoke|eval|probe] [extra arguments]" >&2; exit 2;; esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
py=${PYTHON:-python3}
weights=${WEIGHTS:-models/qwen4}
data=${DATA:-data/g1}
run=${RUN:-runs/v2}
workers=${WORKERS:-4}
runtime=${RUNTIME:-.aoc-env}
"$py" - <<'PY'
import platform, sys
if sys.version_info[:2] not in [(3,11),(3,12)] or platform.system()!='Linux' or platform.machine()!='x86_64':
    sys.exit("Use CPython 3.11 or 3.12 on glibc Linux x86_64")
import torch, numpy, PIL
print("Existing PyTorch, CUDA, NumPy, Pillow:",torch.__version__,torch.version.cuda,numpy.__version__,PIL.__version__)
PY
"$py" -m scripts.g1v2.fetch --data-only --workers "$workers"
"$py" -m scripts.g1v2.wheels data/g1/training-linux-x86_64.zip --venv "$runtime"
python_bin="$runtime/bin/python"
export PYTHONNOUSERSITE=1
if [[ "$mode" == smoke ]]; then
    exec "$python_bin" -m scripts.train_v2 --smoke --data "$data" --pair-every 2 --steps 4 --out "$(mktemp -d ./smoke-XXXXXX)" "$@"
fi
if [[ "$mode" != prepare ]]; then
    "$python_bin" - <<'PY'
import sys, torch
if torch.cuda.device_count()<8 or not torch.distributed.is_nccl_available():
    sys.exit("Eight visible CUDA cards and NCCL required. Use prepare for download only.")
PY
fi
"$py" -m scripts.g1v2.fetch --weights "$weights" --workers "$workers"
if [[ "$mode" == prepare ]]; then exit 0; fi
launch=("$python_bin" -m torch.distributed.run --nproc_per_node=8 --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29500}" -m)
shared=(--data "$data" --weights "$weights")
ckpt=${CKPT:-$run/best.pt}
case "$mode" in
train)
    options=()
    if [[ -f "$run/latest.pt" ]]; then options+=(--resume)
    elif [[ "${INIT:-1}" == 1 ]]; then options+=(--init data/g1/step5000.safetensors)
    fi
    exec "${launch[@]}" scripts.train_v2 "${shared[@]}" --out "$run" --steps "${STEPS:-50000}" "${options[@]}" "$@" ;;
eval)
    exec "${launch[@]}" scripts.train_v2 "${shared[@]}" --evaluate "$ckpt" --out "${OUT:-$run-eval}" --split test --val-batches 64 --eval-pairs 32 "$@" ;;
probe)
    exec "${launch[@]}" scripts.g1v2.probe "${shared[@]}" --checkpoint "$ckpt" --out "${OUT:-$run-probe}" --split test "$@" ;;
esac
