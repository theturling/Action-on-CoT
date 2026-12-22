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
data=${DATA:-${BASE_DATA:-data/g1}}
base_data=${BASE_DATA:-$data}
release=${AOC_G1_RELEASE:-v2}
if [[ "$release" == v3 ]]; then
    base_data=$data
    if [[ $AOC_V3_EYE != left && $AOC_V3_EYE != right ]]; then
        echo "EYE must be left or right." >&2
        exit 2
    fi
    if [[ -f "$data/index.jsonl" && ! -f "$data/v3.json" && ! -f "$data/.v3-download" ]]; then
        echo "Use a new DATA directory for G1 v3. Preserving $data." >&2
        exit 2
    fi
elif [[ "$release" != v2 || -f "$data/v3.json" || -f "$data/.v3-download" ]]; then
    echo "For G1 v3 use scripts/g1-v3.sh. Check DATA." >&2
    exit 2
fi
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
if [[ "$mode" != prepare && "$mode" != smoke ]]; then
    # Count CUDA's logical devices. Physical ordinals may be sparse or UUIDs.
    nproc=$("$py" - "$mode" "$run" <<'PY'
import json
import os
import sys
from pathlib import Path

import torch

count = torch.cuda.device_count()
if not 5 <= count <= 8:
    sys.exit(f"Detected {count} visible GPUs. Select 5–8 with CUDA_VISIBLE_DEVICES, or use prepare for download only.")
if not torch.distributed.is_nccl_available():
    sys.exit("NCCL is required for distributed GPU execution.")
mode, directory = sys.argv[1:]
run = Path(directory)
if mode == "train" and (run / "latest.pt").is_file() and (run / "run.json").is_file():
    meta = json.loads((run / "run.json").read_text())
    previous = meta["world"]
    if "hashes" in meta:
        saved_eye = meta["hashes"].get("eye")
        expected = os.environ.get("AOC_V3_EYE") if os.environ.get("AOC_G1_RELEASE")=="v3" else None
        if saved_eye != expected:
            sys.exit("Release or camera differs from the previous training. Choose a new RUN directory.")
    if previous != count:
        sys.exit(f"{run} used {previous} GPUs. Resume with {previous} GPUs or set RUN to a new directory for {count} GPUs.")
print(count)
PY
    )
fi
# Expanded RGB sets have a different index. Verify their original pinned release.
if [[ $release == v2 && -z ${BASE_DATA:-} && -f "$data/expansion.json" ]]; then
    base_data=$("$py" - "$data/expansion.json" <<'PY'
import json
import sys
from pathlib import Path

base = Path(json.loads(Path(sys.argv[1]).read_text())["data"])
if not base.is_absolute() or not (base / "index.jsonl").is_file():
    sys.exit("Expanded dataset source missing. Set BASE_DATA to the original G1 release directory.")
print(base)
PY
    )
fi
if [[ $release == v3 ]]; then
    mkdir -p "$data"
    touch "$data/.v3-download"
    if [[ $mode == smoke ]]; then
        export AOC_V3_EYE=left
        "$py" -m scripts.g1v2.fetch --data-only --data "$base_data" --workers "$workers" --dataset g1-v3-preview
        data="$base_data/preview"
    else
        "$py" -m scripts.g1v2.fetch --data-only --data "$base_data" --workers "$workers" --dataset g1-v3
    fi
else
    "$py" -m scripts.g1v2.fetch --data-only --data "$base_data" --workers "$workers"
fi
"$py" -m scripts.g1v2.wheels "$base_data/training-linux-x86_64.zip" --venv "$runtime"
python_bin="$runtime/bin/python"
export PYTHONNOUSERSITE=1
if [[ "$mode" == smoke ]]; then
    exec "$python_bin" -m scripts.train_v2 --smoke --data "$data" --pair-every 2 --steps 4 --out "$(mktemp -d ./smoke-XXXXXX)" "$@"
fi
if [[ $release == v3 ]]; then
    video_options=(--workers "${VIDEO_WORKERS:-$workers}")
    if [[ ${KEEP_VIDEO:-0} == 1 ]]; then video_options+=(--keep); fi
    echo "G1 v3: preparing $AOC_V3_EYE head camera at $data (one-time transfer about 789 GB)."
    "$python_bin" -m scripts.g1v3.camera --data "$data" --manifest configs/g1-v3.json \
        "${video_options[@]}"
fi
"$py" -m scripts.g1v2.fetch --weights-only --weights "$weights" --workers "$workers"
if [[ "$mode" == prepare ]]; then exit 0; fi
echo "Launching $mode on $nproc GPUs (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-all})"
launch=("$python_bin" -m torch.distributed.run --nproc_per_node="$nproc" --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29500}" -m)
shared=(--data "$data" --weights "$weights")
ckpt=${CKPT:-$run/best.pt}
case "$mode" in
train)
    options=(--steps "${STEPS:-50000}")
    if [[ -f "$run/latest.pt" ]]; then options+=(--resume)
    elif [[ "${INIT:-1}" == 1 ]]; then options+=(--init "$base_data/step5000.safetensors")
    fi
    exec "${launch[@]}" scripts.train_v2 "${shared[@]}" --out "$run" "${options[@]}" "$@" ;;
eval)
    exec "${launch[@]}" scripts.train_v2 "${shared[@]}" --evaluate "$ckpt" --out "${OUT:-$run-eval}" --split test --val-batches 64 --eval-pairs 32 "$@" ;;
probe)
    exec "${launch[@]}" scripts.g1v2.probe "${shared[@]}" --checkpoint "$ckpt" --out "${OUT:-$run-probe}" --split test "$@" ;;
esac
