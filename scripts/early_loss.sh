#!/usr/bin/env bash
# Arguments are the visible, authorized devices for the three matched seeds.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
data=${DATA:-data/pilot}
out=${OUT:-runs/streams}
mkdir -p "$out"
devices=("$@")
if [[ ${#devices[@]} != 3 ]]; then echo "expected three GPU UUIDs" >&2; exit 2; fi
pids=()
for idx in 0 1 2; do
    s=$((42+idx))
    CUDA_VISIBLE_DEVICES="${devices[$idx]}" python -u -m scripts.train_duplex --data "$data" --micro --limit-gib 3 --early --steps 3200 --save-every 400 --val-every 400 --val-per-task 24 --seed "$s" --out "$out/early_$s" > "$out/early_$s.log" 2>&1 &
    pids+=($!)
done
for job in "${pids[@]}"; do wait "$job"; done
CUDA_VISIBLE_DEVICES="${devices[0]}" python -u -m scripts.probe_streams "$data" "$out"/early_{42,43,44} --out "$out/early.json"
