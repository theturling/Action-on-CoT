#!/usr/bin/env bash
# One selected camera, the full G1 body and both hands. Reuse the v2 model cache.
set -euo pipefail
export AOC_G1_RELEASE=v3
export DATA="${DATA:-data/g1-v3}" RUN="${RUN:-runs/g1-v3}"
export AOC_V3_EYE="${EYE:-left}"
exec bash "$(dirname "$0")/g1-8x4090.sh" "$@"
