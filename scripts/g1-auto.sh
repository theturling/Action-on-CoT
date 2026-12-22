#!/usr/bin/env bash
# Bootstrap G1 v3 on a Linux host with only system Python, curl and tar.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
exec python3 -m scripts.g1v3.bootstrap "$@"
