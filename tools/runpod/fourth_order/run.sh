#!/usr/bin/env bash
# Explicit launch only. Does not start, stop, pause or terminate a pod.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source tools/runpod/cuda12_env.sh
export CUDA_PATH="$(pwd)/.venv-runpod/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-/tmp/traxis-fourth-order-cupy}"
exec .venv-runpod/bin/python tools/runpod/fourth_order/remote.py launch --python .venv-runpod/bin/python --root "${TRAXIS_FOURTH_ROOT:-outputs/simulation-runs/fourth-order-h100-001}"
