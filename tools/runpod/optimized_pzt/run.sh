#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source tools/runpod/cuda12_env.sh
export CUDA_PATH="$(pwd)/.venv-runpod/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-/tmp/traxis-optimized-pzt-cupy}"
exec .venv-runpod/bin/python tools/runpod/optimized_pzt/remote.py launch --python .venv-runpod/bin/python --root "${TRAXIS_STUDY_ROOT:-outputs/simulation-runs/optimized-pzt-fixed-step-001}" "$@"
