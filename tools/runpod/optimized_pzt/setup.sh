#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON_BIN="${TRAXIS_PYTHON:-python3.12}"
"$PYTHON_BIN" -c 'import sys,platform; assert sys.version_info[:2]==(3,12) and platform.machine()=="x86_64" and sys.platform=="linux"'
if [ ! -d .venv-runpod ]; then "$PYTHON_BIN" -m venv .venv-runpod; fi
.venv-runpod/bin/python -m pip install --require-hashes --only-binary=:all: -r tools/runpod/requirements-linux-lock.txt -r tools/runpod/requirements-lts-eigensolver-linux-lock.txt
.venv-runpod/bin/python -m pip install --only-binary=:all: -r requirements-plots.txt
.venv-runpod/bin/python -m pip check
source tools/runpod/cuda12_env.sh
export CUDA_PATH="$(pwd)/.venv-runpod/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-/tmp/traxis-optimized-pzt-cupy}"
.venv-runpod/bin/python tools/runpod/optimized_pzt/preflight.py --gpu --root "${TRAXIS_STUDY_ROOT:-outputs/simulation-runs/optimized-pzt-fixed-step-001}"
echo 'Environment and capacity checked. Full-plate propagation has not started.'
