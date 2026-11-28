#!/usr/bin/env bash
# Installs only into this isolated checkout. Does not run the research queue.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON_BIN="${TRAXIS_PYTHON:-python3.12}"
"$PYTHON_BIN" -c 'import sys,platform; assert sys.version_info[:2]==(3,12) and sys.platform=="linux" and platform.machine()=="x86_64"'
if [ ! -d .venv-runpod ]; then "$PYTHON_BIN" -m venv .venv-runpod; fi
.venv-runpod/bin/python -m pip install --require-hashes --only-binary=:all: -r tools/runpod/requirements-linux-lock.txt -r tools/runpod/requirements-lts-eigensolver-linux-lock.txt
.venv-runpod/bin/python -m pip install --only-binary=:all: -r requirements-plots.txt
.venv-runpod/bin/python -m pip check
source tools/runpod/cuda12_env.sh
export CUDA_PATH="$(pwd)/.venv-runpod/lib/python3.12/site-packages/nvidia/cuda_runtime"
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-/tmp/traxis-fourth-order-cupy}"
.venv-runpod/bin/python tools/runpod/fourth_order/preflight.py --gpu --output outputs/fourth-order-environment.json
echo 'H100 compatibility and tiny FP64 graph check complete; queue has not started.'
