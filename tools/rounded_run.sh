#!/bin/bash
# tools/rounded_run.sh first|all     see tools/rounded_run.py
cd /mnt/nvme/hunter/TRAXIS-rounded || exit 1; mkdir -p outputs/rounded
exec 9> outputs/rounded/lock; flock -n 9 || { echo "already running"; exit 1; }
export CUDA_VISIBLE_DEVICES="" TMPDIR=/mnt/nvme/hunter/tmp
nice -n 19 ionice -c 3 /mnt/nvme/hunter/venv-tables/bin/python -B -u tools/rounded_run.py "$1" 9>&- 2>&1 | tee -a outputs/rounded/run.log
