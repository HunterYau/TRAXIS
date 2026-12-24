#!/bin/bash
# Runs one rehearsal step when the computer has room for it:  bash rehearsal/when_free.sh rehearsal.recon train ...
# Waits until 4.5 GB RAM is free (a step may use 2.4 GB, + 1 GB margin, + 1 GB so a growing simulation is not squeezed), and while another heavy GPU job runs. When a step stops
# early (exit code 75: simulation needs RAM or GPU) its finished parts are saved, its memory is released, and it is started again later.
PY=../ai-reconstruction-v2/reconstruction_ai/.env-gpu/Scripts/python.exe
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
NEED=${NEED_MB:-4500}; said=""
while true; do
  while true; do
    ram=$(powershell -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)" | tr -d '\r')
    read -r gpu load < <(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',\r')
    if [ "$ram" -ge "$NEED" ] && [ "$gpu" -lt 2500 ]; then break; fi
    [ -z "$said" ] && echo "waiting since $(date +%H:%M): $ram MB RAM free (need $NEED), $gpu MB GPU memory used"; said=1
    if [ "$gpu" -ge 2500 ]; then sleep 600; else sleep 120; fi
  done
  [ -n "$said" ] && echo "starting at $(date +%H:%M)"; said=""
  "$PY" -B -W ignore -m "$@"; code=$?
  [ $code -ne 75 ] && exit $code
  sleep 60
done
