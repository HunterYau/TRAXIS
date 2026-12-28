#!/bin/bash
# Batch 1, real plates, batch 2, each with its glue parts. Every step starts only if the one before passed; given again, it continues.
# Stop: touch outputs/STOP_PIPELINE; dataset510/venv/bin/python -m examples.dsm_adaptive_run stop       Progress: cat outputs/adaptive_status.txt
H=/mnt/nvme/hunter; cd $H/TRAXIS-adaptive-code || exit 1; mkdir -p outputs
exec 9> outputs/adaptive.lock; flock -n 9 || { echo "already running"; exit 1; }
export TMPDIR=$H/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="nice -n 19 $H/TRAXIS-extra/dataset510/venv/bin/python -B -u -W ignore"; RUN="$PY -m examples.dsm_adaptive_run"
say() { echo "$(date '+%F %T') $*" | tee -a outputs/adaptive_status.txt; }
stop() { say "PIPELINE STOPPED at: $*. Nothing after this was started."; exit 1; }
step() { local n="$1"; shift; [ -e outputs/STOP_PIPELINE ] && stop "$n (stopped by hand)"; say "start: $n"; "$@" || stop "$n"; say "passed: $n"; }
out() { case $1 in real) echo $H/real_plate_predictions;; *) echo $H/TRAXIS-adaptive/batch_$1;; esac; }
parts() { case $1 in real) echo $H/real_plate_predictions/glue_parts;; *) echo $H/TRAXIS-adaptive/glue_parts/batch_$1;; esac; }
split() { (cd $H/TRAXIS-glue && $PY -m examples.dsm_glue_tool split-all --data $H/dataset-1700 --fits $H/TRAXIS-adaptive-calculation/fits --walls $H/TRAXIS-adaptive-calculation/walls --plates $(out $1)/plates --out $(parts $1) --workers 12); }
set_() { step "plates: $1" $RUN $1; step "glue parts: $1" split $1; step "check of the glue parts: $1" $RUN glue $1; }
say "pipeline started (process $$)"
step "separate plan check" $PY -m examples.dsm_adaptive_check
step "5 test plates" $RUN trial
[ -e outputs/estimate.txt ] && grep -q PASSED outputs/estimate.txt || { step "time and disk estimate" bash -c "$RUN estimate | tee outputs/estimate.txt; exit \${PIPESTATUS[0]}"; }
set_ 1; set_ real
if $RUN time2; then set_ 2; else say "batch 2 NOT started: it does not fit into the 10 hours"; fi
step "all checksums" $RUN verify
step "lists, READMEs, checksums" $RUN finish
say "ALL DONE"
