#!/bin/bash
# All steps of the extra plates, one after the other. Every step starts only if the one before passed. Given again, it continues.
# Usage: extra_pipeline.sh [process id to wait for]        Stop: touch outputs/STOP_PIPELINE; dataset510/venv/bin/python -m examples.dsm_extra_run stop
cd /mnt/nvme/hunter/TRAXIS-extra || exit 1
exec 9> outputs/pipeline.lock; flock -n 9 || { echo "already running"; exit 1; }
OLD=/mnt/nvme/hunter/data/usb_import/dataset-510-package; TARGET=/mnt/nvme/hunter/TRAXIS-dataset; RES=docs/research-results/dsm/dataset_prep; PY="nice -n 19 dataset510/venv/bin/python -u -W ignore"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
say() { echo "$(date '+%F %T') $*" | tee -a outputs/pipeline_status.txt; }
stop() { say "PIPELINE STOPPED at: $*. Nothing after this was started."; exit 1; }
step() { local n="$1"; shift; [ -e outputs/STOP_PIPELINE ] && stop "$n (stopped by hand)"; say "start: $n"; "$@" || stop "$n"; say "passed: $n"; }
save() { git add docs examples tools && { git diff --cached --quiet || git -c user.name=hunter -c user.email=hunter@wemby commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"; }; }
plan() { if [ -e $RES/E1700_plan.json ] && [ -d /mnt/nvme/hunter/dataset-1700/extra/trial ]; then echo "plan already in use, not written again"; else $PY -m examples.dsm_extra_plan plan; fi; }
stored() { cp $RES/E1700_positions.json outputs/positions_before.json; $PY -m examples.dsm_extra_plan positions && $PY - <<'P'
import json, sys
a, b = (json.load(open(f))['positions'] for f in ('outputs/positions_before.json', 'docs/research-results/dsm/dataset_prep/E1700_positions.json'))
k = lambda L: [(q['number'], q['x'], q['y'], q['split'], q['widths_mm']) for q in L]
ok = k(a) == k(b) and len(b) == 460 and all(q['fit_stored'] and q['wall_stored'] for q in b); print('same 460 positions, all fits and walls stored:', ok); sys.exit(not ok)
P
}
folders() {
  if [ -e $TARGET ]; then echo "$TARGET is already there"; return 1; fi
  $PY -m examples.dsm_extra_folders $OLD $TARGET.partial && mv -T $TARGET.partial $TARGET            # the final name appears only after the separation check has passed
}
say "pipeline started (process $$)"
if [ -n "$1" ]; then say "waiting for the tables and new positions (process $1)"; while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
step "tables, all judged by the corrected rule" nice -n 19 /mnt/nvme/hunter/venv-tables/bin/python -u -W ignore -m examples.dsm_extra_tables 16
step "200 new positions" $PY -m examples.dsm_extra_run positions
step "position list complete" stored
step "plan" plan
step "separate plan check" $PY -m examples.dsm_extra_check
save "Extra plates: tables, position list, plan and its check"
step "trial plates" $PY -m examples.dsm_extra_run trial
step "groups A, D, C, B" $PY -m examples.dsm_extra_run run
step "verify" $PY -m examples.dsm_extra_run verify
step "dataset folders and separation check" folders
$PY -m examples.dsm_extra_report $OLD $TARGET $TARGET/REPORT.txt > /dev/null && cp $TARGET/REPORT.txt outputs/REPORT.txt || say "report could not be written (the dataset itself passed)"
save "Extra plates: results and separation check"
say "ALL DONE. Copy this folder: $TARGET"
