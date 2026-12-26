#!/bin/bash
# Tasks 2 and 3 of 2026-12-26, after the glue split: reserved tables, 40 final-test plates, their glue split, packing. The same command continues after a stop.
# Status: outputs/extras/status.txt. A failed step is noted; what depends on it is left out; packing is done in any case, so that nothing is lost.
H=/mnt/nvme/hunter; E=$H/TRAXIS-extras; U=$E/final_test_unseen_sizes; cd $H/TRAXIS-extra || exit 1; mkdir -p outputs/extras
S=outputs/extras/status.txt; PY="nice -n 10 dataset510/venv/bin/python -u -W ignore"
export TMPDIR=$H/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9> outputs/extras/lock; flock -n 9 || { echo "already running"; exit 1; }
say() { echo "$(date '+%F %T') $*" | tee -a $S; }
step() { local n="$1"; shift; say "start: $n"; if "$@"; then say "passed: $n"; else say "FAILED: $n"; return 1; fi; }
commit() { git add docs examples tools; git diff --cached --quiet || git -c user.name=hunter -c user.email=hunter@wemby commit -qm "$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"; }
tables() { nice -n 10 $H/venv-tables/bin/python -u -W ignore -m examples.dsm_unseen tables 16 >> outputs/extras/unseen_tables.log 2>&1; }
split() { (cd $H/TRAXIS-glue && nice -n 10 $H/TRAXIS-extra/dataset510/venv/bin/python -u -W ignore -m examples.dsm_glue_tool split-all --data $H/dataset-1700 --plates $U/plates --out $E/glue_parts/final_test_unseen_sizes --workers 16); }
say "chain started (process $$)"
until flock -n $E/logs/task1.lock true; do sleep 10; done                                               # one heavy job at a time
if ! grep -q "TASK 1 ENDED" $E/logs/status.txt; then step "glue split, continued" bash $E/logs/task1_glue.sh; fi
if step "four reserved tables" tables && step "plan of the final-test plates" $PY -m examples.dsm_unseen plan && step "separate plan check" $PY -m examples.dsm_unseen_check; then
  commit "Final-test plates: four reserved tables, plan and its check"
  step "final-test plates" $PY -m examples.dsm_unseen run $U
  step "labels and checksums of the final-test plates" $PY -m examples.dsm_unseen look $U $H/TRAXIS-dataset
  step "glue split of the final-test plates" split
fi
step "independent check of all glue parts" $PY tools/pack_extras.py glue
commit "Final-test plates: results; packing of TRAXIS-extras"
step "pack" $PY tools/pack_extras.py pack
cp $S $E/logs/tasks_2_and_3_status.txt; cp outputs/extras/chain.log $E/logs/tasks_2_and_3.log 2>/dev/null
step "checksum list, read back" $PY tools/pack_extras.py sums
say "ALL ENDED"
