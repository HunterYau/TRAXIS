#!/bin/bash
# The whole chain once on ARTIFICIAL PLATES - NOT REALISTIC, with the commands of reconstruction_ai/large/GUIDE.md in their order and very short trainings.
#   bash rehearsal/large_chain.sh          start it again to continue; every step waits until 4 GB of RAM is free and no other heavy GPU job runs
D="E:/TRAXIS Project Outputs/two-ai-rehearsal/large/test-datasets/made-up-300"; W="E:/TRAXIS Project Outputs/two-ai-rehearsal/large/chain"; R=reconstruction_ai/large/results/chain
mkdir -p $R
SMALL="training.plates_on_gpu=150 training.checking_plates=12 adaptive.passes=1 adaptive.measurements=20"
run() { local n=$1; shift; [ -f "$W.$n.done" ] && return; echo "== $n"; local t=$SECONDS; NEED_MB=${NEED_MB:-4000} bash rehearsal/when_free.sh reconstruction_ai.large "$@" --folder "$W" --results $R; local c=$?; [ $c -ne 0 ] && { echo "stopped at $n, code $c"; exit $c; }; echo "$n $((SECONDS-t)) s" | tee -a "$R/times.txt"; touch "$W.$n.done"; }
run check check "$D" && run split split "$D"
run trial trial "$D" --set $SMALL trial.steps=${TRIAL:-120}
run train-first-half train "$D" --set $SMALL training.steps=${STEPS:-600} training.check_every=150 --stop-after 300
run train train "$D" --set $SMALL training.steps=${STEPS:-600} training.check_every=150
run prepare adaptive "$D" prepare --set $SMALL
run labels adaptive "$D" labels --set $SMALL
run adaptive-train adaptive "$D" train --epochs 4 --set $SMALL
run compare adaptive "$D" compare --set $SMALL
run final-test final-test "$D" --set $SMALL
