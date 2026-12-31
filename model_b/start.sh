#!/bin/bash
# In tmux: bash model_b/start.sh MODULE. If someone else uses the graphics card: try again every 10 minutes, never stop their programs.
cd ~/TRAXIS-model-b-code; L=~/TRAXIS-model-b/logs/$1.log
for i in $(seq 100); do
  [ -e ~/SIGN_PROBLEM.txt ] && { echo "SIGN_PROBLEM.txt is there, nothing is started" >> $L; exit 1; }
  PYTHONPATH=~/TRAXIS-model-b-code nice -n 10 ~/TRAXIS-ai/env/bin/python -B -u -m model_b.$1 >> $L 2>&1; r=$?; echo "end $1: $r $(date '+%F %T')" >> $L
  [ $r = 75 ] || exit $r; sleep 600
done
