#!/bin/bash
# In tmux: bash rl_side_test/start.sh MODULE. If someone else uses the graphics card: try again every 10 minutes, never stop their programs.
cd ~/TRAXIS-rl; L=~/TRAXIS-rl-results/logs/$1.log
for i in $(seq 100); do
  [ -e ~/SIGN_PROBLEM.txt ] && { echo "SIGN_PROBLEM.txt is there, nothing is started" >> $L; exit 1; }
  PYTHONPATH=~/TRAXIS-rl nice -n 10 ~/TRAXIS-ai/env/bin/python -B -u -m rl_side_test.$1 >> $L 2>&1; r=$?; echo "end $1: $r $(date '+%F %T')" >> $L
  [ $r = 75 ] || exit $r; sleep 600
done
