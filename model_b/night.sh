#!/bin/bash
# The whole night in tmux: bash model_b/night.sh
cd ~/TRAXIS-model-b-code; L=~/TRAXIS-model-b/logs; P="env PYTHONPATH=$PWD nice -n 10 $HOME/TRAXIS-ai/env/bin/python -B -u -m"
bash model_b/start.sh run || { echo "the chain stopped, see run.log $(date)" >> $L/night.log; exit 1; }
$P model_b.pictures >> $L/pictures.log 2>&1; $P model_b.report >> $L/report.log 2>&1; bash model_b/finish.sh >> $L/finish.log 2>&1; echo "NIGHT FINISHED $(date)" >> $L/night.log
