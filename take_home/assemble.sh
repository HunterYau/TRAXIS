#!/bin/bash
# Used on Wemby: puts TRAXIS-takehome together from committed code, results and AIs. Only copies; run it again to refresh. The branch research/take-home must be committed.
set -euo pipefail
H=/mnt/nvme/hunter; O=$H/TRAXIS-takehome; A=$H/TRAXIS-ai; R=$H/TRAXIS-takehome-code; export TMPDIR=$H/tmp
[ -z "$(git -C $R status --short)" ] || { echo "commit first"; exit 1; }
# program: only what is needed to run
rm -rf $O/program.new; mkdir -p $O/program.new; git -C $R archive HEAD take_home reconstruction_ai adaptive_ai plate_recordings traxis | tar -x -C $O/program.new; rm -rf $O/program.new/reconstruction_ai/large/results $O/program.new/adaptive_ai/results $O/program.new/reconstruction_ai/evidence; cp $R/take_home/requirements-windows-*.txt $O/program.new/; P=$O/program.new; rm -rf $P/reconstruction_ai/large/tests $P/reconstruction_ai/large/{LINUX.md,adaptive_night.py,adaptive_again.py,setup_linux.py} $P/take_home/{assemble.sh,build_ai.py,plates_for_home.py,make_selftest.py,results_README.txt}; sed -i 's#"data_folder": "/mnt/nvme/hunter"#"data_folder": "."#' $P/reconstruction_ai/large/settings.json          # only used on Wemby, everything is in the code bundle
rm -rf $O/program; mv $O/program.new $O/program
cp $R/take_home/README.md $O/START_HERE.md
# code: every repository with its whole history
mkdir -p $O/code; : > $O/code/README.txt
for n in TRAXIS-ai-code TRAXIS TRAXIS-extra TRAXIS-adaptive-code TRAXIS-glue; do
  git -C $H/$n bundle create -q $O/code/$n.tmp --all HEAD; mv $O/code/$n.tmp $O/code/$n.bundle; git -C $H/$n bundle verify -q $O/code/$n.bundle > /dev/null; t=$(mktemp -d $TMPDIR/bundle_XXXXXX); git clone -q --bare $O/code/$n.bundle $t/x; [ "$(git -C $t/x for-each-ref --format='%(objectname)' refs/heads | sort -u | md5sum)" = "$(git -C $H/$n for-each-ref --format='%(objectname)' refs/heads | sort -u | md5sum)" ]; rm -rf "$t"
  { echo "$n.bundle"; git -C $H/$n for-each-ref --format='    %(refname:short)  %(objectname:short)  %(contents:subject)' refs/heads; } >> $O/code/README.txt
done
cat >> $O/code/README.txt <<'T'

TRAXIS-ai-code        both AIs, all tests, the RL side test (research/rl-side-test) and this take-home program (research/take-home)
TRAXIS                the simulator's branch for the plates and scattering tables
TRAXIS-extra          more plates (1,700) and rounded corners
TRAXIS-adaptive-code  the plates for the adaptive AI
TRAXIS-glue           the tables for the glue under the PZTs
T
# results
mkdir -p $O/results; rsync -a --exclude='*.pt' $A/results/ $O/results/first_ai_and_checks/
for n in varied varied_2 varied_3 varied_4 varied_5 varied_6 varied_7 varied_8; do [ -d $A/$n/results ] && rsync -a --exclude='*.pt' $A/$n/results/ $O/results/$n/; done
rsync -a --exclude='*.pt' $A/varied_8/final_test/ $O/results/final_test_scans/; mkdir -p $O/results/reports; for f in rehearsal/REPORT.md reconstruction_ai/large/GUIDE.md reconstruction_ai/large/LINUX.md; do [ -f $R/$f ] && cp $R/$f $O/results/reports/$(echo $f | tr / _); done
cp $R/take_home/results_README.txt $O/results/README.txt; rsync -a --exclude=__pycache__ $H/TRAXIS-visuals $O/results/
[ -d $H/TRAXIS-visuals-2 ] && rsync -a --exclude=__pycache__ --exclude=frames $H/TRAXIS-visuals-2 $O/results/
rsync -a --exclude='work' --exclude='tmp' $H/TRAXIS-rl-results/ $O/results/RL_side_test/; mkdir -p $O/results/RL_side_test/work; rsync -a --include='*.pt' --exclude='*' $H/TRAXIS-rl-results/work/ $O/results/RL_side_test/work/
# checks: no Linux folders in what the program reads; checksums
if grep -rIl "/mnt/nvme" $O/program $O/ai/*.json $O/finetune/plan.json $O/finetune/plates/*.json* $O/example_scans $O/START_HERE.md; then echo "Linux path found"; exit 1; fi
cd $O; find ai selftest example_scans -type f ! -path '*/result/*' ! -name SHA256SUMS.txt | sort | xargs -d '\n' sha256sum > selftest/SHA256SUMS.txt
find . -type f ! -name SHA256SUMS_ALL.txt ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 -P 8 -n 200 sha256sum | sort -k2 > SHA256SUMS_ALL.txt; echo "$(wc -l < SHA256SUMS_ALL.txt) files, $(du -sh . | cut -f1)"
