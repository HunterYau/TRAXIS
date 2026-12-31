#!/bin/bash
# After the night: checksums of all finished work again, code bundle, checksums of this folder.  bash model_b/finish.sh
O=~/TRAXIS-model-b; cd ~/TRAXIS-model-b-code || exit 1
bash $O/checksums/make.sh at_end; cd $O/checksums
if diff <(cat before.sha256) at_end.sha256 > difference.txt; then echo "FINISHED WORK UNCHANGED"; else echo "SOMETHING DIFFERS"; head difference.txt; fi
cd ~/TRAXIS-model-b-code; git bundle create $O/model-b.bundle research/model-b 2>&1 | tail -1; git bundle verify $O/model-b.bundle 2>&1 | tail -1
git branch -v --no-abbrev > $O/checksums/branches_after.txt; diff <(sed 's/^..//' $O/checksums/branches_before.txt | grep -v model-b) <(sed 's/^..//' $O/checksums/branches_after.txt | grep -v model-b) && echo "OTHER BRANCHES UNCHANGED"
cd $O; find . -type f ! -path './tmp/*' ! -name SHA256SUMS ! -path './logs/*' -print0 | sort -z | xargs -0 -P 8 -n 50 sha256sum | sort -k2 > SHA256SUMS; sha256sum -c --quiet SHA256SUMS && echo "$(wc -l < SHA256SUMS) FILES WITH CHECKSUMS, ALL OK"; du -sh .
