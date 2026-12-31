"""Used once on Wemby: copies the converted plates that fine-tuning needs. The signals of the final-test plates stay out, so they can't be used by mistake; only their lines in the lists stay, because the split check needs them."""
import json
from pathlib import Path
import shutil
import sys

A, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); parts = json.loads((A/'split.json').read_text())['parts']; rows = [json.loads(l) for l in (A/'plates.jsonl').read_text().splitlines()]
for f in ('dataset.json', 'split.json', 'plates.jsonl', 'glue_fixed.json', 'check.json'): shutil.copy2(A/f, OUT/f)
shutil.copytree(A/'healthy', OUT/'healthy', dirs_exist_ok=True); (OUT/'glue').mkdir(exist_ok=True); n = {}
for p in rows:
    k = parts.get(p['id'], 'left out'); n[k] = n.get(k, 0)+1
    if k in ('final_test', 'left out'): continue
    a = A/p['file'].replace('change/', 'glue/', 1); b = OUT/'glue'/a.name
    if not b.exists() or b.stat().st_size != a.stat().st_size: shutil.copy2(a, b)
print(n, 'copied without final_test')
