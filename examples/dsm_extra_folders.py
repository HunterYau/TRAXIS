"""Accepted plates of the 510 and of the extra plates as hard links in train / validation / test, with index.csv, README and a check of the separation. The runners' own folders are only read.

  python -m examples.dsm_extra_folders <data folder of the 510 plates> <target folder>
"""
import collections
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_extra_area as area, dsm_store as st

SP = ('train', 'validation', 'test'); COLS = ['plate', 'split', 'group', 'holes', 'x1_mm', 'y1_mm', 'width1_mm', 'depth1_mm', 'position1', 'x2_mm', 'y2_mm', 'width2_mm', 'depth2_mm', 'position2', 'file', 'sha256']
README = """TRAXIS dataset: simulated plates with one or two flat round holes.

train/       for training only
validation/  for choosing settings during development
test/        ONLY for the final score. Do not train on it, do not choose settings with it, do not look at its results before the end.

index.csv lists every plate: split, group (510 = first run; A-D = extra plates), hole positions, widths and depths in mm, position number, file and SHA256.
A hole position (with its 8 mirrored and rotated copies) occurs in one folder only. Refused plates are not in here.
KNOWN WEAK SPOT: holes centred at x 90-115, y 55-80 mm and at the 7 mirrored and rotated copies of this square (near the corner sensors).
{weak}
More plates than elsewhere were refused there, because the calculation gave too much signal before the first possible arrival (more than 0.5 %). The cause is unknown.
Name this when reporting results, and look at the errors in this area separately.

shared/healthy_response.npz holds the signals of the plate without holes. The plate files hold the change against it (y).
"""


def home(x, y): return min((round(a, 4), round(b, 4)) for u, v in ((x, y), (y, x)) for a in (u, 500-u) for b in (v, 500-v))


def records(d):
    out = {}
    for l in (d/'run/records.jsonl').read_text(encoding='utf-8').splitlines():
        try: r = json.loads(l); out[r['plate']] = r
        except (json.JSONDecodeError, KeyError): pass
    return out


def main(old, target):
    old, T = Path(old), Path(target); number = {home(q['x'], q['y']): q['number'] for q in json.loads((dj.RES/'E1700_positions.json').read_text())['positions']}; plan = {p['plate']: p for f in ('F500_plan.json', 'E1700_plan.json') if (dj.RES/f).exists() for p in json.loads((dj.RES/f).read_text())['plates']}; rows = []; bad = []; where = collections.defaultdict(set)
    [(T/s).mkdir(parents=True, exist_ok=True) for s in (*SP, 'shared')]
    for g, d in [('510', old)]+[(g, dd.DATA/'extra'/g) for g in 'ABCD']:
        if not (d/'run/records.jsonl').exists(): continue
        for n, r in sorted(records(d).items()):
            if not r['accepted']: continue
            p = d/f'plates/{n}.npz'; sha = st.sha(p); q = plan[n]
            if sha != r['file']['sha256']: bad.append(f'{n}: checksum'); continue
            with np.load(p) as z: m = json.loads(str(z['meta']))
            if not (m['split'] == r['split'] == q['split'] and m['defects'] == q['defects'] and m['plate'] == n and m['accepted'] is True): bad.append(f'{n}: labels'); continue
            f = T/m['split']/f'{n}.npz'
            if not f.exists(): os.link(p, f)
            if not os.path.samefile(p, f): bad.append(f'{n}: another file is in the way')
            c = []
            for h in m['defects']: k = home(h['x'], h['y']); where[k].add(m['split']); c += [h['x'], h['y'], h['diameter'], h['depth'], number[k]]
            rows.append([n, m['split'], g, len(m['defects']), *c, *['']*(10-len(c)), f'{m["split"]}/{n}.npz', sha])
    for s in ('', '.json'):
        if not (T/f'shared/healthy_response.npz{s}').exists(): os.link(dd.DATA/f'shared/healthy_response.npz{s}', T/f'shared/healthy_response.npz{s}')
    with open(T/'index.csv.tmp', 'w', newline='', encoding='utf-8') as h: c = csv.writer(h); c.writerow(COLS); c.writerows(rows)
    os.replace(T/'index.csv.tmp', T/'index.csv'); a = area.main(old); o = a['other_squares']; (T/'README.txt').write_text(README.format(weak=f'{a["accepted_training_plates"]} accepted training plates have a hole there (other squares of 25 x 25 mm: {o["accepted_median"]:g} in the middle, {o["accepted_min"]} to {o["accepted_max"]}); {a["refused_share"]:.0%} of the training plates there were refused (elsewhere {o["refused_share"]:.0%}).\nHole sizes (width x depth, mm) missing there: {", ".join(a["sizes_missing"]) or "none"}; rare there: {", ".join(a["sizes_rare"]) or "none"}.'), encoding='utf-8')
    # check, from the folders themselves
    there = collections.Counter(p.stem for s in SP for p in (T/s).glob('*.npz')); listed = {r[0]: r for r in rows}
    if set(there) != set(listed): bad.append(f'folders and index differ: {sorted(set(there) ^ set(listed))[:10]}')
    if any(v != 1 for v in there.values()): bad.append('a plate in two folders')
    seen = collections.defaultdict(set)
    for s in SP:
        for p in (T/s).glob('*.npz'):
            with np.load(p) as z: m = json.loads(str(z['meta']))
            if m['split'] != s: bad.append(f'{p.stem}: in {s}, label {m["split"]}')
            for h in m['defects']: seen[home(h['x'], h['y'])].add(s)
    two = [k for k, v in seen.items() if len(v) > 1]
    if two: bad.append(f'{len(two)} positions in two folders')
    tr = np.array([k for k, v in seen.items() if v == {'train'}]); near = {}
    for s in SP[1:]:
        H = np.array([(a, b) for k, v in seen.items() if s in v for u, w in (k, k[::-1]) for a in (u, 500-u) for b in (w, 500-w)]); near[s] = float(np.hypot(*(tr[:, None]-H[None]).transpose(2, 0, 1)).min()) if len(H) and len(tr) else None
        if near[s] is not None and near[s] < 7: bad.append(f'{s}: training position {near[s]:.2f} mm away')
    out = dict(passed=not bad, problems=bad[:30], plates=len(rows), per_split=dict(collections.Counter(r[1] for r in rows)), per_group_and_split={f'{a} {b}': c for (a, b), c in sorted(collections.Counter((r[2], r[1]) for r in rows).items())}, positions_in_two_folders=len(two), nearest_training_mm=near)
    dj.dump('E1700_folders_check.json', out); print(json.dumps(out, indent=1)); print('separation check', 'PASSED' if not bad else 'FAILED'); return not bad


if __name__ == '__main__': sys.exit(0 if main(*sys.argv[1:3]) else 1)
