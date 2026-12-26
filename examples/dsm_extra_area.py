"""Known weak spot of the dataset: accepted training plates with a recess in the square x 90-115, y 55-80 mm of the eighth (and its 7 copies), against all other 25 mm squares. Reads records and plans only.

  python -m examples.dsm_extra_area <data folder of the 510 plates>
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj

SIDE, X0, Y0 = 25., 90., 55.


def eighth(q): x, y = min(q['x'], 500-q['x']), min(q['y'], 500-q['y']); return max(x, y), min(x, y)


def square(q): x, y = eighth(q); return int((x-X0)//SIDE), int((y-Y0)//SIDE)


def main(old):
    R = []
    for g, d in [('510', Path(old))]+[(g, dd.DATA/'extra'/g) for g in 'ABCD']:
        if (d/'run/records.jsonl').exists(): R += list({r['plate']: r for r in map(json.loads, (d/'run/records.jsonl').read_text(encoding='utf-8').splitlines())}.values())
    T = [r for r in R if r['split'] == 'train']; ok = collections.Counter(); no = collections.Counter(); S = collections.defaultdict(collections.Counter); size = lambda q: f'{q["diameter"]:g}x{q["depth"]:g}'
    for r in T:
        for k in {square(q) for q in r['defects']}: (ok if r['accepted'] else no)[k] += 1
        if r['accepted']: [S[square(q)].update([size(q)]) for q in r['defects']]
    pos = json.loads((dj.RES/'E1700_positions.json').read_text(encoding='utf-8'))['positions']; n = collections.Counter(square(q) for q in pos if q['split'] == 'train'); full = [k for k in {*ok, *no} if k != (0, 0) and X0+k[0]*SIDE-(Y0+k[1]*SIDE+SIDE) >= 0 and X0+(k[0]+1)*SIDE <= 250 and Y0+k[1]*SIDE >= 50]   # squares completely inside the eighth
    sizes = sorted({s for c in S.values() for s in c}, key=lambda s: tuple(map(float, s.split('x')))); mean = {s: float(np.mean([S[k][s] for k in full])) for s in sizes}; here = {s: S[0, 0][s] for s in sizes}; v = [ok[k] for k in full]
    out = dict(area_mm=dict(x=[X0, X0+SIDE], y=[Y0, Y0+SIDE], copies=8), plates_read=len(R), accepted_training_plates=ok[0, 0], refused_training_plates=no[0, 0], refused_share=no[0, 0]/max(1, ok[0, 0]+no[0, 0]), training_positions=n[0, 0], other_squares=dict(number=len(full), accepted_median=float(np.median(v)), accepted_min=min(v), accepted_max=max(v), refused_share=sum(no[k] for k in full)/max(1, sum(no[k]+ok[k] for k in full)), training_positions_median=float(np.median([n[k] for k in full]))),
               recesses_by_size=here, mean_of_other_squares_by_size=mean, sizes_missing=[s for s in sizes if not here[s]], sizes_rare=[s for s in sizes if 0 < here[s] < .5*mean[s]], per_square={f'x {X0+a*SIDE:g}-{X0+a*SIDE+SIDE:g}, y {Y0+b*SIDE:g}-{Y0+b*SIDE+SIDE:g}': dict(accepted=ok[a, b], refused=no[a, b]) for a, b in sorted({*ok, *no})})
    dj.dump('E1700_weak_area.json', out); return out


if __name__ == '__main__': print(json.dumps(main(sys.argv[1]), indent=1))
