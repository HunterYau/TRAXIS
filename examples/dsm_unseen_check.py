"""Independent check of U40_plan.json: numpy and the plan files only, none of the planning code. Exit 1 if anything is wrong.

  python -m examples.dsm_unseen_check [plan file]
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

from examples.dsm_extra_check import L, LIMIT, PZT, RES, RESERVED, home, key, smallest_angle                # the geometry helpers of the other independent check


def main(file=None):
    U = json.loads(Path(file or RES/'U40_plan.json').read_text()); P = U['plates']; F, E = (json.loads((RES/n).read_text())['plates'] for n in ('F500_plan.json', 'E1700_plan.json')); bad = []; no = lambda c, t: bad.append(t) if c else None; size = lambda q: (float(q['diameter']), float(q['depth'])); R = {(float(a), float(b)) for a, b in RESERVED}
    S = [tuple(map(float, s)) for s in U['sizes']]; no(not set(S) <= R or len(set(S)) != len(S), 'sizes that are not the reserved ones'); no(len(P) != 10*len(S), f'{len(P)} plates for {len(S)} sizes'); no([p['plate'] for p in P] != [f'U{i+1:03d}' for i in range(len(P))], 'names'); no(any((p['split'], p['kind']) != ('test', 'unseen_size') for p in P), 'label')
    for k, s in enumerate(S): B = P[10*k:10*k+10]; no(sum(len(p['defects']) == 1 for p in B) != 8 or sum(len(p['defects']) == 2 for p in B) != 2, f'{s}: not 8 + 2'); no(not all(s in map(size, p['defects']) for p in B), f'{s}: a plate without this size')
    where = collections.defaultdict(set); [where[home(q)].add(p['split']) for p in F+E for q in p['defects']]; test = {h for h, v in where.items() if v == {'test'}}; no(len(test) != 30, f'{len(test)} test positions'); no(any(home(q) not in test for p in P for q in p['defects']), 'a position that is not a test position')
    bare = lambda p: key([dict(q, diameter=0, depth=0) for q in p['defects']]); have = {bare(p) for p in F+E if len(p['defects']) == 2 and p['split'] == 'test'}; mine = [bare(p) for p in P if len(p['defects']) == 2]; no(not set(mine) <= have, 'a pair that does not exist'); no(len(set(mine)) != len(mine), 'a pair twice')
    no(max(collections.Counter(key(p['defects']) for p in F+E+P).values()) > 1, 'duplicates'); no(any(size(q) in R for p in F+E for q in p['defects']), 'a reserved size in the dataset plans'); no(any(p['plate'] in {x['plate'] for x in F+E} for p in P), 'a name used before')
    for p in P:
        for q in p['defects']:
            r = q['diameter']/2; no(size(q) not in S, f'{p["plate"]}: size {size(q)}'); no(any(abs(q[c]/2.5-round(q[c]/2.5)) > 1e-9 for c in 'xy'), f'{p["plate"]}: off the grid'); no(min(q['x'], q['y'], L-q['x'], L-q['y'])-r < 40-1e-9, f'{p["plate"]}: too near to an edge'); no(min(np.hypot(q['x']-x, q['y']-y) for x, y in PZT)-r-3.5 < 40-1e-9, f'{p["plate"]}: too near to a PZT')
        if len(p['defects']) == 2: a, b = p['defects']; no(np.hypot(a['x']-b['x'], a['y']-b['y'])-(a['diameter']+b['diameter'])/2 < 20-1e-9, f'{p["plate"]}: holes too close'); no(smallest_angle((a['x'], a['y']), (b['x'], b['y'])) < LIMIT, f'{p["plate"]}: edge angle')
    out = dict(passed=not bad, problems=bad[:30], plates=len(P), holes=dict(collections.Counter(len(p['defects']) for p in P)), holes_per_size={f'{a:g}x{b:g}': c for (a, b), c in sorted(collections.Counter(size(q) for p in P for q in p['defects']).items())}, different_positions=len({home(q) for p in P for q in p['defects']}), different_pairs=len(set(mine)))
    if not file: (RES/'U40_plan_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out)); print('plan check', 'PASSED' if not bad else 'FAILED'); return not bad


if __name__ == '__main__': sys.exit(0 if main(*sys.argv[1:2]) else 1)
