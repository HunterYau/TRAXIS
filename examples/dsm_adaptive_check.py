"""Independent check of A500_plan.json and R06_plan.json: numpy and the plan files only, none of the planning code. Exit 1 if anything is wrong.

  python -m examples.dsm_adaptive_check
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1]/'docs/research-results/dsm/dataset_prep'; L = 500.; PZT = [(40, 40), (250, 40), (460, 40), (460, 250), (460, 460), (250, 460), (40, 460), (40, 250)]
SIZES = {(D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)} | {(25, 1.4), (35, 1.4), (30, 1.1), (20, 1.1), (40, 1.1), (22.5, 1.75), (37.5, 1.75), (30, 1.75)}; UNSEEN = {(25, 1.), (25, 1.75), (35, 1.), (35, 1.75)}; WANT = {1: (200, 100), 2: (133, 67)}; LIMIT = .6
REAL = {'P02': [(205, 240, 30, 1.5)], 'P03': [(160, 180, 20, .75)], 'P03b': [(160, 180, 20, 1.5)], 'P04': [(315, 325, 40, 2)], 'P05': [(180, 172.5, 30, 1.5), (307.5, 190, 40, 2)], 'P06': [(200, 280, 30, 1.5), (290, 365, 30, 1.5)]}


def fold(q):
    """The one point of an eighth that stands for all 8 copies. Distances between folded points are the smallest over all copies."""
    a, b = sorted((abs(q[0]-250), abs(q[1]-250))); return round(a, 4), round(b, 4)


def near(A, B): A, B = np.array(sorted(A)), np.array(sorted(B)); return float(np.hypot(*(A[:, None]-B[None]).transpose(2, 0, 1)).min())


def smallest_angle(a, b):
    """Smallest angle (rad) between a plate edge and any straight path a -> b that is reflected at this edge first and then to and fro between it and the opposite one, up to 2.2 m."""
    out = 9.
    for ax in (0, 1):
        t = abs(a[1-ax]-b[1-ax])
        for u, v in ((a[ax], b[ax]), (L-a[ax], L-b[ax])):
            for m in range(1, 60):
                n = (m-1)*L+u+(v if m % 2 else L-v)
                if np.hypot(n, t) > 2200: break
                if t > 1e-9: out = min(out, float(np.arctan2(n, t)))
    return out


def main():
    load = lambda n: json.loads((RES/n).read_text())['plates']; F, E, U, A, R = (load(n) for n in ('F500_plan.json', 'E1700_plan.json', 'U40_plan.json', 'A500_plan.json', 'R06_plan.json')); bad = []; no = lambda c, t: bad.append(t) if c else None; xy = lambda q: (q['x'], q['y']); size = lambda q: (q['diameter'], q['depth'])
    pos = json.loads((RES/'E1700_positions.json').read_text())['positions']; held = {fold(xy(q)) for p in F+E+U if p['split'] in ('validation', 'test') for q in p['defects']}; held |= {fold(xy(p)) for p in pos if p['split'] != 'train'}; train = {fold(xy(q)) for p in F+E if p['split'] == 'train' for q in p['defects']} | {fold(xy(p)) for p in pos if p['split'] == 'train'}; real = {fold(q) for D in REAL.values() for q in D}; no(len(held) != 50, f'{len(held)} held-out positions instead of 50'); no(train & held, 'old plans: a position in two parts')
    names = [p['plate'] for p in F+E+U+A+R]; no(len(set(names)) != len(names), 'a plate name twice'); out = dict(batches={}); at = {}
    for p in A:
        D = p['defects']; n = p['plate']; no(p['split'] != 'train' or p['group'] != f'adaptive_batch_{p["batch"]}', f'{n}: wrong label'); no(len(D) != (1 if p['kind'] == 'one' else 2), f'{n}: number of holes')
        for q in D: at.setdefault(fold(xy(q)), set()).add(p['batch'])
    for p in A+R:
        D = p['defects']; n = p['plate']
        for q in D:
            r = q['diameter']/2; no(size(q) in UNSEEN, f'{n}: unseen size'); no(size(q) not in SIZES, f'{n}: unknown size {size(q)}'); no(any(abs(v/2.5-round(v/2.5)) > 1e-9 for v in xy(q)), f'{n}: off the grid'); no(min(*xy(q), L-q['x'], L-q['y'])-r < 40-1e-9, f'{n}: too near to an edge'); no(min(np.hypot(q['x']-x, q['y']-y) for x, y in PZT)-r-3.5 < 40-1e-9, f'{n}: too near to a PZT')
        if len(D) == 2: a, b = D; no(np.hypot(a['x']-b['x'], a['y']-b['y'])-(a['diameter']+b['diameter'])/2 < 20-1e-9, f'{n}: holes too close'); no(smallest_angle(xy(a), xy(b)) < LIMIT, f'{n}: edge reflection below 34.4 degrees')
    no(any(len(v) > 1 for v in at.values()), 'a position in both batches'); H = near(at, held); Q = near(at, real); T = near(at, train); no(H < 7.07, f'{H:.2f} mm from a validation or test position'); no(Q <= 3, f'{Q:.2f} mm from a real hole'); no(T <= 2, f'{T:.2f} mm from a training position')
    up = {h: h for h in at}

    def top(h):
        while up[h] != h: h = up[h]
        return h
    for p in A:
        if len(p['defects']) == 2: a, b = (top(fold(xy(q))) for q in p['defects']); no(a == b and fold(xy(p['defects'][0])) == fold(xy(p['defects'][1])), f'{p["plate"]}: the same position twice'); up[a] = b
    most = max(collections.Counter(top(h) for h in at).values()); no(most > 4, f'{most} linked positions'); key = lambda D: tuple(sorted((*fold(xy(q)), *map(float, size(q))) for q in D)); K = collections.Counter(key(p['defects']) for p in A if p['kind'] == 'one'); no(max(K.values()) > 1, 'a one-hole plate twice')
    for b, w in WANT.items():
        B = [p for p in A if p['batch'] == b]; h = [p for p in B if p['kind'] == 'one']; g = [p for p in B if p['kind'] == 'pair']; mine = [q for q, v in at.items() if b in v]; no((len(h), len(g)) != w, f'batch {b}: {len(h)} + {len(g)} plates'); no(len({fold(xy(p['defects'][0])) for p in h}) != len(h), f'batch {b}: a one-hole position twice'); d = [near([q], train) for q in mine]; c1 = collections.Counter(size(p['defects'][0]) for p in h); c2 = collections.Counter(size(q) for p in g for q in p['defects']); no(max(c1.values())-min(c1.values()) > 1 or len(c1) != 17, f'batch {b}: one-hole sizes not balanced {c1}'); no(max(c2.values())-min(c2.values()) > 2 or len(c2) != 17, f'batch {b}: two-hole sizes not balanced {c2}')
        z = collections.Counter((int(q['x'] > 250), int(q['y'] > 250)) for p in B for q in p['defects']); n = sum(z.values()); no(min(z.values()) < .2*n, f'batch {b}: quarters of the plate not balanced {z}'); xs = collections.Counter(min(int((max(f)-0)//50), 9) for f in mine)
        out['batches'][b] = dict(plates=len(B), one_hole=len(h), two_hole=len(g), positions=len(mine), to_training_mm={str(k): v for k, v in sorted(collections.Counter(np.round(d, 2).tolist()).items())}, nearest_mm=dict(training=min(d), validation_and_test=near(mine, held), real_holes=near(mine, real), each_other=min(near([q], [r for r in mine if r != q]) for q in mine)), holes_per_quarter=sorted(z.values()), plates_with_size={f'{s[0]:g}x{s[1]:g}': [c1[s], sum(any(size(q) == s for q in p['defects']) for p in g)] for s in sorted(SIZES)}, distance_between_two_holes_mm=[float(f([np.hypot(p['defects'][0]['x']-p['defects'][1]['x'], p['defects'][0]['y']-p['defects'][1]['y']) for p in g])) for f in (min, np.median, max)])
    b1, b2 = ([q for q, v in at.items() if b in v] for b in (1, 2)); no(min(near([q], train) for q in b1) < max(near([q], train) for q in b2)-1e-6, 'batch 2 has a position farther from training than one of batch 1')
    no({p['plate']: [(q['x'], q['y'], *size(q)) for q in p['defects']] for p in R} != {k: [tuple(map(float, q)) for q in v] for k, v in REAL.items()} or any(p['split'] in ('train', 'validation', 'test') for p in R), 'real plates differ from the list, or have a wrong label')
    no(sum(smallest_angle(*map(xy, p['defects'])) < LIMIT for p in F if len(p['defects']) == 2) != 2, 'angle rule: other than the 2 known plates of the 510 plan')
    out.update(passed=not bad, problems=bad[:50], largest_number_of_linked_positions=most, nearest_mm=dict(validation_and_test=H, real_holes=Q, training=T), between_batches_mm=near(b1, b2), smallest_edge_angle_deg=float(np.degrees(min(smallest_angle(*map(xy, p['defects'])) for p in A if len(p['defects']) == 2))), unseen_sizes=sum(size(q) in UNSEEN for p in A for q in p['defects']))
    (RES/'A500_plan_check.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); print('plan check', 'PASSED' if not bad else 'FAILED'); return not bad


if __name__ == '__main__': sys.exit(0 if main() else 1)
