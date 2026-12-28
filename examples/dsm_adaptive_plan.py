"""Plan of the plates for the adaptive AI (user, 2026-12-27): batch 1 with 300 plates, batch 2 with 200, all training; and the user's real plates (prediction only). Makes no plate.

  python -m examples.dsm_adaptive_plan          A500_plan.json, R06_plan.json, A500_positions.csv

Rules of the 1,700 plates, unchanged: 2.5 mm grid, distances to edges, PZTs and between two holes, angle rule for pairs, one fifth of the pairs close together, each hole at most linked to 3 other positions.
New positions: at least 7.07 mm from every validation and test position, more than 3 mm from the user's real holes, more than 2 mm from every training position, farthest from those first. Turned and
mirrored copies always count. Batch 1 takes the farthest ones, batch 2 only positions that batch 1 does not have. Half of the positions of a batch are used for two-hole plates as well, in groups of 4.
Every plate is turned or mirrored as a whole, all 8 ways equally often, so that the holes lie all over the plate. Checked by examples/dsm_adaptive_check.py, which shares no code with this file.
"""
import collections
import csv
import json

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_extra_plan as ep, dsm_first500 as f5, dsm_stage6 as s6

SEED = 20261227; HELD_MM = 5*2**.5; REAL_MM, TRAIN_MM = 3., 2.; BATCHES = {1: (200, 100), 2: (133, 67)}          # one-hole plates (= positions), two-hole plates
REAL = {'P02': [(205, 240, 30, 1.5)], 'P03': [(160, 180, 20, .75)], 'P03b': [(160, 180, 20, 1.5)], 'P04': [(315, 325, 40, 2.)], 'P05': [(180, 172.5, 30, 1.5), (307.5, 190, 40, 2.)], 'P06': [(200, 280, 30, 1.5), (290, 365, 30, 1.5)]}
im = lambda A: np.concatenate([[s6.g_apply(j, a) for a in A] for j in range(8)]); far = lambda A, B: np.hypot(*(A[:, None]-B[None]).transpose(2, 0, 1)).min(1)


def positions():
    """Batch 1 first: always the farthest class of distances to the training positions, and inside a class the position farthest from the ones already taken."""
    P = json.loads((dj.RES/'E1700_positions.json').read_text(encoding='utf-8'))['positions']; X = np.array([(p['x'], p['y']) for p in P]); held = np.array([p['split'] != 'train' for p in P]); W = f5.wedge(); real = np.array([q[:2] for D in REAL.values() for q in D], float)
    h, r, t = far(W, im(X[held])), far(W, im(real)), far(W, im(X[~held])); ok = (h >= HELD_MM-1e-9) & (r > REAL_MM+1e-9) & (t > TRAIN_MM+1e-9); W, h, r, t = W[ok], h[ok], r[ok], t[ok]; m = np.full(len(W), 1e9); out = []; free = np.ones(len(W), bool)
    for b, (n, _) in BATCHES.items():
        for _ in range(n):
            if not free.any(): break
            c = free & (np.round(t, 3) == np.round(t[free].max(), 3)); k = int(np.where(c, m, -1).argmax()); free[k] = False; m = np.minimum(m, far(W, im([W[k]]))); out.append(dict(batch=b, x=float(W[k][0]), y=float(W[k][1]), to_training_mm=float(t[k]), to_held_out_mm=float(h[k]), to_real_holes_mm=float(r[k])))
    return out, dict(allowed=len(W), by_distance_to_training={f'{v:g}': int(c) for v, c in sorted(collections.Counter(np.round(t, 2).tolist()).items())})


def plan():
    rng = np.random.default_rng(SEED); X, count = positions(); SIZES = dp.SIZES+dp.NEW_SIZES; assert all(dp.table_path(*s).exists() for s in SIZES) and not set(SIZES) & set(dp.RESERVED); out = []; turned = 0; close = {}; at = lambda i: (X[i]['x'], X[i]['y']); gap = lambda i, r, j: float(np.hypot(*(s6.g_apply(j, at(r))-np.array(at(i)))))
    for b, (n1, n2) in BATCHES.items():
        I = [i for i, p in enumerate(X) if p['batch'] == b]; g = ep.Least(rng); put = lambda D: (lambda j: [dict(x=float(s6.g_apply(j, q[:2])[0]), y=float(s6.g_apply(j, q[:2])[1]), diameter=q[2], depth=q[3]) for q in D])(int(g(range(8))))
        size = ep.Least(rng)
        for i in sorted(rng.permutation(I).tolist(), key=lambda i: sum(ep.fits(at(i), s[0]) for s in SIZES)): out.append(dict(batch=b, kind='one', position=i, defects=put([(*at(i), *size([s for s in SIZES if ep.fits(at(i), s[0])]))])))
        # two holes: groups of 4 positions that hold every size; a ring of 4 pairs in each, so no position is linked to more than 3 others
        big = [i for i in rng.permutation(I).tolist() if ep.fits(at(i), 40)]; k = -(-n2//4); assert len(big) >= 4*k; size = ep.Least(rng); left = n2//5; made = []

        def copies(i, r):
            nonlocal turned
            o = [j for j in range(8) if gap(i, r, j) >= 60]; v = [j for j in o if not ep.oblique(at(i), tuple(float(z) for z in s6.g_apply(j, at(r))))]; turned += len(o)-len(v); return v
        for q in range(k):
            G = big[4*q:4*q+4]
            for i, r in ((G[0], G[1]), (G[1], G[2]), (G[2], G[3]), (G[3], G[0])): o = copies(i, r); assert o, 'no allowed copy'; made.append((i, r, o))
        made = made[:n2]; near = [z for z in range(n2) if any(gap(*made[z][:2], j) <= 100 for j in made[z][2])]; near = set(rng.permutation(near)[:left].tolist())
        for z, (i, r, o) in enumerate(made): c = [j for j in o if (gap(i, r, j) <= 100) == (z in near)] or o; j = int(c[rng.integers(len(c))]); s = size(SIZES); s2 = size([v for v in SIZES if v != s]); out.append(dict(batch=b, kind='pair', position=[i, r], image=j, defects=put([(*at(i), *s), (*(float(v) for v in s6.g_apply(j, at(r))), *s2)])))
        close[b] = sum(gap(p['position'][0], p['position'][1], p['image']) <= 100 for p in out if p['batch'] == b and p['kind'] == 'pair')
    for k, p in enumerate(out): p.update(plate=f'G{k+1:04d}', split='train', group=f'adaptive_batch_{p["batch"]}'); dp.check_plate(p['defects'])
    dj.dump('A500_plan.json', dict(seed=SEED, note='plan only. New positions for the adaptive AI; never for the reconstruction AI, checking or test', rules=dict(held_out_mm=HELD_MM, real_holes_mm=REAL_MM, training_mm=TRAIN_MM), allowed_positions=count, copies_turned_down_for_the_angle_rule=turned, close_pairs=close, positions=X, plates=out))
    real = [dict(plate=n, split='real_plate_prediction', kind='real_plate', group='real', position=None, defects=[dict(zip(('x', 'y', 'diameter', 'depth'), (float(q[0]), float(q[1]), q[2], q[3]))) for q in D]) for n, D in REAL.items()]; [dp.check_plate(p['defects']) for p in real]; dj.dump('R06_plan.json', dict(note='predictions of the real plates of the user: never for training or for choosing settings', plates=real))
    with open(dj.RES/'A500_positions.csv', 'w', newline='', encoding='utf-8') as h: c = csv.DictWriter(h, ['number', *X[0]]); c.writeheader(); c.writerows(dict(number=i, **{k: round(v, 3) for k, v in p.items()}) for i, p in enumerate(X))
    print(f'{len(X)} positions, {len(out)} plates; allowed positions {count}; copies turned down for the angle rule {turned}; close pairs {close}'); print('angle rule for the real plates:', {p['plate']: 'NOT POSSIBLE' if ep.oblique(*[(q['x'], q['y']) for q in p['defects']]) else 'ok' for p in real if len(p['defects']) == 2})


if __name__ == '__main__': plan()
