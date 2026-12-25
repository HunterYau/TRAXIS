"""Plan of the first 500 plates (user, 2026-12-24): 250 one-recess positions spread over one eighth of the plate, 50 repeats with another size, 100 pairs from these positions used twice.
Added 2026-12-25: 10 one-recess plates within 25 mm of the plate centre, training only (F501-F510).

  python -m examples.dsm_first500 plan               writes the plan and its checks. Generates NO plate.
  python -m examples.dsm_first500 sample [workers]   28 plates of the plan for time, memory and refusals; own folder, not dataset plates
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_stage6 as s6

SEED = 20261224; N1, NREP, NPAIR = 250, 50, 100; SPLIT = dict(train=(200, 40, 80), validation=(20, 4, 8), test=(30, 6, 12))          # positions, repeats, pairs


def ok(p, D):
    try: dp.check_plate([dict(x=float(p[0]), y=float(p[1]), diameter=D, depth=2.)]); return True
    except dp.BadPlate: return False


def wedge():
    """Grid positions of one eighth (between P1, P2 and the plate centre) that hold a 20 mm recess, without the symmetry lines (there some of the 8 copies coincide)."""
    g = np.arange(50., 250., 2.5); return np.array([(x, y) for x in g for y in g if y < x and ok((x, y), 20)])


def spread(P, n, rng):
    """Indices of n points of P, evenly spread: each new point is the one farthest from all chosen so far; then every point moves to where its smallest distance to the others is largest."""
    D = np.sqrt(((P[:, None]-P[None])**2).sum(-1)); u = [int(rng.integers(len(P)))]; d = D[u[0]].copy()
    while len(u) < n: k = int(d.argmax()); u.append(k); d = np.minimum(d, D[k])
    for _ in range(20):
        moved = False
        for i in range(n):
            o = [v for l, v in enumerate(u) if l != i]; m = D[:, o].min(1); k = int(m.argmax())
            if m[k] > m[u[i]]+1e-9: u[i] = k; moved = True
        if not moved: break
    return np.array(u)


class Balance:
    """Next size: the least used one so far that is allowed, random among equals; diameters and depths follow because every size has one of each."""

    def __init__(self, rng): self.rng = rng; self.n = {s: 0 for s in dp.SIZES}

    def __call__(self, allowed):
        m = min(self.n[s] for s in allowed); c = [s for s in allowed if self.n[s] == m]; s = c[self.rng.integers(len(c))]; self.n[s] += 1; return s


def plan():
    rng = np.random.default_rng(SEED); W = wedge(); X = W[spread(W, N1, rng)]; hold = spread(X, SPLIT['validation'][0]+SPLIT['test'][0], rng); hold = hold[rng.permutation(len(hold))]; nv = SPLIT['validation'][0]
    where = {**{int(i): 'validation' for i in hold[:nv]}, **{int(i): 'test' for i in hold[nv:]}}; fit = lambda i: [s for s in dp.SIZES if ok(X[i], s[0])]; q = lambda i, s, j=0: dict(zip(('x', 'y'), (float(v) for v in s6.g_apply(j, X[i]))), diameter=s[0], depth=s[1]); out = []
    for sp, (n, nr, npair) in SPLIT.items():
        I = [i for i in range(N1) if where.get(i, 'train') == sp]; assert len(I) == n; b = Balance(rng); first = {}
        for i in sorted(rng.permutation(I).tolist(), key=lambda i: len(fit(i))): first[i] = b(fit(i)); out.append(dict(kind='one', split=sp, position=i, defects=[q(i, first[i])]))
        full = [i for i in I if len(fit(i)) == 9]
        for i in rng.choice(full, nr, replace=False).tolist(): out.append(dict(kind='repeat', split=sp, position=i, defects=[q(i, b([s for s in fit(i) if s != first[i]]))]))
        c = Balance(rng); free = rng.permutation(full).tolist(); near = 0
        for k in range(npair):                                                                    # second recess at a random one of the 8 images of its position
            i = free.pop(); want = k < npair//5                                                    # one fifth close together: centres 60 to 100 mm apart
            cand = [(r, j) for r in free for j in range(8) if (d := np.hypot(*(s6.g_apply(j, X[r])-X[i]))) >= 60 and (d <= 100) == want]
            if not cand: cand = [(r, j) for r in free for j in range(8) if np.hypot(*(s6.g_apply(j, X[r])-X[i])) >= 60]
            r, j = cand[rng.integers(len(cand))]; free.remove(r); a = [c(dp.SIZES), c(dp.SIZES)]; e = [c([s for s in dp.SIZES if s != a[0]]), c([s for s in dp.SIZES if s != a[1]])]
            for u, v in enumerate((a, e)): out.append(dict(kind='pair', split=sp, position=[i, r], image=int(j), use=u+1, defects=[q(i, v[0]), q(r, v[1], j)]))
    for k, p in enumerate(out): p['plate'] = f'F{k+1:03d}'
    return X, out


def centre(X, P, n=10, radius=25., keep=7.):
    """n more training positions within `radius` mm of the plate centre: as far as possible from all positions of the plan and from each other, at least `keep` mm from every validation and test position.
    Every size once, then the size used least so far. The first 500 plates do not change."""
    rng = np.random.default_rng(SEED+1); W = wedge(); W = W[np.hypot(*(W-250.).T) <= radius]; held = np.array([X[p['position']] for p in P if p['kind'] == 'one' and p['split'] != 'train']); d = lambda A, B: np.hypot(*(A[:, None]-B[None]).transpose(2, 0, 1)).min(1)
    W = W[(d(W, held) >= keep) & (d(W, X) > 0)]; A = X
    for _ in range(n): A = np.vstack([A, W[int(d(W, A).argmax())]])
    used = {s: sum((q['diameter'], q['depth']) == s for p in P for q in p['defects']) for s in dp.SIZES}; S = [dp.SIZES[i] for i in rng.permutation(9)]+sorted(dp.SIZES, key=used.get)[:n-9]
    return A, P+[dict(kind='centre', split='train', position=N1+i, defects=[dict(x=float(A[N1+i, 0]), y=float(A[N1+i, 1]), diameter=s[0], depth=s[1])], plate=f'F{len(P)+i+1:03d}') for i, s in enumerate(S)]


def check(X, P):
    for p in P: dp.check_plate(p['defects'])
    home = lambda q: min(tuple(np.round(s6.g_apply(j, (q['x'], q['y'])), 6).tolist()) for j in range(8)); seen = {}
    for p in P:
        for q in p['defects']: seen.setdefault(home(q), set()).add(p['split'])
    sp = {s: np.array([X[p['position']] for p in P if p['kind'] in ('one', 'centre') and p['split'] == s]) for s in SPLIT}; dist = lambda A, B: np.sqrt(((A[:, None]-B[None])**2).sum(-1)); D = dist(X, X); np.fill_diagonal(D, 1e9)
    n = lambda kinds, s=None: {f'{a}x{b:g}': sum(q['diameter'] == a and q['depth'] == b for p in P if p['kind'] in kinds and s in (None, p['split']) for q in p['defects']) for a, b in dp.SIZES}
    gap = [float(np.hypot(p['defects'][0]['x']-p['defects'][1]['x'], p['defects'][0]['y']-p['defects'][1]['y'])) for p in P if p['kind'] == 'pair']; key = {json.dumps(p['defects']) for p in P}
    W = {((a['x'], a['y']), (b['x'], b['y'])) for p in P for a in p['defects'] for b in p['defects']}; home_self = {home(p) for x in P for p in x['defects']}
    return dict(plates=len(P), different_plates=len(key), one=sum(p['kind'] == 'one' for p in P), centre=sum(p['kind'] == 'centre' for p in P), plates_by_split={s: sum(p['split'] == s for p in P) for s in SPLIT}, repeat=sum(p['kind'] == 'repeat' for p in P), pair=sum(p['kind'] == 'pair' for p in P), positions=len(X), positions_in_two_splits=sum(len(v) > 1 for v in seen.values()),
                nearest_neighbour_mm=dict(min=float(D.min()), median=float(np.median(D.min(1))), max=float(D.min(1).max())), test_to_nearest_train_mm=dict(min=float(dist(sp['test'], sp['train']).min()), median=float(np.median(dist(sp['test'], sp['train']).min(1)))),
                sizes_one_recess=n(('one', 'repeat', 'centre')), sizes_pairs=n(('pair',)), sizes_by_split={s: n(('one', 'repeat', 'pair', 'centre'), s) for s in SPLIT}, positions_for_small_sizes_only=sum(not ok(x, 40) for x in X), pair_distance_mm=dict(min=min(gap), median=float(np.median(gap)), max=max(gap), under_100=sum(g <= 100 for g in gap)//2),
                walls=dict(stored=len({dp.wall_class(*w)[1:] for w in W}), own=len({dp.wall_class(*w)[1:] for w in W if w[0] == w[1]}), fits=len({p for w in W for p in w})))


def write():
    X, P = centre(*plan()); c = check(X, P); dj.dump('F500_plan.json', dict(seed=SEED, note='plan only, nothing generated', checks=c, plates=P)); print(json.dumps(c, indent=1))


BIG = Path('E:/TRAXIS Project Outputs/dataset-scattering-tables/first500')


def sample(workers=8):
    from examples import dsm_dataset_run as dr
    P = json.loads((dj.RES/'F500_plan.json').read_text())['plates']; one = [p for p in P if p['kind'] == 'one']; one.sort(key=lambda p: np.hypot(p['defects'][0]['x']-40, p['defects'][0]['y']-40)-p['defects'][0]['diameter']/2); g = np.random.default_rng(7)
    near = one[:10]; rest = [one[10+int(i)] for i in g.choice(len(one)-10, 12, replace=False)]; pairs = [p for p in P if p['kind'] == 'pair' and p['use'] == 1]; k = [pairs[int(i)]['plate'] for i in g.choice(len(pairs), 3, replace=False)]; i = {p['plate']: n for n, p in enumerate(P)}
    A = [('near', p) for p in near]+[('random', p) for p in rest]+[('pair', P[i[n]+u]) for n in k for u in (0, 1)]; out, T = dr.run({p['plate']: p['defects'] for _, p in A}, BIG/'sample', BIG/'walls', BIG/'fits', workers=(int(workers), 3, 4))
    R = {p['plate']: dict(group=a, defects=p['defects'], error=out[p['plate']].get('error'), cpu_s=out[p['plate']].get('cpu_s'), peak_gb=out[p['plate']].get('peak_gb'), **{x: (out[p['plate']].get('result') or {}).get(x) for x in ('accepted', 'problems', 'checks', 'bounces', 'walls')}) for a, p in A}
    dj.dump('F500_sample.json', dict(timing=T, plates=R)); print(json.dumps(T, indent=1, default=float)); [print(n, x['group'], x['accepted'], x['error'] or x['problems'], round((x['checks'] or {}).get('pre_arrival_worst', 0)*100, 3), '%', flush=True) for n, x in R.items()]; print('sample done')


if __name__ == '__main__': dict(plan=write, sample=sample)[sys.argv[1]]()
