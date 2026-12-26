"""Plan of the 1,700 extra plates (user, 2026-12-25) and the 200 new training positions. Makes no plate. The 510-plate plan is only read.

  python -m examples.dsm_extra_plan positions      E1700_positions.json / .csv: the 260 positions of the 510 plan and 200 new ones
  python -m examples.dsm_extra_plan plan           E1700_plan.json, with the new sizes whose table is installed in the data folder

Check with the separate script examples/dsm_extra_check.py.
"""
import csv
import json
import sys

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_first500 as f5, dsm_stage6 as s6, dsm_store as st
from traxis import dsm_walls_fast as wf

SEED = 20261225; NEW = 200; KEEP_MM = 7.; WIDTHS = (20, 22.5, 25, 30, 35, 37.5, 40); SPLITS = ('train', 'validation', 'test'); IMPOSSIBLE = ('F395', 'F396'); DMAX = 2.2
NA = dict(train=400, validation=40, test=60); NC = dict(train=80, validation=8, test=12); ND1 = dict(train=64, validation=6, test=10); ND2 = dict(train=16, validation=2, test=2)


def old(): return json.loads((dj.RES/'F500_plan.json').read_text(encoding='utf-8'))['plates']


def fits(p, D):
    """A recess of width D at p keeps 40 mm to the plate edges and to the PZT edges (rule of check_plate)."""
    a = D/2; return min(p[0], p[1], dp.L_MM-p[0], dp.L_MM-p[1])-a >= dp.RIM_EDGE-1e-9 and min(np.hypot(p[0]-x, p[1]-y) for x, y in s6.PZT8.values())-a-dp.RPZT >= dp.RIM_PZT-1e-9


def old_positions():
    X, S = {}, {}
    for p in old():
        if p['kind'] in ('one', 'centre'): q = p['defects'][0]; X[p['position']] = (q['x'], q['y']); S[p['position']] = p['split']
    assert sorted(X) == list(range(260)); return np.array([X[i] for i in range(260)]), [S[i] for i in range(260)]


def new_positions():
    """Largest gaps first. All positions lie in the same eighth, so the nearest mirrored copy of a position is never nearer than the position itself; the copies are measured anyway."""
    X, S = old_positions(); W = f5.wedge(); im = lambda A: np.concatenate([[s6.g_apply(j, a) for a in A] for j in range(8)]); d = lambda A, B: np.hypot(*(A[:, None]-B[None]).transpose(2, 0, 1)).min(1)
    W = W[(d(W, im(X[[s != 'train' for s in S]])) >= KEEP_MM-1e-9) & (d(W, im(X)) > 1e-6)]; m = d(W, im(X)); out = []
    for _ in range(NEW): k = int(m.argmax()); out.append(W[k]); m = np.minimum(m, d(W, im([W[k]])))
    return np.array(out)


def positions():
    X, S = old_positions(); A = np.vstack([X, new_positions()]); S = S+['train']*NEW; L = dp.wall_limits(dp.pf.Material()); rows = []
    for i, (x, y) in enumerate(A.tolist()):
        w = dp.wall_path(dd.DATA/'walls', *dp.wall_class((x, y), (x, y))[1:], L); f = dd.DATA/f'fits/x{x:g}_y{y:g}.npy'
        rows.append(dict(number=i, x=x, y=y, split=S[i], origin='510 plan' if i < 260 else 'new', widths_mm=[D for D in WIDTHS if fits((x, y), D)], fit_stored=st.ready(f), wall_stored=st.ready(w), fit=f'fits/{f.name}', wall=f'walls/{w.name}'))
    dj.dump('E1700_positions.json', dict(note='one eighth of the plate; every position stands for its 8 mirrored and rotated copies; validation and test positions are never used for training', seed=SEED, positions=rows))
    with open(dj.RES/'E1700_positions.csv', 'w', newline='', encoding='utf-8') as h:
        c = csv.writer(h); c.writerow(['number', 'x_mm', 'y_mm', 'split', 'origin', 'widths_mm', 'fit_stored', 'wall_stored']); c.writerows([r['number'], r['x'], r['y'], r['split'], r['origin'], ' '.join(f'{v:g}' for v in r['widths_mm']), r['fit_stored'], r['wall_stored']] for r in rows)
    print(f'{len(rows)} positions, {sum(r["fit_stored"] for r in rows)} fits and {sum(r["wall_stored"] for r in rows)} own walls stored'); return rows


def oblique(a, b):
    """The rule of Straight in traxis/dsm_walls_fast.py, in both directions, by calling it."""
    for s, r in ((a, b), (b, a)):
        try: wf.Straight(np.array(s)/1e3, np.array(r)/1e3, .5, .5, DMAX)
        except ValueError: return True
    return False


def same(D):
    """One key for a plate and its 8 mirrored and rotated copies, in any order of the recesses."""
    return min(tuple(sorted((*np.round(s6.g_apply(j, (q['x'], q['y'])), 4).tolist(), float(q['diameter']), float(q['depth'])) for q in D)) for j in range(8))


class Least:
    """The least used item so far among the allowed ones, random among equals."""

    def __init__(self, rng): self.rng = rng; self.n = {}

    def __call__(self, allowed): m = min(self.n.get(s, 0) for s in allowed); c = [s for s in allowed if self.n.get(s, 0) == m]; s = c[self.rng.integers(len(c))]; self.n[s] = self.n.get(s, 0)+1; return s


def plan():
    rng = np.random.default_rng(SEED); R = json.loads((dj.RES/'E1700_positions.json').read_text(encoding='utf-8'))['positions']; X = [(r['x'], r['y']) for r in R]; S = [r['split'] for r in R]; O = old(); seen = {same(p['defects']) for p in O}; new = [s for s in dp.NEW_SIZES if dp.table_path(*s).exists()]; out = []; short = []
    q = lambda i, s, j=0: dict(x=float(s6.g_apply(j, X[i])[0]), y=float(s6.g_apply(j, X[i])[1]), diameter=s[0], depth=s[1]); can = lambda i, s: fits(X[i], s[0])

    def add(group, kind, split, position, D, **more):
        k = same(D)
        if k in seen: return False
        seen.add(k); out.append(dict(group=group, kind=kind, split=split, position=position, **more, defects=D)); return True
    home = {tuple(x): i for i, x in enumerate(X)}; at = lambda d: next(home[t] for j in range(8) if (t := tuple(np.round(s6.g_apply(j, (d['x'], d['y'])), 6).tolist())) in home); used = {}
    for p in O:
        for d in p['defects']: used.setdefault(at(d), set()).add((d['diameter'], d['depth']))
    # A: positions of the 510 plan, one recess, an old size not used there before
    for sp in SPLITS:
        I = [i for i in range(260) if S[i] == sp]; b = Least(rng); left = NA[sp]
        while left:
            o = [i for i in rng.permutation(I).tolist() if [s for s in dp.SIZES if can(i, s) and s not in used[i]]]; o.sort(key=lambda i: sum(can(i, s) and s not in used[i] for s in dp.SIZES) if left >= len(I) else 0)
            if not o: short.append(f'A {sp}: {left} plates short'); break
            for i in o[:left]: s = b([s for s in dp.SIZES if can(i, s) and s not in used[i]]); used[i].add(s); assert add('A', 'one', sp, i, [q(i, s)]); left -= 1
    # B: the new positions, one recess, old sizes; positions that hold few sizes first
    b = Least(rng)
    for i in sorted(rng.permutation(range(260, 460)).tolist(), key=lambda i: sum(can(i, s) for s in dp.SIZES)): assert add('B', 'one', 'train', i, [q(i, b([s for s in dp.SIZES if can(i, s)]))])
    # C: the pairs of the 510 plan are joined two by two to groups of 4 positions (same split); 2 new pairs inside each group, so that no position is linked to more than 3 others (user, 2026-12-25).
    # Two size sets each; one fifth close together (centres 60 to 100 mm) where the groups allow it, otherwise any mirrored copy
    turned = 0; close = {}
    for sp in SPLITS:
        Q = [p['position'] for p in O if p['kind'] == 'pair' and p['use'] == 1 and p['split'] == sp]; Q = [Q[t] for t in rng.permutation(len(Q))]; assert len({i for a in Q for i in a}) == 2*len(Q) and len(Q) % 2 == 0
        G = [(Q[t], Q[t+1]) for t in range(0, len(Q), 2)]; c = Least(rng); made = []; spare = []; left = NC[sp]//5; gap = lambda i, r, j: float(np.hypot(*(s6.g_apply(j, X[r])-X[i])))

        def copies(i, r):
            nonlocal turned
            o = [j for j in range(8) if gap(i, r, j) >= 60]; k = [j for j in o if not oblique(X[i], s6.g_apply(j, X[r]))]; turned += len(o)-len(k); return k
        for (a, b), (d, e) in G:
            ways = [[(a, d), (b, e)], [(a, e), (b, d)]]; ways = [ways[t] for t in rng.permutation(2)]; ok = [w for w in ways if all(copies(*z) for z in w)]; ok.sort(key=lambda w: -sum(any(gap(*z, j) <= 100 for j in copies(*z)) for w_ in [w] for z in w_) if left > 0 else 0); mine = ok[0] if ok else [z for w in ways for z in w if copies(*z)][:2]
            for z in mine:
                o = copies(*z); n = [j for j in o if gap(*z, j) <= 100]; f = [j for j in o if gap(*z, j) > 100]
                if n and left > 0: o = n; left -= 1
                elif f: o = f
                made.append((*z, int(o[rng.integers(len(o))])))
            spare += [(*z, int(j)) for w in ways for z in w if z not in mine for j in copies(*z)]
        while len(made) < NC[sp]: assert spare, f'{sp}: no further pair inside the groups'; made.append(spare.pop(int(rng.integers(len(spare)))))
        assert len(made) == NC[sp]; close[sp] = sum(gap(*z) <= 100 for z in made)
        for i, r, j in made:
            a = [c(dp.SIZES), c(dp.SIZES)]; e = [c([s for s in dp.SIZES if s != a[0]]), c([s for s in dp.SIZES if s != a[1]])]
            for u, v in enumerate((a, e)): assert add('C', 'pair', sp, [i, r], [q(i, v[0]), q(r, v[1], j)], image=j, use=u+1)
    # D: new sizes. One recess: least used positions first, each time the one farthest from those this size already has. Two recesses: pairs of the 510 plan, whose walls exist
    many = {}; pairs = [p for p in O if p['kind'] == 'pair' and p['use'] == 1 and p['plate'] not in IMPOSSIBLE]; pu = Least(rng); other = {sp: Least(rng) for sp in SPLITS}; P = np.array(X)
    for s in new:
        for sp in SPLITS:
            I = [i for i in range(len(X)) if S[i] == sp and can(i, s)]; mine = []
            for _ in range(ND1[sp]):
                o = [i for i in I if i not in mine]; m = min(many.get(i, 0) for i in o); o = [i for i in o if many.get(i, 0) == m]; i = o[rng.integers(len(o))] if not mine else max(o, key=lambda i: np.hypot(*(P[mine]-P[i]).T).min()); mine.append(i); many[i] = many.get(i, 0)+1; assert add('D', 'one', sp, i, [q(i, s)])
            Q = [k for k, p in enumerate(pairs) if p['split'] == sp]; mine = []
            for n in range(ND2[sp]):
                k = pu([k for k in Q if k not in mine]); mine.append(k); p = pairs[k]; z = other[sp]([t for t in (*dp.SIZES, *new) if t != s]); v = (s, z) if n % 2 == 0 else (z, s); assert add('D', 'pair', sp, p['position'], [q(p['position'][0], v[0]), q(p['position'][1], v[1], p['image'])], image=p['image'], pair_of=p['plate'])
    for k, p in enumerate(out): p['plate'] = f'E{k+1:04d}'
    for p in out: dp.check_plate(p['defects'])
    missing = [s for s in dp.NEW_SIZES if s not in new]; dj.dump('E1700_plan.json', dict(seed=SEED, note='plan only, nothing generated; the 510 plan is unchanged', new_sizes=new, left_out_sizes=missing, short=short, copies_turned_down_for_the_angle_rule=turned, close_pairs_C=close, plates=out)); print(f'{len(out)} plates; without table, left out: {missing}; short: {short}; mirrored copies turned down for the angle rule: {turned}; close new pairs: {close}'); return out


if __name__ == '__main__': dict(positions=positions, plan=plan)[sys.argv[1]]()
