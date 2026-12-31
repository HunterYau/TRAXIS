"""Tables and the verdict, only from saved scans. Rule: PLAN.md.  Processor only."""
from . import safe
import json
from pathlib import Path

import numpy as np

from reconstruction_ai.large import safeguard as G
from reconstruction_ai.large.extra import mean_errors

NONE, SMALL, MEDIUM = 'no extra difference', 'all small', 'all medium'; CONDITIONS = (NONE, SMALL, MEDIUM); COUNTS = (10, 35, 70); MODELS = dict(A=('A0', 'A1'), B=('B0', 'B1')); MAIN_AI = 'main AI'
read = lambda f: json.loads(Path(f).read_text())
def rows_of(folder, k): return [r for f in sorted(Path(folder).glob(f"{k.replace(' ', '_')}_*.json")) for r in read(f)]


def facts(R):
    e = [x for r in R for x in r['each']]; got = any(x is not None for x in e); m = mean_errors([dict(each=r['each'], false=r['facts'][2]) for r in R]) if got else dict(scans=len(R), holes=len(e), found=0., false_per_100=100*float(np.mean([r['facts'][2] for r in R])), position=None, width=None, depth=None); T = G.groups(R); two = T.get('two-hole plates'); one = T.get('one-hole plates'); small = [f for r in R for f, d in zip(r['found'], r['defects']) if abs(d[2]-20) < .6 and abs(d[3]-.75) < .06]
    F = lambda n: [f for r in R if len(r['defects']) == n for f in r['found']]; return dict(m, map_score=float(np.mean([r['score'] for r in R])), strict=T['all plates'][G.ALL], strict_one_hole=one and one[G.ALL], strict_two_holes=two and two[G.ALL], found_one_hole=100*float(np.mean(F(1))) if F(1) else None, found_two_holes=100*float(np.mean(F(2))) if F(2) else None, both_found=two and two['both found'], small_holes=len(small), found_20x075=100*float(np.mean(small)) if small else None)


def per_plate(R, condition=SMALL):
    """Average map score of every plate over 10, 35 and 70 recordings and all draws."""
    v = {}; [v.setdefault(r['plate'], []).append(r['score']) for r in R if r['condition'] == condition]; assert len({len(x) for x in v.values()}) == 1; return {p: float(np.mean(x)) for p, x in v.items()}


def compare(rows, condition=SMALL, times=10000, seed=1):
    """B minus A plate by plate -> mean, 95% range, both seeds, verdict"""
    S = {k: per_plate(R, condition) for k, R in rows.items() if k != MAIN_AI}; ids = sorted(S['A0']); assert all(sorted(v) == ids for v in S.values()); x = {k: np.array([v[p] for p in ids]) for k, v in S.items()}; by = [float((x[f'B{s}']-x[f'A{s}']).mean()) for s in (0, 1)]; d = (x['B0']+x['B1']-x['A0']-x['A1'])/2; k = np.random.default_rng(seed).integers(len(d), size=(times, len(d))); lo, hi = np.percentile(d[k].mean(1), (2.5, 97.5)); agree = by[0]*by[1] > 0; proven = bool((lo > 0 or hi < 0) and agree)
    return dict(condition=condition, plates=len(ids), A=float((x['A0'].mean()+x['A1'].mean())/2), B=float((x['B0'].mean()+x['B1'].mean())/2), B_minus_A=float(d.mean()), low=float(lo), high=float(hi), by_seed=by, seeds_agree=bool(agree), scores={q: float(v.mean()) for q, v in x.items()}, better=('B' if d.mean() > 0 else 'A') if proven else None, verdict=f"{'B' if d.mean() > 0 else 'A'} is better" if proven else 'no proven difference')


def results(folder, names, main=None):
    rows = {k: rows_of(folder, k) for k in names}; rows.update({MAIN_AI: main} if main else {}); T = {}
    for k, R in rows.items():
        T[k] = {f'{c}, {n}': facts([r for r in R if (r['condition'], r['count']) == (c, n)]) for c in CONDITIONS for n in COUNTS}
    for m, s in MODELS.items(): T[m] = {q: {w: (float(np.mean([T[k][q][w] for k in s])) if all(T[k][q][w] is not None for k in s) else None) for w in T[s[0]][q]} for q in T[s[0]]}          # mean of the two seeds
    return dict(tables=T, main_number=compare(rows), other_conditions={c: compare(rows, c) for c in (NONE, MEDIUM)})


def healthy(folder, names):
    out = {}
    for k in names:
        for c in CONDITIONS:
            R = read(Path(folder)/f'{k}_{c}.json'.replace(' ', '_'))
            for n in COUNTS: q = [r for r in R if r['count'] == n]; out.setdefault(k, {})[f'{c}, {n}'] = 100*sum(r['false_defects'] for r in q)/len(q)
    for m, s in MODELS.items(): out[m] = {q: float(np.mean([out[k][q] for k in s])) for q in out[s[0]]}
    return dict(false_per_100=out, scans=len(R)//len(COUNTS))


def saved_final():
    """The saved final test of the main AI, same plates, draws and recordings. It is not run again."""
    out = []
    for c in CONDITIONS: out += [dict(r, condition=c) for f in sorted((safe.HOME/'TRAXIS-ai/varied_8/final_test/final_test/plates'/c.replace(' ', '_')).glob('*.json')) for r in read(f) if r['senders'] == 'all' and r['case'] == 'real life' and r['count'] in COUNTS]
    return out
