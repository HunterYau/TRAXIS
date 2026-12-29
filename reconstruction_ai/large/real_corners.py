"""Do rounded corners matter for the finished AI? Simulated copies of the real plates, sharp against rounded. Only a look: nothing is trained, chosen or changed because of it.

RULE, fixed by the user on 2026-12-29 at 12:26, before any result of this test existed. Rounded corners matter for a plate if, with 35 recordings,
  a hole is found at least 5 points less often than in the sharp version, or
  there are at least 5 more false holes per 100 scans.
Normal conditions and medium differences are judged separately. Also mentioned (this decides nothing): errors of position or width that get at least 1 mm larger, of depth at least 0.1 mm.

The plan (tune_plan.py) makes 200 scans per plate. 300 more follow, with new random numbers (scans 200 to 499), if they take less than 15 minutes, judged by the time that the first 200 took. The two parts are put together exactly.

  python -B -u -m reconstruction_ai.large.real_corners          (after the plan)"""
import json
import unittest.mock

from .core import read_json, now, save_json
from .retrain import NONE
from .tune_plan import NEW, REAL_DRAWS, Tune

RULE = dict(recordings=35, fewer=5., more_false=5.); MENTION = dict(position=1., width=1., depth=.1); MORE, MINUTES = 500, 15.; E = 1e-9


def corners(sharp, rounded):
    """Tables of real_plates.tell for one AI and one condition -> {plate: verdict} at 35 recordings. Plates without a rounded copy are left out."""
    at = lambda t: {r['plate']: r for r in t if r['recordings'] == RULE['recordings'] and r['holes']}; a, b = at(sharp), at(rounded); out = {}
    for p in sorted(b):
        A, B = a[p], b[p]; H = []; same = lambda h: [h[k] for k in ('x', 'y', 'width_mm', 'depth_mm')]
        if [same(h) for h in A['holes']] != [same(h) for h in B['holes']]: raise ValueError(f'{p}: other holes in the rounded copy')
        for g, h in zip(A['holes'], B['holes']):
            larger = {k: h[f'{k}_error_mm']-g[f'{k}_error_mm'] for k in MENTION if None not in (h[f'{k}_error_mm'], g[f'{k}_error_mm'])}; H.append(dict(hole=same(g), found=[100*g['found'], 100*h['found']], less_often=100*(g['found']-h['found']), errors_larger_mm=larger, mention=[k for k, v in larger.items() if v >= MENTION[k]-E]))
        f = B['false_holes_per_100_scans']-A['false_holes_per_100_scans']; out[p] = dict(scans=[A['scans'], B['scans']], holes=H, false_per_100=[A['false_holes_per_100_scans'], B['false_holes_per_100_scans']], more_false=f, matter=bool(any(h['less_often'] >= RULE['fewer']-E for h in H) or f >= RULE['more_false']-E))
    return out


def together(a, b):
    """Two tables of the same plates from different scans -> the table of all scans."""
    out = []; B = {(r['plate'], r['recordings']): r for r in b}
    if set(B) != {(r['plate'], r['recordings']) for r in a} or len(B) != len(a): raise ValueError('other plates in the second part')
    def mean(x, y, m, n): return y if x is None or not m else x if y is None or not n else (m*x+n*y)/(m+n)
    for r in a:
        q = B[r['plate'], r['recordings']]; m, n = r['scans'], q['scans']; H = [dict(g, found=mean(g['found'], h['found'], m, n), **{k: mean(g[k], h[k], g['found']*m, h['found']*n) for k in g if k.endswith('_error_mm')}) for g, h in zip(r['holes'], q['holes'])]
        out.append(dict(r, scans=m+n, holes=H, **{k: mean(r[k], q[k], m, n) for k in ('all_holes_found', 'false_holes_per_100_scans', 'scans_with_a_false_hole', 'map_score', 'warned')}))
    return out


def more(plan, files, first, last):
    """The same test with the scans first ... last-1."""
    from . import real_plates, score
    keep_scan, keep_order, keep_seed = score.fixed_scan, score.order_of, real_plates.seed_of; plan.draws = last-first
    with unittest.mock.patch.object(score, 'fixed_scan', lambda pool, i, fx, case, r=0: keep_scan(pool, i, fx, case, r+first)), unittest.mock.patch.object(score, 'order_of', lambda p, m, h, r=0: keep_order(p, m, h, r+first)), unittest.mock.patch.object(real_plates, 'order_of', lambda p, m, h, r=0: keep_order(p, m, h, r+first)), \
            unittest.mock.patch.object(real_plates, 'seed_of', lambda name, r: keep_seed(name, r+first)): return plan.real(files)


def main(plan=None, seconds=None):
    p = plan or Tune(); one = read_json(p.R/'real_plate_copies.json'); T = one['tables']; n = one['draws']; t = seconds if seconds is not None else [r for r in map(json.loads, p.ledger.read_text().splitlines()) if r['task'] == 'varied real plate copies' and r['status'] == 'completed'][-1]['seconds']; extra = t*(MORE-n)/n/60
    print(f'{n} scans took {t/60:.1f} minutes, {MORE-n} more take about {extra:.1f}', flush=True)
    if extra < MINUTES:
        f = p.R/'real_plate_copies_more.json'
        if not f.exists(): save_json(f, dict(more(p, {k: p.finished if k != NEW else p.W/'reconstruction_tuned.pt' for k in T}, n, MORE), made=now()))
        U = read_json(f)['tables']; T = {a: {c: {k: together(T[a][c][k], U[a][c][k]) for k in T[a][c]} for c in T[a]} for a in T}; n = MORE
    out = dict(rule=RULE, mention=MENTION, scans=n, minutes_for_more=extra, tables=T, verdict={a: {c: corners(v['sharp'], v['rounded']) for c, v in q.items()} for a, q in T.items()}, made=now()); save_json(p.R/'rounded_corners.json', out); return out


if __name__ == '__main__':
    o = main(); print(f"{o['scans']} scans per plate")
    for a, q in o['verdict'].items():
        for c, v in q.items():
            for p, r in v.items(): print(f"{a} | {'normal conditions' if c == NONE else c} | {p} | "+'; '.join(f"{h['hole'][2]:g}x{h['hole'][3]:g}: {h['found'][0]:.1f}% -> {h['found'][1]:.1f}%{' LARGER ERROR: '+', '.join(h['mention']) if h['mention'] else ''}" for h in r['holes'])+f" | false {r['false_per_100'][0]:.1f} -> {r['false_per_100'][1]:.1f} | {'MATTER' if r['matter'] else 'do not matter'}")
