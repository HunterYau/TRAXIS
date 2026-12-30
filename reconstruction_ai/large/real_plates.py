"""The finished reconstruction AI on simulated copies of the user's real plates. Only a look: nothing is trained or chosen with it, and the plates get a dataset folder of their own that can never be split.

Every scan has new position errors and glue for both plates, new noise, all real-life effects at full size, and other recordings (all senders allowed). Every plate gets the same number of scans.
The healthy plate (no hole) is scanned as often, to count holes that aren't there.

Rule for P03, fixed by the user on 2026-12-27 before this test: cut the hole 0.75 mm deep if it is found in at least 80% of the scans with 70 recordings and there are at most 10 false holes per
100 scans of that plate. Otherwise cut it 1.5 mm deep."""
from pathlib import Path

import numpy as np
import torch

from .bad import Check
from .core import OPT, now, save_json, seed_of
from .examples import Effects
from .fit import load_model
from .labels import fold
from .prepare import maps_of
from .score import Judge, judge, order_of, used
from .store import Pool, Store, check, convert_plates

ONLY = 'real_plate_prediction'; COUNTS = (10, 35, 70); RULE = dict(plate='P03', recordings=70, found=.80, false_per_100=10.)


def p03(table):
    r = next(q for q in table if q['plate'] == RULE['plate'] and q['recordings'] == RULE['recordings']); found, false = r['holes'][0]['found'], r['false_holes_per_100_scans']; ok = bool(found >= RULE['found']-1e-9 and false <= RULE['false_per_100']+1e-9)
    return dict(rule=RULE, found=found, false_holes_per_100_scans=false, cut_depth_mm=.75 if ok else 1.5)


def tell(rows):
    """One row per plate and number of recordings: for each hole how often it is found, and its average errors when it is found."""
    out = []; mean = lambda v: float(np.mean(v)) if len(v) else None
    for key in dict.fromkeys((r['plate'], r['count']) for r in rows):
        R = [r for r in rows if (r['plate'], r['count']) == key]; H = []
        for k, d in enumerate(R[0]['defects']): got = [r['each'][k] for r in R if r['each'][k] is not None]; H.append(dict(zip(('x', 'y', 'width_mm', 'depth_mm'), d), found=len(got)/len(R), **{f'{n}_error_mm': mean([g[i] for g in got]) for i, n in enumerate(('position', 'width', 'depth'))}))
        out.append(dict(plate=key[0], recordings=key[1], scans=len(R), holes=H, all_holes_found=mean([all(r['found']) for r in R]) if H else None, false_holes_per_100_scans=100*mean([r['facts'][2] for r in R]), scans_with_a_false_hole=mean([r['facts'][2] > 0 for r in R]), map_score=mean([r['score'] for r in R]) if H else None, warned=mean([r['warned'] for r in R])))
    return out


def healthy(net, prep, pool, settings, draws, guard):
    fx = Effects(settings, pool.unit); bad = Check(settings['bad_readings'], pool.usual_rms); J = Judge([]); rows = []; o = torch.arange(280, device=pool.d); H = pool.H[0]
    for r in range(draws):
        gen = torch.Generator(pool.d).manual_seed(seed_of('real plates, healthy', r)); x = fx.draw(pool, 0*o[:1], gen, torch.ones(1, dtype=torch.bool, device=pool.d)); raw, base = fx.record(*pool.glue.signals(None, 0*o, 0*o, o, *x['glue'], tuple(q['position'] for q in (x['new'], x['old'])) if x['exact'] else (None, None)), o, 0*o, x, gen)
        g, ph = fx.assumed(prep, pool.group[:1], pool.phase[:1], x); w = order_of('healthy plate', 'all', H.any(1).cpu().numpy(), r); use = bad(raw, base, o) == 0; m = maps_of([net], prep, raw, base, g[0], ph[0], [w[:n] for n in COUNTS], use); rows += [dict(plate='healthy plate', count=n, defects=[], skipped=n-used(use, w[:n]), warned=prep.too_much(m['left'][h], used(use, w[:n])), **J(m, h)) for h, n in enumerate(COUNTS)]; guard.check()
    return rows


def test(dataset, plates, healthy_files, parts, model, results, guard, draws=500):
    if draws < 200: raise SystemExit('at least 200 draws')
    net, prep, z = load_model(model); s = z['settings']; folder = Path(str(dataset).rstrip('/\\')+'-real'); r = convert_plates(folder, plates, healthy_files, 'real', parts, only=ONLY); c = check(folder, s)
    if r['problems'] or c['problems']: raise SystemExit(f"problems with the real plates: {r['problems'] or c['problems']}")
    S = Store(folder); P = Pool(S, range(len(S)), len(S)); known = Store(dataset); trained = set(z['provenance']['training_groups']); at = fold([d[:2] for p in known.plates if p['id'] in trained for d in p['defects']]); torch.set_num_threads(4)
    rows = [dict(q, plate=q['plate'].split(':', 1)[1]) for q in judge([net], prep, P, s, ('real life',), COUNTS, ('all',), draws, guard)]; table = tell(rows+healthy(net, prep, P, s, draws, guard))
    if any(not np.isfinite(v).all() for q in rows for v in (q['score'], [e for e in q['each'] if e])) or any(q['scans'] != draws for q in table): raise SystemExit('INVALID NUMBERS in the test of the real plates')
    near = {i.split(':', 1)[1]: [round(float(np.linalg.norm(at-fold(d[:2]), axis=1).min()), 2) for d in D] for i, D in zip(P.ids, P.defects)}
    out = dict(what='simulated copies of the real plates; only a look, nothing was trained or chosen with it', draws=draws, case='real life', senders='all', table=table, distance_to_nearest_training_hole_mm=near, P03=p03(table) if any(q['plate'] == 'P03' for q in table) else None, model=str(model), made=now()); save_json(results/'real_plates_test.json', out)
    f = lambda v, n=1: '-' if v is None else f'{v:.{n}f}'; print(f"{'plate':15s}{'rec.':>5s}{'hole':>14s}{'found':>8s}{'place mm':>10s}{'width mm':>10s}{'depth mm':>10s}{'false per 100':>15s}")
    for q in table:
        for h in q['holes'] or [None]: print(f"{q['plate']:15s}{q['recordings']:5d}"+(f"{h['width_mm']:>9g}x{h['depth_mm']:<4g}{h['found']:8.1%}{f(h['position_error_mm']):>10s}{f(h['width_error_mm']):>10s}{f(h['depth_error_mm'], 2):>10s}" if h else f"{'none':>14s}{'':38s}")+f"{q['false_holes_per_100_scans']:15.1f}")
    print('P03:', out['P03'], flush=True); return out
