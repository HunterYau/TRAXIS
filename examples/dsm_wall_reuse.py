"""G4 (docs/dsm-stage6-ray-walls-protocol.md): are stored walls reusable across diameters, and from one hole to two holes?

  python -m examples.dsm_wall_reuse build [workers]   walls of S2, S1, S3, S1<->S3 and Z, from scratch with their own order limits, and at the 40 mm limits; CPU time of each
  python -m examples.dsm_wall_reuse judge             once per committed state; limit 0.1 %, all receivers and bursts 100-300 kHz, 0-400 us
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_later_bounces as lb, dsm_ram as ram

OUT = Path('outputs/dsm/wall_reuse'); LIMIT = 1e-3; SITES = dict(S1=((100., 60.), 40, 2.), S2=((170., 300.), 20, 2.), S3=((145., 85.), 20, 2.), Z=((82.5, 182.5), 30, .75)); PAIRS = ('S2-S2', 'S1-S1', 'S3-S3', 'S1-S3', 'S3-S1', 'Z-Z')


def limits(mat, s, kind):
    D, d = SITES[s][1:]
    if kind == 'scratch': return dp.pf.mask(mat.k, D/2e3, dp.table(D, d)[1])[1]
    return dp.pf.mask(mat.k, .02, np.max([dp.table(40, x)[1] for x in (.75, 1.5, 2.)], 0))[1]


def _build(a):
    pair, kind = a; s, r = pair.split('-'); mat = dp.pf.Material(); a_ = .02 if kind == 'at40' else max(SITES[s][1], SITES[r][1])/2e3; c = time.process_time()
    W = dp.wl.build(mat, np.array(SITES[s][0])/1e3, np.array(SITES[r][0])/1e3, limits(mat, s, kind), limits(mat, r, kind), dp.NODES, dp.DROP, a_, dp.FMAX, {}); c = time.process_time()-c; p = OUT/f'{pair}_{kind}.npz'; W.save(p); return pair, kind, c, p.stat().st_size/1e6


def build(workers=4):
    for D, d in dp.SIZES: dp.table(D, d)
    ram.wait(1.55, 'wall reuse'); OUT.mkdir(parents=True, exist_ok=True); w = max(1, ram.workers(1.3, int(workers))); t = time.time(); print(w, 'workers', flush=True)
    with mp.get_context('spawn').Pool(w, maxtasksperchild=1) as P: R = []; [(R.append(r), print(*r, flush=True)) for r in P.imap_unordered(_build, [(p, k) for p in PAIRS for k in ('scratch', 'at40')], chunksize=1)]
    json.dump({f'{p}_{k}': dict(cpu_s=c, mb=m) for p, k, c, m in R}, open(OUT/'times.json', 'w'), indent=1); print(f'{time.time()-t:.0f} s')


def case_inputs(case):
    """(S, fit, volt, ids, dt, columns) of a case; S1, S2, S1S3 with the stored full-ring fits of L2, Z with the thin maps."""
    from examples import dsm_full_method as fm
    if case == 'Z':
        B = dp.Bench(); T, n = dp.table(30, .75); R = B.runs['P1']; return dict(Z=dict(pos=np.array(SITES['Z'][0])/1e3, a=.015, T=T, nT=n)), {('Z', *k): v for k, v in B.fits(SITES['Z'][0], dp.pl.Clock()).items()}, R['volt'], R['ids'], B.healthy.dt, B.CW, B.mat
    i = fm.inputs(case); z = np.load(fm.OUT/f'fits_{case}.npz'); fit = {(k.split('_')[0], k.split('_')[1], k.split('_')[2] == '1'): z[k] for k in z.files}
    return {s: dict(pos=fm.POS[s], a=fm.A[s], T=i['T'][s], nT=i['nT'][s]) for s in i['sites']}, fit, i['rh']['volt'], i['rh']['ids'], i['dt'], i['CW'], i['mat']


def judge():
    if dp.git('status', '--porcelain', '--', 'examples', 'traxis'): raise SystemExit('commit first')
    ram.wait(1.55, 'wall reuse'); L = lambda p, k: dp.wm.WallM.load(OUT/f'{p}_{k}.npz'); tm = json.load(open(OUT/'times.json')); Y = {}; J = {}; use = {}
    how = dict(scratch=lambda s, r: 'scratch', diameters=lambda s, r: 'at40')
    for c in ('S2', 'S1', 'S1S3', 'Z'):
        S, fit, volt, ids, dt, CW, mat = case_inputs(c); W = (np.arange(len(volt))+1)*dt <= dp.T_END
        for h, f in how.items(): t = time.process_time(); r = dp.pl.plate(S, fit, volt, ids, dt, lambda s, q, a, b: L(f'{s}-{q}', f(s, q)), CW, mat, cols=('P1',)); Y[c, h] = {k[1:]: v.astype(float) for k, v in r['signals'].items()}; J[f'{c} {h}'] = [r['J'], bool(r['met'])]; use[f'{c} {h}'] = time.process_time()-t
        if c == 'S1S3':                                                              # one hole -> two holes: self walls exactly as stored by the one-hole plates, cross walls built for this plate
            one = {s: dp.wl.build(mat, S[s]['pos'], S[s]['pos'], *(2*[dp.pf.mask(mat.k, S[s]['a'], S[s]['nT'])[1]]), dp.NODES, dp.DROP, S[s]['a'], dp.FMAX, {}) for s in ('S1', 'S3')}
            for s in one: one[s].save(OUT/f'{s}-{s}_onehole.npz')
            r = dp.pl.plate(S, fit, volt, ids, dt, lambda s, q, a, b: L(f'{s}-{q}', 'onehole' if s == q else 'scratch'), CW, mat, cols=('P1',)); Y[c, 'one to two'] = {k[1:]: v.astype(float) for k, v in r['signals'].items()}; J['S1S3 one to two'] = [r['J'], bool(r['met'])]
            r = dp.pl.plate(S, fit, volt, ids, dt, lambda s, q, a, b: L(f'{s}-{q}', 'at40' if s == q else 'scratch'), CW, mat, cols=('P1',)); Y[c, 'both'] = {k[1:]: v.astype(float) for k, v in r['signals'].items()}
    d = lambda h, h1='scratch': lb.diff(Y['S1S3', h], Y['S1', h1]); e = lambda a, b: {f'{k[0]}|{k[1]:g}': float(np.linalg.norm((a[k]-b[k])[W])/np.linalg.norm(b[k][W])) for k in b}
    T = {'across diameters': {'S2 (20 mm)': e(Y['S2', 'diameters'], Y['S2', 'scratch']), 'S1 (40 mm)': e(Y['S1', 'diameters'], Y['S1', 'scratch']), 'Z (30 mm)': e(Y['Z', 'diameters'], Y['Z', 'scratch']), 'S1+S3': e(Y['S1S3', 'diameters'], Y['S1S3', 'scratch']), '(d)-(b)': e(d('diameters', 'diameters'), d('scratch'))},
         'one hole to two holes': {'S1+S3': e(Y['S1S3', 'one to two'], Y['S1S3', 'scratch']), '(d)-(b)': e(d('one to two'), d('scratch'))}, 'both together': {'S1+S3': e(Y['S1S3', 'both'], Y['S1S3', 'scratch']), '(d)-(b)': e(d('both', 'diameters'), d('scratch'))}}
    out = dict(limit=LIMIT, commit=dp.git('rev-parse', 'HEAD'), worst={h: {c: max(v.values()) for c, v in x.items()} for h, x in T.items()}, passed={h: all(max(v.values()) <= LIMIT for v in x.values()) for h, x in T.items()}, bounces=J, build_cpu_s=tm, plate_cpu_s=use, rows=T)
    dj.dump('G4_wall_reuse.json', out); print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1, default=float))


if __name__ == '__main__': dict(build=build, judge=judge)[sys.argv[1]](*sys.argv[2:])
