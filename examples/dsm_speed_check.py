"""Step 4: accuracy of the faster chain against the frozen L2 signals (limit 0.5 %) and against the direct runs (training grade), on S1, S2, S1 + S3,
(d) - (b), spot B from P2 (and P1 against L2 only).

  python -m examples.dsm_speed_check <nodes> <drop> <fmax or 0> <full|thin2> [dir with lean walls]
"""
import json
import sys

import numpy as np

from examples import dsm_dataset_json as dj, dsm_final_holdout as fh, dsm_full_method as fm, dsm_holdout4_cmp as hc, dsm_l2_cached as l2, dsm_later_bounces as lb, dsm_plate_lean as pl, dsm_rw_assemble as ra, dsm_wall_matrix as wm, dsm_wall_matrix_build as wb

LEAN = 'outputs/dsm/wall_lean_test'; LIMIT = 5e-3


def signals(case, wall, thin):
    i = fm.inputs(case); z = dict(np.load(fm.OUT/f'fits_{case}.npz')); fit = {}
    for k, v in z.items():
        s, m, c = k.split('_'); fit[(s, m, c == '1')] = np.load(f'outputs/dsm/thin_maps/{thin}_{"B_" if s == "B" else f"hold_{s}_"}{m}_{c}.npy', mmap_mode='r')[0].astype(complex) if thin != 'full' else v
    S = {s: dict(pos=fm.POS[s], a=fm.A[s], T=i['T'][s], nT=i['nT'][s]) for s in i['sites']}
    r = pl.plate(S, fit, i['rh']['volt'], i['rh']['ids'], i['dt'], lambda s, q, a, b: wall(i['mat'], s, q), i['CW'], i['mat'], cols=(i['tx'],)); return {k[1:]: v.astype(float) for k, v in r['signals'].items()}, r['J'], (np.arange(len(i['rh']['volt']))+1)*i['dt'] <= fm.T_END


def run(nodes, drop, fmax, thin, direct=True, save=True):
    wall = (lambda mat, s, r: wb.get(mat, s, r)) if nodes == '160' and fmax == '0' else (lambda mat, s, r: wm.WallM.load(f'{LEAN}/{s}_{r}_{nodes}_{drop}_{fmax}.npz')); Y, R, J = {}, {}, {}; out = dict(nodes=nodes, drop=drop, fmax=fmax, fits=thin, limit=LIMIT, vs_L2={}, direct={})
    for c in ('S1', 'S2', 'S1S3', 'B_P2'): Y[c], J[c], W = signals(c, wall, thin); R[c], J0 = l2.stored(c); out['vs_L2'][c] = [f(list(l2.rel(Y[c], R[c], W).values())) for f in (max, np.median)]+[J[c], J0]
    d = lambda X: lb.diff(X['S1S3'], X['S1']); Y['d-b'], R['d-b'] = d(Y), d(R); W = (np.arange(len(next(iter(Y['S1'].values()))))+1)*fm.inputs('S1')['dt'] <= fm.T_END
    out['vs_L2']['d-b'] = [f(list(l2.rel(Y['d-b'], R['d-b'], W).values())) for f in (max, np.median)]; w = max(v[0] for v in out['vs_L2'].values()); out['worst'] = w; out['within_limit'] = bool(w <= LIMIT)
    if direct:
        D = {}
        for c in ('S1', 'S2', 'S1S3'): D[c], dt = hc.direct(c)
        D['d-b'] = lb.diff(D['S1S3'], D['S1']); Dp, dp = ra.direct('P2', [m for m in fm.pr.ALL if m != 'P2'])
        for c in ('S1', 'S2', 'S1S3', 'd-b'): out['direct'][c] = fh.judge(Y[c], D[c], dt, c)['verdicts']
        out['direct']['B_P2'] = fh.judge(Y['B_P2'], Dp, dp, 'B_P2', tx='P2')['verdicts']; out['all_training_grade'] = all(v['training_grade'] for v in out['direct'].values())
    print(json.dumps({k: v for k, v in out.items() if k != 'direct'}, default=float), flush=True)
    if save: dj.dump(f'S4_check_{nodes}_{drop}_{fmax}_{thin}.json', out)
    return out


if __name__ == '__main__': run(*sys.argv[1:5], direct='nodirect' not in sys.argv, save='nodirect' not in sys.argv)
