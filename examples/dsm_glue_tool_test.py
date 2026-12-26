"""Tests of examples/dsm_glue_tool.py (docs/dsm-glue-protocol.md, step 5). Test copies only, in outputs/dsm/glue/tooltest.

  python -m examples.dsm_glue_tool_test plates    format-2 copies of two finished plates (recess Z; the two-recess plate S1S3_copy2), checked against the official plate calculation (dsm_plate_lean.plate); healthy file from R30 and R30_P2
  python -m examples.dsm_glue_tool_test tests     parts, 30 um everywhere, step 4 reproduced, one thickness per PZT, time, M1 against M2 for random glue
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_glue_apply as ga, dsm_glue_table as gt, dsm_glue_tool as t
from examples.dsm_glue_full import GLUE

DIR = gt.g.OUT/'tooltest'; SRC = Path('outputs/dsm/dataset'); NAMES = ('Z', 'S1S3_copy2'); HF = DIR/'healthy_response.npz'


def plates():
    ga.data_folder()
    from examples import dsm_causal_band5 as c5, dsm_dataset_plate as dp, dsm_plate_fast as pf, dsm_plate_lean as pl, dsm_plate_run as pr, dsm_response as rs, dsm_rw_assemble as ra, dsm_symmetry as sy, dsm_wall_matrix as wm
    DIR.mkdir(exist_ok=True); R = {n: gt.Run(m) for n, m in (('P1', 'R30'), ('P2', 'R30_P2'))}; H = dp.Healthy({n: dict(volt=r.volt, ids=list(r.ids), dt=r.dt) for n, r in R.items()}); dt, n = H.dt, len(R['P1'].volt); mat = pf.Material(); f = mat.f; period = ra.period_of(pf.GRID); tt = ga.times(n, dt)
    e = np.zeros(n); e[0] = 1.; k = c5.direct_b(e, dt); S = np.stack([rs.dft(k[x], f, dt, 0) for x in c5.BURSTS]); scale = 2*dt/period
    np.savez(HF, response=np.stack([rs.dft(H(t.ALL[c], t.ALL[r]), f, dt) for c, r in t.PAIRS]), t=tt, transmitter=np.array([t.ALL[c] for c, _ in t.PAIRS]), receiver=np.array([t.ALL[r] for _, r in t.PAIRS]), frequency_hz=f, burst_hz=np.array(c5.BURSTS), burst_filter=S, scale=scale, dt=dt)
    for name in NAMES:
        z = np.load(SRC/f'label_test/{name}.npz'); m = json.loads(str(z['meta'])); P = {}; fit = {}; keys = [(a, q) for a in t.ALL for q in (False, True)]
        for i, q in enumerate(m['defects']):
            T = t.scattering(q['diameter'], q['depth']); P[f'D{i+1}'] = dict(pos=np.array([q['x'], q['y']])/1e3, a=q['diameter']/2e3, T=T['T'], nT=T['nT']); C = np.load(SRC/f'fits/x{q["x"]:g}_y{q["y"]:g}.npy', mmap_mode='r'); fit.update({(f'D{i+1}', *k): np.array(C[l]) for l, k in enumerate(keys)})
        No = int(max(v['nT'].max() for v in P.values()))+1; fit = {k: v[:, :, :No] for k, v in fit.items()}

        def wall(s, r): j, x, y = dp.wall_class(*((P[q]['pos']*1e3).round(6) for q in (s, r))); O = wm.WallM.load(dp.wall_path(SRC/'walls40', x, y, dp.wall_limits(mat))); return sy.wall_image(O, j) if j else O
        a = t.calculate(P, fit, wall, pr.cw_table(f, 4.6118600513066685e-09), mat, m['bounces']).sum((1, 3)); F2 = rs.plate_fields(a, H, f, period, n, dt); y = rs.rebuild(F2['response'], S, f, tt, scale); s = pl.plate(P, fit, R['P1'].volt, list(R['P1'].ids), dt, lambda s, r, *q: wall(s, r), pr.cw_table(f, dt), mat, healthy=H)['signals']; ref = np.stack([[s[(c, t.ALL[r], fc)][ga.KEEP-1::ga.KEEP] for fc in c5.BURSTS] for c, r in t.PAIRS])
        er = rs.error(y, ref); print(name, f'format-2 copy against the official calculation {er:.1e}; official calculation against the plate stored on 2026-12-24/25 {rs.error(ref, z["y"].astype(float)):.1e}', flush=True)
        if er > 1e-5: raise SystemExit('copy differs')
        np.savez(DIR/f'{name}.npz', **{k: z[k] for k in z.files if k != 'y'}, y=y.astype(np.float32), **F2)


def tests():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); out = {}; before = {n: sha(DIR/f'{n}.npz') for n in NAMES}; G = t.Glue(HF); all30 = {p: 30. for p in t.ALL}; err = t.ga_error
    for n in NAMES:
        q = DIR/'parts'/f'{n}.parts.npz'; q.unlink(missing_ok=True); t0 = time.time(); _, e = t.parts(DIR/f'{n}.npz', SRC/'fits', SRC/'walls40', q.parent); a = time.time()-t0; t0 = time.time(); r = G.adjust(DIR/f'{n}.npz', q, all30); b = time.time()-t0; t0 = time.time(); G.signals(r); c = time.time()-t0
        z = np.load(DIR/f'{n}.npz'); m1 = G.adjust(DIR/f'{n}.npz', None, all30); o = out[n] = dict(parts_s=a, adjust_s=b, signals_s=c, parts_sum_error=e, parts_mb=q.stat().st_size/1e6, same_at_30um=dict(healthy=err(r['response_healthy'], G.h['response']), defect=err(r['response'], z['response']), M1_healthy=err(m1['response_healthy'], G.h['response']), M1_defect=err(m1['response'], z['response'])), saved_glue=json.loads(r['meta'])['glue_um']); print(n, o, flush=True)
    r = G.adjust(DIR/'Z.npz', DIR/'parts/Z.parts.npz', GLUE); h, d = G.signals(r); T = np.load(gt.g.OUT/'truth.npz'); W = T['t'] <= 4e-4; assert np.allclose(T['t'], G.h['t']); w = []
    from examples import dsm_causal_band5 as c5
    ix = [list(c5.BURSTS).index(b) for b in gt.BURSTS]
    for i, x in enumerate(ga.RX):
        l = t.PAIRS.index((0, t.ALL.index(x)))
        for kind, y in (('healthy', h), ('defect', d)): w += [(kind, x, fc/1e3, *v) for fc, v in zip(gt.BURSTS, gt.compare(y[l][ix], T['y'][i, int(kind == 'defect')].astype(float), T['t'], 4e-4))]
    out['step4_through_tool'] = {k: dict(worst_envelope=max(v[3] for v in w if v[0] == k), worst_timing=max(v[4] for v in w if v[0] == k)) for k in ('healthy', 'defect')}; print('step 4 through the tool', out['step4_through_tool'], flush=True)
    # M1 against M2 over the whole range: 20 random plates of thicknesses and the extremes
    rng = np.random.default_rng(1); sets = [{p: float(u) for p, u in zip(t.ALL, rng.uniform(10, 60, 8))} for _ in range(12)]+[{p: 10. for p in t.ALL}, {p: 60. for p in t.ALL}]; R = []
    for j, u in enumerate(sets):
        a, b = (G.signals(G.adjust(DIR/'Z.npz', q, u)) for q in (DIR/'parts/Z.parts.npz', None))
        for kind, x, y in zip(('healthy', 'defect'), a, b):
            for l in range(56): R += [(j, kind, l, fc/1e3, *v) for fc, v in zip(gt.BURSTS, gt.compare(y[l][ix], x[l][ix], G.h['t'], 4e-4))]
    for kind in ('healthy', 'defect'):
        for lab, f in (('12 random plates', lambda j: j < 12), ('all 10 um', lambda j: j == 12), ('all 60 um', lambda j: j == 13)):
            S = [q for q in R if q[1] == kind and f(q[0])]; m = max(S, key=lambda q: q[4]); o = out[f'M1 against M2, {kind}, {lab}'] = dict(worst_envelope=m[4], at=f'{t.ALL[t.PAIRS[m[2]][0]]}-{t.ALL[t.PAIRS[m[2]][1]]} {m[3]:g} kHz', median=float(np.median([q[4] for q in S])), worst_timing=max(q[5] for q in S), share_above_limit=float(np.mean([q[4] > .05 or q[5] > .01 for q in S]))); print(kind, lab, o, flush=True)
    out['plate_files_unchanged'] = before == {n: sha(DIR/f'{n}.npz') for n in NAMES}; print('plate files unchanged', out['plate_files_unchanged']); gt.dump('tool_tests.json', out)


if __name__ == '__main__': dict(plates=plates, tests=tests)[sys.argv[1]]()
