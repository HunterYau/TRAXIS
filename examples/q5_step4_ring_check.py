"""Step 4, required check of the adaptive outer-ring rule (Step 3).

Worst extreme: actuator R = 3.85 mm (+10 %), offset (+0.5, +0.5) mm (diagonal: lowest scaled Jacobian 0.522),
patch P = 5 mm. 'adaptive' = rule output (n_in 2, n_out 1); 'refined' = more rings (n_in 3, n_out 3, grade 1).
Offsets break the quarter symmetry, so this is a full model: 160 x 160 mm x 3.175 mm, 2.5 mm Q5 grid, actuator
patch at the centre, nominal C2 receiver patch (R 3.5 mm, n_in 1, n_out 2) at +20 mm in x, absorbing frame
starting 40 mm from the centre (40 mm wide, eta_max s^3). Full Q5 x Q3 sparse bodies, perfect bond, NCE51,
1 V impulse, common dt = 0.95 x the smaller stable step, 60 us.
Metrics: the C2-qualification ones (Phase 2 envelope/phase, pointwise and peak-relative, judged = worst over
100-300 kHz outside the 270-285 kHz dip, before the first frame reflection), on launched S0/A0 at 15 and 25 mm
(+y, -y and -x directions, top/bottom averaged) and the receiver voltage. Pass: judged envelope < 1 %.
python -m examples.q5_step4_ring_check <run|analyze>
"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
OUT = Path('outputs/q5-step4'); DOCS = Path('docs/research-results/q5-step4')
L, H, TH, INT, W = .16, .0025, .003175, .04, .04; C = (.08, .08); RX = (.10, .08); T_REC = 60e-6
OFF, R_ACT = (.0005, .0005), .00385; RADII = (.015, .025); DIRS = {'+y': (0, 1), '-y': (0, -1), '-x': (-1, 0)}
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3); DIP = (270e3, 285e3)
VARIANTS = {'adaptive': dict(n_in=2, n_out=None, grade=1.5), 'refined': dict(n_in=3, n_out=3, grade=1.)}


def build(variant):
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.randomizer import adaptive_n_out
    from traxis.rim_patch import build_mesh, host_system
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    v = VARIANTS[variant]; act = dict(c=C, R=R_ACT, P=.005, n_in=v['n_in'], n_out=2, grade=v['grade'], disk_offset=OFF)
    act['n_out'] = adaptive_n_out(act) if v['n_out'] is None else v['n_out']
    rec = dict(c=RX, R=.0035, P=.005, n_in=1, n_out=2, grade=1.5)
    mesh = build_mesh(L, H, TH, [act, rec]); hm, _ = plate_material(); pm, _ = pzt_material()
    base, _, info = host_system(mesh, hm); n = 3*len(mesh.points); fixed = np.zeros(n, bool); first = n; bodies = []
    for patch, g, e in ((act, DiskGeometry((C[0]+OFF[0], C[1]+OFF[1]), R_ACT, .0002, 'top', 1), 'voltage'),
                        (rec, DiskGeometry(RX, .0035, .0002, 'top', 1), 'open')):
        b = build_body(mesh, patch, g, 'full', pm, z_order=3, electrical=e, fixed=fixed, first_dof=first); bodies.append(b); first = b.next_dof
    p = mesh.points; s = np.clip((np.maximum(abs(p[:, 0]-C[0]), abs(p[:, 1]-C[1]))-INT)/W, 0, 1)
    eta = np.tile(9*5400*4/W*s**3, 3); probes = []
    for z in (TH, 0.):
        for d in DIRS.values():
            for r in RADII:
                q = np.array([C[0]+d[0]*r, C[1]+d[1]*r, z]); k = int(np.argmin(np.linalg.norm(p-q, axis=1)))
                if np.linalg.norm(p[k]-q) > 1e-9: raise ValueError('probe is not a node')
                probes.append(k)
    slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    return slab, np.array(probes), dict(info, patch=act, bodies=[b.report for b in bodies])


def stage_run():
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    dts = {}
    for v in VARIANTS:
        slab, _, info = build(v); dts[v] = slab.stable_dt(200)
        print(v, 'n_out', info['patch']['n_out'], 'DOFs', info['vector_dofs'], 'stable dt', dts[v], flush=True)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    dt = .95*min(dts.values()); steps = int(round(T_REC/dt))
    for v in VARIANTS:
        path = OUT/f'ring-{v}.npz'
        if path.exists(): print('SKIP', v); continue
        with PeakMonitor() as mon:
            slab, probes, info = build(v); est = steps*info['vector_dofs']*4.8e-9
            print(f"ESTIMATE ring-{v}: {info['vector_dofs']:,} DOFs, {steps} steps at {dt*1e9:.4f} ns, ~{est:.0f} s, "
                  f"free RAM {psutil.virtual_memory().available/1e9:.1f} GB", flush=True)
            if est > 600: raise RuntimeError('over the time limit')
            imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()
            r = slab.run(dt, imp, steps, probes=probes, receivers=(1,), residual_check_every=1000, log=lambda s: None); wall = time.perf_counter()-t0
            resid = max(max(x['potential'], x['mass']) for x in slab.residual_log)
            del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        meta = dict(variant=v, dt_s=dt, steps=steps, stable_dt_s=dts, wall_s=wall, max_cg_residual=resid, dofs=info['vector_dofs'],
                    patch=info['patch'], body_dofs=[b['mech_dofs'] for b in info['bodies']], **mon.peaks())
        np.savez(path, disp=r.disp, volt=r.volt, dt=dt, meta=json.dumps(meta, default=str)); print('DONE', v, meta, flush=True)


def channels(rec):
    d = rec['disp']; nd = len(DIRS)*len(RADII); out = {}; i = 0
    for name, (dx, dy) in DIRS.items():
        for r in RADII:
            radial = dx*d[:, 0, i]+dy*d[:, 1, i]; radial_b = dx*d[:, 0, nd+i]+dy*d[:, 1, nd+i]
            out[f'S0 launched {name} r={r*1e3:.0f}mm'] = (radial+radial_b)/2
            out[f'A0 launched {name} r={r*1e3:.0f}mm'] = (d[:, 2, i]+d[:, 2, nd+i])/2; i += 1
    out['receiver voltage'] = rec['volt'][:, 0]; return out


def window_end(q, fc):
    from traxis.mesh_pass_metrics import analytical_group_velocity as cg
    mode = 'A0' if q.startswith('A0') else 'S0'; grid = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3)
    lo, hi = max(f for f in grid if f <= fc), min(f for f in grid if f >= fc)
    v = cg(lo, mode) if lo == hi else cg(lo, mode)+(cg(hi, mode)-cg(lo, mode))*(fc-lo)/(hi-lo)
    r = .02 if q.startswith('receiver') else float(q.split('r=')[1][:-2])/1e3
    return (2*INT-r)/v


def compare(test, ref):
    from scipy.signal import fftconvolve
    from examples.q5_phase3_strip import burst
    from traxis.mesh_pass_metrics import band_limit, padded_analytic, windowed_errors
    dt = float(ref['dt']); ct, cr = channels(test), channels(ref); n = len(ref['volt'])
    m = int(round(5e-6/dt)); taper = np.ones(n); taper[-m:] = .5*(1+np.cos(np.pi*np.arange(1, m+1)/m)); rows = []
    for q in cr:
        yb = {}
        for fc in FREQS:
            N = n+int(np.ceil(5/fc/dt)); t = np.arange(N)*dt; b = burst(t, fc)
            yb[fc] = (t, fftconvolve(ct[q]*taper, b)[:N], fftconvolve(cr[q]*taper, b)[:N])
        peak = max(abs(padded_analytic(band_limit(t, yr, fc))).max() for fc, (t, _, yr) in yb.items())
        for fc, (t, yt, yr) in yb.items():
            end = window_end(q, fc); full = windowed_errors(t, yt, yr, t[-1], fc); pre = windowed_errors(t, yt, yr, end, fc)
            ad = padded_analytic(band_limit(t, yt-yr, fc)); keep = t < end
            rows.append(dict(quantity=q, frequency_hz=fc, in_dip=fc in DIP, env_pre=pre['envelope_relative'], phase_pre=pre['phase_periods'],
                             env_full=full['envelope_relative'], peakrel_pre=float(abs(ad[keep]).max()/peak), peakrel_full=float(abs(ad).max()/peak)))
    return rows


def stage_analyze():
    a, b = (dict(np.load(OUT/f'ring-{v}.npz')) for v in ('adaptive', 'refined'))
    rows = compare(a, b); judged = [r for r in rows if r['frequency_hz'] >= 100e3 and not r['in_dip']]
    worst = {k: max(r[k] for r in judged) for k in ('env_pre', 'phase_pre', 'peakrel_pre', 'env_full', 'peakrel_full')}
    by = {}
    for g in ('S0', 'A0', 'receiver'):
        by[g] = {k: max(r[k] for r in judged if r['quantity'].startswith(g)) for k in ('env_pre', 'peakrel_pre', 'env_full')}
    res = dict(runs={v: json.loads(str(x['meta'])) for v, x in (('adaptive', a), ('refined', b))}, judged=worst, by_quantity=by,
               dip_env_pre=max(r['env_pre'] for r in rows if r['in_dip']), f50_env_full=max(r['env_full'] for r in rows if r['frequency_hz'] == 50e3),
               pass_=bool(worst['env_pre'] < .01), rows=rows)
    print(json.dumps({k: v for k, v in res.items() if k not in ('rows', 'runs')}, indent=1))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'ring_check.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    stage_run() if sys.argv[1] == 'run' else stage_analyze()
