"""Plate-grid refinement under the PZT (before Step 2), quarter symmetry.

Quarter slab [0, L]^2 x 3.175 mm: symmetry planes x = 0 and y = 0; actuator = quarter Q5 PZT at
the origin (1 V impulse), receiver = half Q5 PZT at (20 mm, 0) (open circuit; physically a mirror
pair at +-20 mm). Same Q5 side-2 PZT body and interpolation tie in every configuration; only the
plate mesh changes:
  (a) uniform grid h = 2.5 / 1.667 / 1.25 mm;
  (b) 2.5 mm grid + rim-aligned O-grid patches around both PZTs at three refinement levels.
Absorbing frame: interior 50 mm, frame 50 mm (eta_max s^3 as before). Probes on the y axis
(r = 15 and 25 mm, top and bottom). python -m examples.q5_rim_refinement <setup|run|analyze> <out>
"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs/research-results/q5-rim-refinement'
L, INT, W, TH = .1, .05, .05, .003175
RX = .02; PROBE_R = (.015, .025); T_REC = 90e-6
LIMIT_S, LIMIT_B = 600., 6e9
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3); DIP = (270e3, 285e3)


def patches(P, n_in, n_out, grade=1.3):
    return [dict(c=(0., 0.), R=.0035, P=P, n_in=n_in, n_out=n_out, grade=grade),
            dict(c=(RX, 0.), R=.0035, P=P, n_in=n_in, n_out=n_out, grade=grade)]


CONFIGS = {
    'U2.5': dict(h=.0025), 'U1.667': dict(h=L/60), 'U1.25': dict(h=.00125),
    'R1': dict(h=.0025, patches=patches(.005, 1, 1)),
    'R2': dict(h=.0025, patches=patches(.0075, 2, 2)),
    'R3': dict(h=.0025, patches=patches(.01, 3, 3)),
    # Conforming PZT bodies built on the patch's in-rim nodes (P = 5 mm). The half receiver keeps one
    # in-rim ring at every level (memory); the quarter actuator refines inside and outside the rim.
    'C1': dict(h=.0025, conforming=True, patches=[dict(c=(0., 0.), R=.0035, P=.005, n_in=1, n_out=1),
                                                 dict(c=(RX, 0.), R=.0035, P=.005, n_in=1, n_out=1)]),
    'C2': dict(h=.0025, conforming=True, patches=[dict(c=(0., 0.), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5),
                                                 dict(c=(RX, 0.), R=.0035, P=.005, n_in=1, n_out=2, grade=1.5)]),
    'C3': dict(h=.0025, conforming=True, patches=[dict(c=(0., 0.), R=.0035, P=.005, n_in=3, n_out=3, grade=1.5),
                                                 dict(c=(RX, 0.), R=.0035, P=.005, n_in=1, n_out=3, grade=1.5)]),
}


def build(name, pm, z_order=None):
    from traxis.config import Material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import CoupledSlab, body_blocks, build_mesh, host_system, top_face_locator
    cfg = CONFIGS[name]; mesh = build_mesh(L, cfg['h'], TH, cfg.get('patches', ()))
    base, fixed, info = host_system(mesh, Material()); loc = top_face_locator(mesh)
    pa, pr = (cfg['patches'] if cfg.get('conforming') else (None, None))
    bodies = [body_blocks(mesh, loc, fixed, pm, DiskGeometry((0., 0.), .0035, .0002, 'top', 1), 'quarter', electrical='voltage', patch=pa, z_order=z_order),
              body_blocks(mesh, loc, fixed, pm, DiskGeometry((RX, 0.), .0035, .0002, 'top', 1), 'half', electrical='open', patch=pr, z_order=z_order)]
    p = mesh.points; eta = 9*5400*4/W*np.clip((np.maximum(p[:, 0], p[:, 1])-INT)/W, 0, 1)**3
    slab = CoupledSlab(base, fixed, bodies, np.tile(eta, 3))
    probe = []
    for z in (TH, 0.):
        for rr in PROBE_R:
            d = np.linalg.norm(p-[0., rr, z], axis=1); k = int(np.argmin(d))
            if d[k] > 1e-9: raise ValueError('probe is not a mesh node')
            probe.append(k)
    info.update(coupled_dt_s=slab.stable_dt(), bodies=[b.report for b in bodies])
    return slab, np.array(probe), info


def step_time(slab, probes, dt, steps=300):
    import cupy as cp
    imp = np.zeros(steps); imp[0] = 1.; slab.run(dt, imp, 20, probes=probes)
    t0 = time.perf_counter(); slab.run(dt, imp, steps, probes=probes); return (time.perf_counter()-t0)/steps


def stage_setup(out, names=None):
    import cupy as cp
    import psutil
    from examples.q5_pzt_refinement import material
    pm = material(); old = json.loads((out/'setup.json').read_text()) if (out/'setup.json').exists() else None
    meta = dict(old['configs']) if old else {}
    for name in (names or CONFIGS):
        print(f'SETUP {name}: free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)
        slab, probes, info = build(name, pm)
        info['step_s'] = step_time(slab, probes, .9*info['coupled_dt_s'])
        info['device_bytes'] = int(cp.get_default_memory_pool().total_bytes()); info['rss_bytes'] = psutil.Process().memory_info().rss
        meta[name] = info; print(name, json.dumps({k: v for k, v in info.items() if k != 'bodies'}), flush=True)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    dt = .95*min(m['coupled_dt_s'] for m in meta.values()); steps = int(round(T_REC/dt))
    if old and dt < old['dt_s']: print('NOTE: common dt decreased; earlier runs must be repeated', old['dt_s'], dt, flush=True)
    if old and dt >= old['dt_s']: dt, steps = old['dt_s'], old['steps']
    for name, m in meta.items():
        m['estimate_s'] = steps*m['step_s']
        print(f"ESTIMATE {name}: DOFs {m['vector_dofs']:,}, steps {steps}, ~{m['estimate_s']:.0f} s, "
              f"device {m['device_bytes']/1e9:.2f} GB, RSS {m['rss_bytes']/1e9:.2f} GB", flush=True)
    (out/'setup.json').write_text(json.dumps(dict(configs=meta, dt_s=dt, steps=steps), indent=1))


def stage_run(out, names=None):
    import cupy as cp
    from examples.q5_pzt_refinement import material
    pm = material(); setup = json.loads((out/'setup.json').read_text()); dt, steps = setup['dt_s'], setup['steps']
    for name in (names or CONFIGS):
        path = out/f'{name}.npz'; m = setup['configs'][name]
        if path.exists(): print('SKIP', name); continue
        print(f"ESTIMATE {name}: {m['vector_dofs']:,} DOFs, {steps} steps, ~{m['estimate_s']:.0f} s, "
              f"device {m['device_bytes']/1e9:.2f} GB, RSS {m['rss_bytes']/1e9:.2f} GB", flush=True)
        if m['estimate_s'] > LIMIT_S or m['device_bytes'] > LIMIT_B or m['rss_bytes'] > LIMIT_B:
            print('SKIPPED (over a small-test limit)', name, flush=True); continue
        slab, probes, _ = build(name, pm)
        imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()
        res = slab.run(dt, imp, steps, probes=probes); wall = time.perf_counter()-t0
        np.savez(path, disp=res.disp, volt=res.volt, dt=dt, wall_s=wall); print('DONE', name, f'{wall:.0f} s', flush=True)
        del slab, res; gc.collect(); cp.get_default_memory_pool().free_all_blocks()


def channels(rec):
    d = rec['disp']; k = len(PROBE_R)          # probes: top r1, top r2, bottom r1, bottom r2
    out = {}
    for i, rr in enumerate(PROBE_R):
        out[f'S0 launched r={rr*1e3:.0f}mm'] = (d[:, 1, i]+d[:, 1, k+i])/2
        out[f'A0 launched r={rr*1e3:.0f}mm'] = (d[:, 2, i]+d[:, 2, k+i])/2
    out['receiver voltage'] = rec['volt'][:, 0]
    return out


def window_end(q, fc):
    """First frame-reflection arrival (geometry + analytical group velocity; S0 for the voltage)."""
    from traxis.mesh_pass_metrics import analytical_group_velocity as cg
    mode = 'A0' if q.startswith('A0') else 'S0'
    lo, hi = max(f for f in (50e3, 100e3, 150e3, 200e3, 250e3, 300e3) if f <= fc), min(f for f in (50e3, 100e3, 150e3, 200e3, 250e3, 300e3) if f >= fc)
    v = cg(lo, mode) if lo == hi else cg(lo, mode)+(cg(hi, mode)-cg(lo, mode))*(fc-lo)/(hi-lo)
    r = RX if q.startswith('receiver') else float(q.split('r=')[1][:-2])/1e3
    return (2*INT-r)/v


def compare(test, ref):
    from scipy.signal import fftconvolve
    from examples.q5_phase3_strip import burst
    from traxis.mesh_pass_metrics import band_limit, padded_analytic, windowed_errors
    dt = float(ref['dt']); ct, cr = channels(test), channels(ref); n = len(ref['volt']); rows = []
    # End taper (cosine, last 5 us), identical for every configuration: the raw impulse responses keep
    # undamped MHz PZT-body ringing to the record end, and truncating it leaks into the burst band.
    m = int(round(5e-6/dt)); taper = np.ones(n); taper[-m:] = .5*(1+np.cos(np.pi*np.arange(1, m+1)/m))
    ct = {q: y*taper for q, y in ct.items()}; cr = {q: y*taper for q, y in cr.items()}
    for q in cr:
        yb = {}
        for fc in FREQS:
            N = n+int(np.ceil(5/fc/dt)); t = np.arange(N)*dt; b = burst(t, fc)
            yb[fc] = (t, fftconvolve(ct[q], b)[:N], fftconvolve(cr[q], b)[:N])
        peak = max(abs(padded_analytic(band_limit(t, yr, fc))).max() for fc, (t, _, yr) in yb.items())
        for fc, (t, yt, yr) in yb.items():
            full = windowed_errors(t, yt, yr, t[-1], fc); end = window_end(q, fc)
            pre = windowed_errors(t, yt, yr, end, fc)
            ad = padded_analytic(band_limit(t, yt-yr, fc)); keep = t < end
            rows.append(dict(quantity=q, frequency_hz=fc, in_dip=fc in DIP, frame_affected=fc == 50e3,
                             env_full=full['envelope_relative'], phase_full=full['phase_periods'],
                             env_pre=pre['envelope_relative'], phase_pre=pre['phase_periods'], pre_end_s=end,
                             peakrel_full=float(abs(ad).max()/peak), peakrel_pre=float(abs(ad[keep]).max()/peak)))
    return rows


PAIRS = [('C1', 'C2'), ('C2', 'C3'), ('U1.25', 'C3'), ('U1.667', 'C3'), ('U2.5', 'C3'), ('C1', 'C3'), ('R3', 'C3'),
         ('U2.5', 'U1.667'), ('U1.667', 'U1.25'), ('R1', 'R2'), ('R2', 'R3'), ('U1.25', 'R3'),
         ('U2.5', 'R3'), ('U1.667', 'R3'), ('R1', 'R3')]


def stage_analyze(out):
    recs = {n: np.load(out/f'{n}.npz') for n in CONFIGS if (out/f'{n}.npz').exists()}; result = {}
    for a, b in PAIRS:
        if a not in recs or b not in recs: continue
        rows = compare(recs[a], recs[b]); judged = [r for r in rows if r['frequency_hz'] >= 100e3 and not r['in_dip']]
        summary = dict(worst_env_pre=max(r['env_pre'] for r in judged), worst_phase_pre=max(r['phase_pre'] for r in judged),
                       worst_peakrel_pre=max(r['peakrel_pre'] for r in judged),
                       worst_env_full=max(r['env_full'] for r in judged), worst_peakrel_full=max(r['peakrel_full'] for r in judged),
                       worst_env_50k_full_frame_affected=max(r['env_full'] for r in rows if r['frequency_hz'] == 50e3))
        result[f'{a} vs {b}'] = dict(summary=summary, rows=rows)
        print(f'{a:7s} vs {b:7s} ' + ' '.join(f'{k}={100*v:.2f}%' for k, v in summary.items()), flush=True)
    setup = json.loads((out/'setup.json').read_text())
    for n, r in recs.items(): setup['configs'][n]['wall_s'] = float(r['wall_s'])
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS/'results.json').write_text(json.dumps(dict(setup=setup, pairs=result), indent=1))


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    if stage == 'setup': stage_setup(out, sys.argv[3].split(',') if len(sys.argv) > 3 else None)
    elif stage == 'run': stage_run(out, sys.argv[3].split(',') if len(sys.argv) > 3 else None)
    else: stage_analyze(out)
