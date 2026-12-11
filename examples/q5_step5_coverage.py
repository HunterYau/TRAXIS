"""Step 5 prerequisite 2: bond coverage with the randomizer's default 'patch' voids (one circular void at a seeded
random position), 80 % and 90 %, alongside the 80 % edge-void worst case.

A patch void breaks the PZT's symmetry, so these runs use the FULL model of the ring check
(examples/q5_step4_ring_check): 160 x 160 mm x 3.175 mm, 2.5 mm Q5, absorbing frame from 40 mm (40 mm wide), full
Q5 x Q3 bodies on nominal C2 patches (actuator at the centre: n_in 2, n_out 2, grade 1.5; receiver at +20 mm:
n_in 1, n_out 2), NCE51, nominal bond (30 um, eta 0.02 centred dashpot at 175 kHz) on both PZTs, 1 V impulse, 60 us.
Void seeds: actuator 1, receiver 2 (positions recorded). Every case computes its own coupled stable step
(traxis.time_step); all cases run at the common dt = 0.9 x the smallest, checked per case with policy 'raise'.
Metrics: ring-check compare() (launched S0/A0 at 15/25 mm in +y, -y, -x; receiver voltage), judged = worst over
100-300 kHz outside the dip, before the first frame reflection; reported against the nominal full-coverage case.
python -m examples.q5_step5_coverage <run|analyze>
"""
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_step4_ring_check as RC

OUT = Path('outputs/q5-step5'); DOCS = Path('docs/research-results/q5-step5')
CASES = {'F-T30': dict(coverage=1.), 'F-COV80-EDGE': dict(coverage=.8, void_kind='edge'),
         'F-COV80-PATCH': dict(coverage=.8, void_kind='patch'), 'F-COV90-PATCH': dict(coverage=.9, void_kind='patch')}
SEEDS = (1, 2); C = RC.C; RX = RC.RX


def build(name):
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import build_mesh, host_system
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    cs = CASES[name]; act = dict(c=C, R=.0035, P=.005, n_in=2, n_out=2, grade=1.5); rec = dict(c=RX, R=.0035, P=.005, n_in=1, n_out=2, grade=1.5)
    mesh = build_mesh(RC.L, RC.H, RC.TH, [act, rec]); hm, _ = plate_material(); pm, _ = pzt_material()
    base, _, info = host_system(mesh, hm); n = 3*len(mesh.points); fixed = np.zeros(n, bool); first = n; bodies = []
    for patch, g, e, seed in ((act, DiskGeometry(C, .0035, .0002, 'top', 1), 'voltage', SEEDS[0]),
                              (rec, DiskGeometry(RX, .0035, .0002, 'top', 1), 'open', SEEDS[1])):
        bond = load_bond(thickness_m=30e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3, coverage=cs['coverage'],
                         void_kind=cs.get('void_kind', 'edge'), void_seed=seed, log=None)
        b = build_body(mesh, patch, g, 'full', pm, z_order=3, electrical=e, fixed=fixed, first_dof=first, bond=bond); bodies.append(b); first = b.next_dof
    p = mesh.points; s = np.clip((np.maximum(abs(p[:, 0]-C[0]), abs(p[:, 1]-C[1]))-RC.INT)/RC.W, 0, 1)
    eta = np.tile(9*5400*4/RC.W*s**3, 3); probes = []
    for z in (RC.TH, 0.):
        for d in RC.DIRS.values():
            for r in RC.RADII:
                q = np.array([C[0]+d[0]*r, C[1]+d[1]*r, z]); k = int(np.argmin(np.linalg.norm(p-q, axis=1)))
                if np.linalg.norm(p[k]-q) > 1e-9: raise ValueError('probe is not a node')
                probes.append(k)
    slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    return slab, np.array(probes), dict(info, bodies=[b.report for b in bodies])


def void_centre(radius, fraction, seed):
    """The patch-void centre coverage_factors draws for this seed (relative to the disk centre)."""
    rng = np.random.default_rng(seed); rv = radius*math.sqrt(1-fraction); rho = (radius-rv)*math.sqrt(rng.random()); th = 2*math.pi*rng.random()
    return dict(centre_m=(rho*math.cos(th), rho*math.sin(th)), void_radius_m=rv)


def stage_run():
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.time_step import coupled_step
    OUT.mkdir(parents=True, exist_ok=True); lim_path = OUT/'coverage_dt.json'
    lims = json.loads(lim_path.read_text()) if lim_path.exists() else {}
    for nm in CASES:
        if nm in lims: continue
        slab, _, info = build(nm); _, rep = coupled_step(slab, None, log=None); lims[nm] = rep
        print(nm, 'DOFs', info['vector_dofs'], 'stable', f"{rep['stable_dt_s']*1e9:.4f} ns", flush=True)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); lim_path.write_text(json.dumps(lims, indent=1))
    dt = min(r['limit_dt_s'] for r in lims.values()); steps = int(math.ceil(RC.T_REC/dt))
    for nm in CASES:
        path = OUT/f'{nm}.npz'
        if path.exists(): print('SKIP', nm); continue
        with PeakMonitor() as mon:
            slab, probes, info = build(nm); est = steps*info['vector_dofs']*4.8e-9*1.15
            print(f"ESTIMATE {nm}: {info['vector_dofs']:,} DOFs, {steps} steps at {dt*1e9:.4f} ns "
                  f"(own limit {lims[nm]['limit_dt_s']*1e9:.4f} ns), ~{est:.0f} s, free RAM {psutil.virtual_memory().available/1e9:.1f} GB", flush=True)
            if est > 600: raise RuntimeError('over the time limit')
            if dt > lims[nm]['limit_dt_s']*(1+1e-12): raise RuntimeError('common dt above this case limit')
            imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()
            r = slab.run(dt, imp, steps, probes=probes, receivers=(1,), residual_check_every=1000, log=lambda s: None); wall = time.perf_counter()-t0
            resid = max(max(x['potential'], x['mass']) for x in slab.residual_log)
            del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        meta = dict(case=nm, spec=CASES[nm], dt_s=dt, steps=steps, time_step=lims[nm], wall_s=wall, max_cg_residual=resid, dofs=info['vector_dofs'],
                    body_dofs=[b['mech_dofs'] for b in info['bodies']], bonds=[b.get('bond') for b in info['bodies']], **mon.peaks())
        np.savez(path, disp=r.disp, volt=r.volt, dt=dt, meta=json.dumps(meta, default=str))
        print('DONE', nm, f"{wall:.0f} s, RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB, residual {resid:.1e}", flush=True)


def summary(rows):
    judged = [r for r in rows if r['frequency_hz'] >= 100e3 and not r['in_dip']]; out = {}
    for g in ('S0', 'A0', 'receiver'):
        sel = [r for r in judged if r['quantity'].startswith(g)]
        out[g] = {k: max(r[k] for r in sel) for k in ('env_pre', 'phase_pre', 'peakrel_pre', 'env_full')}
    pf = {}
    for r in rows:
        if r['quantity'].startswith('receiver'): pf[f"{r['frequency_hz']/1e3:.0f}kHz"] = dict(env_pre=r['env_pre'], peakrel_pre=r['peakrel_pre'])
    out['receiver_per_freq'] = pf; return out


def spectrum_ratio(a, b, freqs=(50e3, 100e3, 150e3, 200e3, 250e3, 300e3)):
    from traxis.electrical_loading import end_taper
    dt = float(a['dt']); n = len(a['volt']); tap = end_taper(n, dt); nf = 16*n; f = np.fft.rfftfreq(nf, dt)
    A = abs(np.fft.rfft(a['volt'][:, 0]*tap, nf)); B = abs(np.fft.rfft(b['volt'][:, 0]*tap, nf))
    return {f'{x/1e3:.0f}kHz': float(A[np.argmin(abs(f-x))]/B[np.argmin(abs(f-x))]) for x in freqs}


def stage_analyze():
    R = {n: dict(np.load(OUT/f'{n}.npz')) for n in CASES}
    for r in R.values(): r['meta'] = json.loads(str(r['meta']))
    res = dict(runs={n: {k: v for k, v in r['meta'].items()} for n, r in R.items()}, cases={})
    for n in CASES:
        if n == 'F-T30': continue
        s = summary(RC.compare(R[n], R['F-T30'])); s['receiver_spectrum_ratio'] = spectrum_ratio(R[n], R['F-T30'])
        s['coverage_achieved'] = [b['coverage_achieved'] for b in R[n]['meta']['bonds']]
        if CASES[n].get('void_kind') == 'patch':
            s['voids'] = [void_centre(.0035, CASES[n]['coverage'], sd) for sd in SEEDS]
        res['cases'][n] = s
        print(n, 'vs F-T30', {g: f"{100*s[g]['env_pre']:.2f}%/{100*s[g]['peakrel_pre']:.2f}%" for g in ('S0', 'A0', 'receiver')},
              'coverage', s['coverage_achieved'], 'ratio', {k: round(v, 3) for k, v in s['receiver_spectrum_ratio'].items()}, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'coverage_patch_voids.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    stage_run() if sys.argv[1] == 'run' else stage_analyze()
