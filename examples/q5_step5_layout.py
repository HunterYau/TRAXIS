"""Step 5: reduced 3-D PZT -> recess -> PZT layout (half symmetry, traxis.layout_slab).

Domain 300 x 60 mm x 3.175 mm (half of 300 x 120 mm about y = 0), absorbing frame 30 mm wide on x = 0, x = 300 mm and
y = 60 mm (eta = eta_max s^3, eta_max = 9*5400*4/W). Actuator PZT A at (50, 0) mm, recess (R 15 mm, depth 1.5 mm, bottom
face, flat layer interface at the floor) at (150, 0) mm, receiver PZT B at (250, 0) mm: the full-plate spacing
(PZT centre to recess centre 100 mm). Half Q5 x Q3 PZT bodies (NCE51), nominal bond (ASSUMED, not measured salol:
30 um, full coverage, json moduli, eta 0.02 centred dashpot at 175 kHz) on both PZTs; PZT damper off.
Meshes (the PZT and recess patches are refined with the plate):
  coarse  h 2.5 mm: PZT patch P 5 mm, n_in 2, n_out 2, grade 1.5 (C2); recess patch P 17.5 mm, n_in 3, n_out 4
  fine    h 2.0 mm: PZT patch P 6 mm, n_in 2, n_out 3, grade 1.5;      recess patch P 18 mm,   n_in 4, n_out 5
  (fine PZT patch: core 6x6 cells 0.53 mm vs 0.79, rim 24 segments vs 16, outer rings 0.53/0.79/1.18 mm vs 0.6/0.9;
  inner-ring radial spacing equal. n_in 3 was tried first: its 0.42 mm diagonal inner ring cut the step to 4.62 ns and
  the fine run over the 10 min limit; changed before any Step 5 result.)
Defect and healthy plates share each mesh (layout_slab: recess elements dropped / kept).
Time step: every case computes its own coupled stable step (traxis.time_step); the comparison runs use one common
dt = 0.9 x the smallest, checked against each case's own limit (policy 'raise').
Runs: D/H on both meshes (A driven by a 1 V impulse, B open, T_REC), reciprocity pair (coarse defect, both electrodes
shorted, B bond 60 um so the layout is not mirror symmetric, A drives / B drives), energy pair (coarse defect:
undamped without frame; damped with frame and dashpots).
Criteria (fixed before any result):
  coarse vs fine, defect / healthy / defect - healthy: Phase 2 (windowed envelope < 2 %, phase < 0.02 periods,
    E1 arrival |d| < 0.05 periods), judged 100-300 kHz outside the 270/285 kHz dip, window = whole record (the frame
    is part of the modelled continuum in both meshes; 50 kHz and the dip reported only);
  reciprocity: max |C_B v_B(A) - C_A v_A(B)| / max < 1e-6;
  energy: undamped relative drift < 1e-6 after the impulse; damped non-increasing (tolerance 1e-12 x max);
  same mesh: defect vs healthy before any recess echo can reach the pre-recess probe < 1e-6 of the peak.
python -m examples.q5_step5_layout <plan|run [names]|analyze>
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
OUT = Path('outputs/q5-step5'); DOCS = Path('docs/research-results/q5-step5')
LX, LY, TH, W = .300, .060, .003175, .030
XA, XR, XB, RR, DEPTH = .050, .150, .250, .015, .0015
T_REC, T_RECIP, E_STEPS = 110e-6, 70e-6, 2000
MESHES = {'coarse': dict(h=.0025, pzt=dict(P=.005, n_in=2, n_out=2, grade=1.5), recess=dict(P=.0175, n_in=3, n_out=4)),
          'fine': dict(h=.002, pzt=dict(P=.006, n_in=2, n_out=3, grade=1.5), recess=dict(P=.018, n_in=4, n_out=5))}
CASES = {'C-D': ('coarse', True, 'main'), 'C-H': ('coarse', False, 'main'), 'F-D': ('fine', True, 'main'), 'F-H': ('fine', False, 'main'),
         'RECIP-AB': ('coarse', True, 'recip-a'), 'RECIP-BA': ('coarse', True, 'recip-b'),
         'ENERGY-UNDAMPED': ('coarse', True, 'energy-undamped'), 'ENERGY-DAMPED': ('coarse', True, 'energy-damped')}
PROBES = {'pre x=100': (.100, 0.), 'post x=200': (.200, 0.), 'side x=150 y=20': (.150, .020)}
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3); DIP = (270e3, 285e3)
NS_PER_DOF_STEP = 5.3e-9                                     # measured: ring check 4.7e-9, coverage runs 5.25e-9 (incl. bodies)


def bond(thickness=30e-6, damper=True):
    from traxis.conforming_bond import load_bond
    return load_bond(thickness_m=thickness, loss_factor=.02, damper=damper, reference_frequency_hz=175e3, log=None)


def build(name, mesh_cache={}, config=None, deterministic_host=False):
    """config=None: the original path (sparse_pzt.SparseCoupledSlab; returns slab, probes, info; used by stage_plan).
    config = traxis.q5_solver.SolverConfig (default stack, or .legacy() = the original path): returns a CoupledSolver."""
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    mname, defect, kind = CASES[name]; m = MESHES[mname]
    if mname not in mesh_cache:
        mesh_cache.clear()
        pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (XA, XB)]
        mesh_cache[mname] = build_mesh(LX, LY, m['h'], TH, pzt_patches=pz, recess=dict(c=(XR, 0.), R=RR, depth=DEPTH, **m['recess']))
    mesh = mesh_cache[mname]; hm, _ = plate_material(); pm, _ = pzt_material()
    deterministic_host = deterministic_host or (config is not None and not config.legacy_reference)   # the adopted stack: deterministic host
    base, fixed, info = host_system(mesh, hm, defect=defect, deterministic=deterministic_host)
    elec = {'main': ('voltage', 'open'), 'recip-a': ('voltage', 'voltage'), 'recip-b': ('voltage', 'voltage'),
            'energy-undamped': ('voltage', 'open'), 'energy-damped': ('voltage', 'open')}[kind]
    bonds = (bond(damper=kind != 'energy-undamped'), bond(60e-6 if kind.startswith('recip') else 30e-6, damper=kind != 'energy-undamped'))
    first = 3*len(mesh.points); bodies = []
    for p, e, bd in zip(mesh.patches, elec, bonds):
        b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=bd, **({} if config is None else dict(body_mass=config.body_mass))); bodies.append(b); first = b.next_dof
    eta = np.zeros(3*len(mesh.points)) if kind == 'energy-undamped' else frame_eta(mesh.points, LX, LY, W)
    probes = []
    for z in (TH, 0.):
        for x, y in PROBES.values():
            q = np.array([x, y, z]); k = int(np.argmin(np.linalg.norm(mesh.points-q, axis=1)))
            if np.linalg.norm(mesh.points[k]-q) > 1e-9: raise ValueError(f'probe {q} is not a node')
            probes.append(k)
    if config is not None:
        from traxis.q5_solver import CoupledSolver
        solver = CoupledSolver(config, base, fixed, bodies, eta, mesh=mesh, material=hm, defect=defect)
        info.update(mesh=mname, h=m['h'], body_dofs=[int(b.nfree) for b in bodies], bonds=[b.report.get('bond') for b in bodies],
                    recess_elements=int(mesh.recess_elements.sum()), interface_z=mesh.interface_z, deterministic_host=deterministic_host)
        return solver, np.array(probes), info
    slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    info.update(mesh=mname, h=m['h'], body_dofs=[int(b.nfree) for b in bodies], bonds=[b.report.get('bond') for b in bodies],
                recess_elements=int(mesh.recess_elements.sum()), interface_z=mesh.interface_z)
    return slab, np.array(probes), info


def stage_plan():
    import cupy as cp
    import psutil
    from traxis.time_step import coupled_step
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/'layout_plan.json'
    plan = json.loads(path.read_text()) if path.exists() else {}
    for nm in CASES:
        if nm in plan: continue
        t0 = time.perf_counter(); slab, _, info = build(nm); _, rep = coupled_step(slab, None, log=None)
        plan[nm] = dict(time_step=rep, dofs=int(slab.n), host_dofs=info['vector_dofs'], info=info, build_s=time.perf_counter()-t0,
                        free_ram_gb=psutil.virtual_memory().available/1e9)
        print(f"{nm}: {slab.n:,} DOFs (host {info['vector_dofs']:,}), host-only dt {info['host_dt_s']*1e9:.3f} ns, coupled stable "
              f"{rep['stable_dt_s']*1e9:.4f} ns (limit {rep['limit_dt_s']*1e9:.4f}), min edge {info['min_edge_m']*1e3:.3f} mm, "
              f"build {plan[nm]['build_s']:.0f} s", flush=True)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); path.write_text(json.dumps(plan, indent=1, default=str))
    main = [n for n in CASES if CASES[n][2] == 'main']; dt = min(plan[n]['time_step']['limit_dt_s'] for n in main)
    dt_r = min(plan[n]['time_step']['limit_dt_s'] for n in ('RECIP-AB', 'RECIP-BA', 'ENERGY-UNDAMPED', 'ENERGY-DAMPED'))
    plan['_common'] = dict(dt_main_s=dt, steps_main=math.ceil(T_REC/dt), dt_aux_s=min(dt, dt_r))
    for nm in CASES:
        steps = steps_for(nm, plan); est = steps*plan[nm]['dofs']*NS_PER_DOF_STEP*(1.15 if 'ENERGY' in nm else 1.)
        plan[nm]['estimate'] = dict(steps=steps, seconds=est)
        print(f"ESTIMATE {nm}: {plan[nm]['dofs']:,} DOFs, {steps} steps, ~{est:.0f} s", flush=True)
    path.write_text(json.dumps(plan, indent=1, default=str))


def steps_for(nm, plan):
    kind = CASES[nm][2]; c = plan['_common']
    if kind == 'main': return c['steps_main']
    return math.ceil(T_RECIP/c['dt_aux_s']) if kind.startswith('recip') else E_STEPS


def run_case(nm, config=None):
    """Default: the adopted solver stack (traxis.q5_solver.SolverConfig()), records in OUT/adopted/. config =
    SolverConfig.legacy() (CLI --legacy-reference): the original reference path, records in OUT/ as before."""
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_solver import SolverConfig, json_meta
    config = config or SolverConfig(); legacy = config.legacy_reference
    plan = json.loads((OUT/'layout_plan.json').read_text())
    odir = OUT if legacy else OUT/('adopted' if config.plate_precision == 'auto' else f'adopted-{config.plate_precision}'); odir.mkdir(parents=True, exist_ok=True)
    path = odir/f'{nm}.npz'
    if path.exists(): print('SKIP', nm, path); return
    kind = CASES[nm][2]; dt = plan['_common']['dt_main_s'] if kind == 'main' else plan['_common']['dt_aux_s']; steps = steps_for(nm, plan)
    with PeakMonitor() as mon:
        solver, probes, info = build(nm, config=config); est = plan[nm]['estimate']['seconds']*(1. if legacy else .5)
        print(f"ESTIMATE {nm}: {solver.n:,} DOFs, {steps} x dt0 {dt*1e9:.4f} ns ({config.time_scheme}), ~{est:.0f} s, "
              f"free RAM {psutil.virtual_memory().available/1e9:.1f} GB", flush=True)
        if est > 600: raise RuntimeError(f'{nm}: over the 10 min limit')
        imp = np.zeros(steps); imp[0] = 1.; kw = dict(probes=probes, residual_check_every=1000)
        if kind == 'recip-a': kw.update(actuator=0, receivers=(1,) if legacy else (1, 0))
        elif kind == 'recip-b': kw.update(actuator=1, receivers=(0,) if legacy else (0, 1))
        else: kw.update(actuator=0, receivers=(1, 0))
        if kind.startswith('energy'): kw['energy_every'] = 10
        r = solver.run(dt, imp, steps, **kw)
        cap = [float(c) for c in solver.slab.group.cap]
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    if not legacy and kind.startswith('recip'): r.volt = r.volt[:, :1]                       # the receiving electrode, as the legacy record
    meta = dict(case=nm, spec=CASES[nm], dt_s=r.dt, steps=r.steps, max_cg_residual=r.max_residual, dofs=info['vector_dofs'],
                info=info, capacitance_f=cap, **r.metadata, **mon.peaks())                       # r.metadata carries wall_s, s_per_step
    np.savez(path, disp=r.disp, volt=r.volt, energy=r.energy if r.energy is not None else np.zeros(0), dt=r.dt, meta=json_meta(meta))
    print('DONE', nm, f"{r.wall_s:.0f} s ({r.metadata['s_per_step']*1e3:.3f} ms/step), precision {r.metadata['solver']['plate_precision_used']}, "
          f"RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB, residual "
          f"{r.max_residual if r.max_residual is None else f'{r.max_residual:.1e}'}", flush=True)


def channels(rec):
    d = rec['disp']; k = len(PROBES); out = {}
    for i, (name, (x, y)) in enumerate(PROBES.items()):
        ux = (d[:, 0, i]+d[:, 0, k+i])/2
        out[f'S0 {name}'] = ux; out[f'A0 {name}'] = (d[:, 2, i]+d[:, 2, k+i])/2
    out['receiver voltage'] = rec['volt'][:, 0]; return out


def bursts(y, dt, n, fc):
    from scipy.signal import fftconvolve
    from examples.q5_phase3_strip import burst
    m = int(round(5e-6/dt)); taper = np.ones(n); taper[-m:] = .5*(1+np.cos(np.pi*np.arange(1, m+1)/m))
    N = n+int(np.ceil(5/fc/dt)); t = np.arange(N)*dt; return t, fftconvolve(y[:n]*taper, burst(t, fc))[:N]


def two_mesh(ca, fa, cb=None, fb=None):
    """Phase 2 rows coarse vs fine (or defect - healthy when cb/fb given) on every channel and frequency."""
    from traxis.mesh_pass_metrics import compare
    dt = float(fa['dt']); n = min(len(ca['volt']), len(fa['volt'])); rows = []
    A, B = channels(ca), channels(fa); Ah = channels(cb) if cb is not None else None; Bh = channels(fb) if fb is not None else None
    for q in B:
        for fc in FREQS:
            t, yc = bursts(A[q] if Ah is None else A[q]-Ah[q], dt, n, fc); _, yf = bursts(B[q] if Bh is None else B[q]-Bh[q], dt, n, fc)
            row = compare(t, yc, yf, fc, float(t[-1])); row.update(quantity=q, judged=bool(fc >= 100e3 and fc not in DIP)); rows.append(row)
    return rows


def verdict(rows):
    j = [r for r in rows if r['judged']]; inside = [r for r in j if r['direct_packet_inside_window']]
    env = max((r['envelope_relative'] for r in inside), default=None); ph = max((r['phase_periods'] for r in inside), default=None)
    arr = [abs(r['arrival_difference_periods']) for r in j if r.get('arrival_difference_periods') is not None]
    fails = [dict(q=r['quantity'], f=r['frequency_hz'], env=r['envelope_relative'], ph=r['phase_periods'], arr=r.get('arrival_difference_periods'))
             for r in j if r['windowed_pass'] is False or r.get('arrival_pass') is False]
    return dict(rows_judged=len(j), rows_inside=len(inside), worst_envelope=env, worst_phase_periods=ph, worst_arrival_periods=max(arr, default=None),
                failures=fails, pass_=bool(inside and not fails))


def stage_analyze():
    from traxis.material_config import plate_material
    R = {n: dict(np.load(OUT/f'{n}.npz')) for n in CASES if (OUT/f'{n}.npz').exists()}
    for r in R.values(): r['meta'] = json.loads(str(r['meta']))
    res = dict(runs={n: r['meta'] for n, r in R.items()})
    if all(k in R for k in ('C-D', 'F-D', 'C-H', 'F-H')):
        for tag, args in (('defect', (R['C-D'], R['F-D'])), ('healthy', (R['C-H'], R['F-H'])),
                          ('defect_minus_healthy', (R['C-D'], R['F-D'], R['C-H'], R['F-H']))):
            rows = two_mesh(*args); res[f'coarse_vs_fine_{tag}'] = dict(verdict=verdict(rows), rows=rows)
            print(tag, {k: v for k, v in res[f'coarse_vs_fine_{tag}']['verdict'].items() if k != 'failures'},
                  'failures', len(res[f'coarse_vs_fine_{tag}']['verdict']['failures']), flush=True)
    for m, (d, h) in (('coarse', ('C-D', 'C-H')), ('fine', ('F-D', 'F-H'))):           # same mesh: no difference before an echo
        if d in R and h in R:
            hm, _ = plate_material(); E, nu, rho = hm.young_pa, hm.poisson, hm.density_kg_m3
            cl = math.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu))); path = (XR-RR-(XA+.0035))+(XR-RR-PROBES['pre x=100'][0])
            tmax = .9*path/cl; k = int(tmax/float(R[d]['dt'])); a, b = channels(R[d]), channels(R[h]); q = 'S0 pre x=100'
            rel = float(abs(a[q][:k]-b[q][:k]).max()/abs(b[q]).max()); qa = 'A0 pre x=100'; rel2 = float(abs(a[qa][:k]-b[qa][:k]).max()/abs(b[qa]).max())
            diffs = {q: float(abs(a[q]-b[q]).max()/abs(b[q]).max()) for q in b}
            res[f'same_mesh_{m}'] = dict(t_before_echo_s=tmax, c_longitudinal=cl, pre_probe_rel_diff=max(rel, rel2), pass_=bool(max(rel, rel2) < 1e-6),
                                         whole_record_defect_vs_healthy=diffs, dropped_elements=R[d]['meta']['info']['dropped_elements'],
                                         inert_nodes=R[d]['meta']['info']['inert_nodes'], same_node_count=R[d]['meta']['info']['scalar_nodes'] == R[h]['meta']['info']['scalar_nodes'])
            print('same mesh', m, res[f'same_mesh_{m}']['pre_probe_rel_diff'], flush=True)
    if 'RECIP-AB' in R and 'RECIP-BA' in R:
        ab = R['RECIP-AB']['volt'][:, 0]*R['RECIP-AB']['meta']['capacitance_f'][1]; ba = R['RECIP-BA']['volt'][:, 0]*R['RECIP-BA']['meta']['capacitance_f'][0]
        err = float(abs(ab-ba).max()/abs(ab).max()); res['reciprocity'] = dict(max_rel=err, pass_=bool(err < 1e-6)); print('reciprocity', err, flush=True)
    for nm in ('ENERGY-UNDAMPED', 'ENERGY-DAMPED'):
        if nm in R:
            e = R[nm]['energy'][1:]; drift = float(abs(e-e[0]).max()/e[0]); inc = float(np.diff(e).max()/e.max())
            ok = drift < 1e-6 if nm == 'ENERGY-UNDAMPED' else inc <= 1e-12
            res[nm.lower()] = dict(first=float(e[0]), last=float(e[-1]), max_rel_drift=drift, max_rel_increase=inc, pass_=bool(ok))
            print(nm, res[nm.lower()], flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'layout.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'plan': stage_plan()
    elif sys.argv[1] == 'run':
        import argparse
        from traxis.q5_solver import add_solver_arguments, config_from_args
        ap = add_solver_arguments(argparse.ArgumentParser()); ap.add_argument('stage'); ap.add_argument('cases', nargs='?')
        args = ap.parse_args(); cfg = config_from_args(args)
        for nm in (args.cases.split(',') if args.cases else CASES): run_case(nm, cfg)
    else: stage_analyze()
