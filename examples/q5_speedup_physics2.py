"""Speedup round 2, Step 3: physics regression of the best stack against the reference (small models only).

Reference = consistent PZT mass, FP64, current default code. Best stack = what Steps 1-2 select (set in BEST below,
fixed before any Step 3 result). Host-only checks use the parts of the stack that act on the plate (FP32 + affine
plate kernel; time scheme); coupled checks use the whole stack through traxis.q5_engine.

Stages (each a fresh process, small-test limits):
  strip CFG KIND MODE   3-D plane-strain strip (one element wide, u_y = 0 on both y faces), checks 1 and 2
                        CFG ref | best ; KIND R (1.08 m right absorbing layer) | F (free edge at 500 mm); MODE S0 | A0
  recess CFG MESH PLATE MODE   Step 1b large recess slab re-run with the best stack's plate kernel (check 3)
  energy CFG            undamped layout (no frame, no dashpots): energy every 10 steps (check 4)
  recip CFG             reciprocity, both electrodes shorted, B bond 60 um (check 5)
  bond CFG              perfect-bond layout C-D (check 9)
  datasheet             free PZT disk with the lumped body mass (check 8, CPU)
  analyze               all checks -> docs/research-results/q5-speedup-tests-2/physics.json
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
from examples import q5_step5_layout as S5
from examples import q5_speedup_tests2 as T2

OUT = Path('outputs/q5-speedup-tests-2/physics'); DOCS = T2.DOCS; DT = T2.DT
BEST = dict(mass='lumped', affine=True, fp32=True, condensed=True, graph=48, scheme='me4', mult=2)   # Steps 1-2: a+b+c+d+i+g+e2 (ME4 2x)
FREQS6 = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3)


def _free_gb():
    import psutil
    return psutil.virtual_memory().available/1e9


def _progress(tag):
    p = OUT/'progress'/f'{tag}.log'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('')

    def f(done, total, el):
        with p.open('a') as s: s.write(json.dumps(dict(phase='propagating', steps_completed=done, requested_steps=total, elapsed_seconds=el, detail=tag))+'\n')
    return f


def _result(tag, ok, wall, err=None):
    (OUT/'progress'/f'{tag}.result.json').write_text(json.dumps(dict(completed=ok, wall_seconds=wall, error=err)))


# ---------------------------------------------------------------------------------------------------------- strip (1, 2)
L_LEFT, L_PLATE, XS, OBS, R_REF = .36, .5, .15, (.20, .30, .35, .45), 1.08
T_STRIP = 600e-6


def strip_system(kind, cfg):
    from traxis.layout_slab import build_mesh, host_system
    from traxis.material_config import plate_material
    from traxis.q5_fast_ops import plate_storage
    h = .0025; Lx = L_LEFT+L_PLATE+(R_REF if kind == 'R' else 0.)
    mesh = build_mesh(Lx, h, h, S5.TH, interface_z=S5.DEPTH); hm, _ = plate_material()
    base, fixed, info = host_system(mesh, hm, deterministic=True); p = mesh.points; ns = len(p)
    fixed = fixed.copy(); fixed[ns+np.flatnonzero(abs(p[:, 1]-h) < 1e-12)] = True                 # u_y = 0 on y = h too: plane strain
    st = base.stiffness.storage if cfg == 'ref' else plate_storage(mesh, hm, defect=False, affine=BEST['affine'], fp32=BEST['fp32'])
    W = 9*5400*4
    s = np.zeros(ns); s = np.maximum(s, np.clip((L_LEFT-p[:, 0])/L_LEFT, 0, 1)**3*W/L_LEFT)
    if kind == 'R': s = np.maximum(s, np.clip((p[:, 0]-(L_LEFT+L_PLATE))/R_REF, 0, 1)**3*W/R_REF)
    eta = np.tile(s, 3)
    # line traction along y at x = L_LEFT + XS, top and bottom faces, consistent GLL line weights (one element wide)
    from traxis.tensor_hex import line_rule
    _, w, *_ = line_rule(5); xs = L_LEFT+XS; line = {}
    g = (line_rule(5)[0]+1)/2
    for j in range(6): line[round(g[j]*h*1e10)] = line.get(round(g[j]*h*1e10), 0.)+w[j]/2*h
    def force(mode):
        f = np.zeros(3*ns)
        for z, sg in ((S5.TH, 1.), (0., 1. if mode == 'S0' else -1.)):
            ids = np.flatnonzero((abs(p[:, 0]-xs) < 1e-9) & (abs(p[:, 2]-z) < 1e-12))
            if len(ids) != 6: raise ValueError('source line')
            for i in ids: f[i] += sg*line[round(p[i, 1]*1e10)]
        return f
    probes = []
    for x in OBS:
        for z in (S5.TH, 0.):
            k = int(np.argmin(np.linalg.norm(p-np.array([L_LEFT+x, 0., z]), axis=1)))
            if np.linalg.norm(p[k]-np.array([L_LEFT+x, 0., z])) > 1e-9: raise ValueError('probe')
            probes.append(k)
    return mesh, base, st, fixed, eta, force, np.array(probes), info


def strip(cfg, kind, mode):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    mult = BEST['mult'] if cfg == 'best' else 1; scheme = BEST['scheme'] if cfg == 'best' else 'cd'; dt = DT*mult; steps = math.ceil(T_STRIP/dt)
    tag = f'strip-{cfg}-{kind}-{mode}'; OUT.mkdir(parents=True, exist_ok=True)
    with PeakMonitor() as mon:
        mesh, base, st, fixed, eta, force, probes, info = strip_system(kind, cfg); ns = len(mesh.points); n = 3*ns
        print(f'ESTIMATE {tag}: {n/1e6:.2f}M DOFs, {steps} steps at {dt*1e9:.4f} ns ({scheme}), ~{steps*n*1.5e-10*(2 if scheme == "me4" else 1):.0f} s, '
              f'< 2 GB RAM / device; host stable dt {info["host_dt_s"]*1e9:.3f} ns; free RAM {_free_gb():.1f} GB', flush=True)
        if scheme == 'cd' and dt > info['host_dt_s']: raise ValueError('CD step above the host limit')
        keep = cp.asarray((~fixed).astype(float)); minv = cp.asarray(1/base.mass_diagonal)*keep; c = cp.asarray(eta*dt/2)
        f = cp.asarray(force(mode))*minv; idx = cp.asarray(np.concatenate([probes+cc*ns for cc in range(3)])); P = len(probes)
        u, uo, r, z = (cp.zeros(n) for _ in range(4)); rec = cp.zeros((steps, 3*P)); d2 = dt*dt; c12 = d2/12
        upd = cp.ElementwiseKernel('float64 u, float64 uo, float64 a, float64 c, float64 dt2, float64 keep', 'float64 un',
                                   'un = keep*(2*u - (1-c)*uo + dt2*a)/(1+c)', 'strip_cd')
        prog = _progress(tag); t0 = time.perf_counter()
        for k in range(steps):
            if scheme == 'me4':
                st._launch(u, r, 1.); z[...] = (u-c12*(r*minv))*keep; st._launch(z, r, -1.)
            else: st._launch(u, r, -1.)
            r *= minv
            if k == 0: r += f
            un = upd(u, uo, r, c, d2, keep); uo, u = u, un; rec[k] = u[idx]
            if k % 5000 == 0: prog(k, steps, time.perf_counter()-t0)
        cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0
    meta = dict(tag=tag, cfg=cfg, kind=kind, mode=mode, scheme=scheme, dt_s=dt, steps=steps, dofs=n, wall_s=wall, host_dt_s=info['host_dt_s'],
                plate=getattr(st, 'report', 'deterministic FP64'), **mon.peaks())
    np.savez(OUT/f'{tag}.npz', rec=cp.asnumpy(rec).reshape(steps, 3, P), dt=dt, meta=json.dumps(meta, default=str)); _result(tag, True, wall)
    print('DONE', tag, f'{wall:.1f} s', flush=True)


# ---------------------------------------------------------------------------------------------------------- recess (3)
def recess(cfg, mesh_name, plate, mode):
    """Step 1b large recess slab (examples.q5_recess_large settings), host only, best-stack plate kernel. Same setup.json
    (dt 7.806 ns, 90 us) and probes as the stored reference; output to outputs/q5-speedup-tests-2/physics/recess-<cfg>/."""
    import cupy as cp
    from examples import q5_recess_large  # noqa: F401  (sets the Step 1b geometry on q5_recess_patch)
    from examples import q5_recess_patch as Q
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_fast_ops import FastPlateStorage
    from traxis.recess_slab import HostOperator, geometry, line_source, run
    src = Path('outputs/q5-recess-large'); out = OUT/f'recess-{cfg}'; out.mkdir(parents=True, exist_ok=True)
    if not (out/'setup.json').exists(): (out/'setup.json').write_text((src/'setup.json').read_text())
    setup = json.loads((out/'setup.json').read_text()); dt, steps = setup['dt_s'], setup['steps']
    mult = BEST['mult'] if cfg == 'best' else 1; scheme = BEST['scheme'] if cfg == 'best' else 'cd'
    # v2: the best stack runs ME4 at the absolute production step 2 x 4.612 ns (= DT * mult); the recess slab's own CD step
    # (7.806 ns = 0.95 x the fine-mesh stable step) doubled would exceed the ME4 limit on Q5-2.0 (v1, kept in recess-best-v1)
    if mult != 1: T_rec = dt*steps; dt = DT*mult; steps = math.ceil(T_rec/dt-1e-9)
    tag = f'{mesh_name}|{plate}|{mode}'; path = out/f'{tag.replace("|", "_")}.npz'
    mesh = Q.mesh_for(mesh_name); eta = Q.eta_for(mesh); pts = Q.points(); pr = Q.probes(mesh, pts)
    est = steps*setup['configs'][f'{mesh_name}|{plate}']['step_s']*(2 if scheme == 'me4' else 1)
    print(f'ESTIMATE recess {cfg} {tag}: {3*len(mesh.points):,} DOFs, {steps} steps at {dt*1e9:.3f} ns, ~{est:.0f} s (FP64 timing), '
          f'< 4 GB RAM, < 3 GB device; free RAM {_free_gb():.1f} GB', flush=True)
    if est > 560: raise RuntimeError('over the small-test limit')
    with PeakMonitor() as mon:
        keep = ~mesh.recess_elements if plate == 'defect' else None
        op = HostOperator(mesh, Q.material(), keep_elements=keep, deterministic=True)
        if cfg == 'best':
            sub = np.ones(len(mesh.elements), bool) if keep is None else keep; inv, vol, *_ = geometry(mesh, sub)
            st = FastPlateStorage(cp, mesh.elements[sub], inv, vol, Q.material(), op.ns, affine=BEST['affine'], fp32=BEST['fp32'])
            del inv, vol; op.st = st; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        f = line_source(mesh, Q.XS, mode)
        if dt > (math.sqrt(3) if scheme == 'me4' else 1.)*op.stable_dt: raise RuntimeError('dt above the stable step')
        if scheme == 'me4':                                  # z = u - dt^2/12 M^-1 K u, K applied to z (as traxis.q5_engine)
            apply1 = op.apply; zb = cp.zeros(3*op.ns); tmp = cp.zeros(3*op.ns); c12 = dt*dt/12

            def apply_me4(u, r):
                apply1(u, tmp); zb[...] = (u-c12*(tmp*op.minv))*op.keep; apply1(zb, r)
            op.apply = apply_me4
        ptag = f'recess-{cfg}-{path.stem}'; prog = _progress(ptag); apply0 = op.apply; cnt = [0]; t0 = time.perf_counter()

        def apply(u, r):                                     # progress only: same call, same arguments
            apply0(u, r); cnt[0] += 1
            if cnt[0] % 1000 == 0: prog(cnt[0], steps, time.perf_counter()-t0)
        op.apply = apply
        rec, _ = run(op, f, eta, dt, steps, pr); wall = time.perf_counter()-t0; prog(steps, steps, wall); _result(ptag, True, wall)
        report = getattr(op.st, 'report', None)
    np.savez(path, rec=rec, dt=dt, labels=np.array([l for l, _ in pts]))
    info = dict(tag=tag, cfg=cfg, scheme=scheme, mult=mult, dofs=op.info['vector_dofs'], dt_s=dt, steps=steps, wall_s=wall, stable_dt_s=op.stable_dt, plate=report, **mon.peaks())
    (out/f'{path.stem}.json').write_text(json.dumps(info, indent=1, default=str)); print('DONE', json.dumps(info, default=str), flush=True)


# ---------------------------------------------------------------------------------------------------------- coupled builds
def _opt(cfg):
    """Options of a coupled config: ref | best | diagnostic variants best-fp64 (plate kernel FP64, rest as best) and
    best-cd (central difference at dt0, rest as best)."""
    o = dict(BEST)
    if cfg == 'best-fp64': o['fp32'] = False
    if cfg == 'best-cd': o.update(scheme='cd', mult=1)
    return o


def build_coupled(kind, cfg, case='C-D'):
    """kind: energy (undamped: no frame, no dashpots, B open) | recip (both shorted, B bond 60 um) | bond (perfect bond, C-D);
    cfg: ref (SparseCoupledSlab, consistent, atomic FP64 = the reference code) | best (FastSlab + engine)."""
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.q5_fast_ops import FastSlab, plate_storage
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    mname, defect, _ = S5.CASES[case]; m = S5.MESHES[mname]
    pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (S5.XA, S5.XB)]
    mesh = build_mesh(S5.LX, S5.LY, m['h'], S5.TH, pzt_patches=pz, recess=dict(c=(S5.XR, 0.), R=S5.RR, depth=S5.DEPTH, **m['recess']))
    hm, _ = plate_material(); pm, _ = pzt_material()
    base, fixed, info = host_system(mesh, hm, defect=defect, deterministic=cfg != 'ref')
    plate = None
    if cfg != 'ref':
        o = _opt(cfg); plate = plate_storage(mesh, hm, defect=defect, affine=o['affine'], fp32=o['fp32']); base.stiffness.storage = plate
    elec = {'energy': ('voltage', 'open'), 'recip': ('voltage', 'voltage'), 'bond': ('voltage', 'open')}[kind]
    bonds = {'energy': (S5.bond(damper=False), S5.bond(damper=False)), 'recip': (S5.bond(), S5.bond(60e-6)), 'bond': (None, None)}[kind]
    first = 3*len(mesh.points); bodies = []
    for p, e, bd in zip(mesh.patches, elec, bonds):
        b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed, first_dof=first,
                       bond=bd, body_mass='consistent' if cfg == 'ref' else BEST['mass']); bodies.append(b); first = b.next_dof
    eta = np.zeros(3*len(mesh.points)) if kind == 'energy' else frame_eta(mesh.points, S5.LX, S5.LY, S5.W)
    probes = []
    for z in (S5.TH, 0.):
        for x, y in S5.PROBES.values():
            q = np.array([x, y, z]); probes.append(int(np.argmin(np.linalg.norm(mesh.points-q, axis=1))))
    if cfg == 'ref': slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    else: slab = FastSlab(base, fixed, bodies, eta, iterations=(50, 64), det_cg=True, plate=plate)
    return slab, bodies, np.array(probes), mesh


def coupled(kind, cfg, extra=''):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_engine import Engine
    from traxis.time_step import coupled_step
    T = dict(energy=350e-6, recip=70e-6, bond=110e-6)[kind]
    if kind == 'energy' and cfg == 'ref': T = 110e-6                       # consistent FP64 at 350 us would take ~16 min (> 10 min)
    O = _opt(cfg); mult = O['mult'] if cfg != 'ref' else 1; dt = DT*mult; steps = math.ceil(T/dt-1e-9)
    if kind == 'bond' and cfg == 'ref': steps = T2.STEPS
    tag = f'{kind}-{cfg}{extra}'; OUT.mkdir(parents=True, exist_ok=True)
    ms = (11.9 if cfg == 'ref' else 2.8)*(2 if kind == 'recip' and cfg == 'ref' else 1)*(1.12 if kind == 'energy' else 1.)
    print(f'ESTIMATE {tag}: 2.63M DOFs, {steps} steps at {dt*1e9:.4f} ns, ~{steps*ms*1e-3:.0f} s (+~60 s setup), < 3 GB RAM, < 2.5 GB device; '
          f'free RAM {_free_gb():.1f} GB', flush=True)
    if steps*ms*1e-3 > 560: raise RuntimeError('over the small-test limit')
    prog = _progress(tag)
    with PeakMonitor() as mon:
        slab, bodies, probes, mesh = build_coupled(kind, cfg); _, ts = coupled_step(slab, None, log=None)
        imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter(); out = {}
        if cfg == 'ref':
            if kind == 'recip':
                for nm, a, rc in (('ab', 0, (1,)), ('ba', 1, (0,))):
                    r = slab.run(dt, imp, steps, actuator=a, receivers=rc, probes=probes, residual_check_every=1000, log=lambda s: None)
                    out[f'volt_{nm}'] = r.volt; prog(steps if nm == 'ba' else steps//2, steps, time.perf_counter()-t0)
            else:
                r = slab.run(dt, imp, steps, actuator=0, receivers=(1, 0), probes=probes, residual_check_every=1000, log=lambda s: None,
                             energy_every=10 if kind == 'energy' else 0)
                out.update(disp=r.disp, volt=r.volt, energy=r.energy)
            cap = slab.group.cap
        else:
            acts = (0, 1) if kind == 'recip' else (0,)
            eng = Engine(slab, bodies, actuators=acts, condensed=O['condensed'], scheme=O['scheme'], receivers_open=kind != 'recip')
            r = eng.run(dt, imp, steps, probes=probes, graph=0 if kind == 'energy' else O['graph'], residual_check_every=1000, log=None,
                        progress=prog, energy_every=10 if kind == 'energy' else 0)
            if kind == 'recip': out.update(volt_ab=r.volt[0][:, [1]], volt_ba=r.volt[1][:, [0]])
            else: m0 = eng.member(r, 0); out.update(disp=m0.disp, volt=m0.volt, energy=np.array(eng.energies))
            cap = slab.group.cap
        wall = time.perf_counter()-t0
    meta = dict(tag=tag, kind=kind, cfg=cfg, dt_s=dt, steps=steps, wall_s=wall, time_step=ts, capacitance_f=[float(c) for c in cap],
                options=None if cfg == 'ref' else O, **mon.peaks())
    np.savez(OUT/f'{tag}.npz', dt=dt, meta=json.dumps(meta, default=str), **out); _result(tag, True, wall)
    print('DONE', tag, f'{wall:.1f} s', flush=True)


# ---------------------------------------------------------------------------------------------------------- datasheet (8)
def datasheet():
    """Free disk (n_in 2, z_order 3) as examples.q5_step4_datasheet with the body mass of the stack (lumped)."""
    from examples import q5_step4_datasheet as S4
    from traxis.material_config import pzt_material
    from traxis.pzt_lumped import lumped_mass
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import ORDER, build_mesh, conforming_disk
    print(f'ESTIMATE datasheet: CPU eigen on a 14,892-DOF disk x 2 masses, ~2 min, < 3 GB RAM; free RAM {_free_gb():.1f} GB', flush=True)
    pm, log = pzt_material('sm412-fitted'); res = dict(material=log)
    for mass in ('consistent', 'lumped'):
        b = S4.disk(2, 3, pm)
        if mass == 'lumped':
            patch = dict(c=(.01, .01), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5); mesh = build_mesh(.02, .0025, .003175, [patch])
            bm = conforming_disk(mesh, patch, DiskGeometry((.01, .01), .0035, .0002, 'top', 1), 'full', 3)
            b['M'] = lumped_mass(bm, pm, ORDER, 3).tocsc()
        CT = S4.free_capacitance(b); fr, cr, Vr = S4.modes(b); fa, ca, Va = S4.modes(b, open_circuit=True)
        strong = cr > .05*cr.max(); i = int(np.flatnonzero(strong)[0])
        mac = [abs(Va[:, j]@(b['M']@Vr[:, i]))**2/((Va[:, j]@(b['M']@Va[:, j]))*(Vr[:, i]@(b['M']@Vr[:, i]))) for j in range(Va.shape[1])]
        j = int(np.argmax(mac))
        res[mass] = dict(free_capacitance_nf=CT*1e9, radial_resonance_khz=float(fr[i]/1e3), radial_antiresonance_khz=float(fa[j]/1e3),
                         k_eff=float(math.sqrt(max(0., 1-(fr[i]/fa[j])**2))))
        print(mass, res[mass], flush=True)
    res['kp_note'] = 'kp = sqrt(2 d31^2 / ((s11 + s12) eps33T)) is a material constant (no mass, no FE): unchanged by every option'
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'datasheet.json').write_text(json.dumps(res, indent=1, default=str))

# ---------------------------------------------------------------------------------------------------------- analysis
LIM = dict(arrival_periods=.05, phase_delay_periods=.05, energy_ratio=.01, windowed=.02, drift=1e-6, reciprocity=1e-6, causal=1e-6, d4=1e-6,
           bond_ratio_change=3e-3)
# limits fixed before any Step 3 result: Phase 3 / Step 1 (arrival and phase delay < 0.05 periods), Step 2 (|E_r/E_i - 1| < 1%),
# Step 1b (windowed < 2%), Step 5 (drift, reciprocity < 1e-6), causality / D4 1e-6, bond effect "unchanged" = within the
# Step 2 envelope limit (0.3%); repeatability bitwise.


def _c_l():
    from traxis.material_config import plate_material
    hm, _ = plate_material(); E, nu, rho = hm.young_pa, hm.poisson, hm.density_kg_m3
    return math.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))


def _csv(fc, mode, col):
    import csv
    from traxis.mesh_pass_metrics import REFERENCE_CSV
    with open(REFERENCE_CSV, newline='') as f:
        for r in csv.DictReader(f):
            if int(float(r['frequency_hz'])) == int(fc) and r['mode'] == mode: return float(r[col])


def _strip_ch(rec, i, mode):
    top, bot = rec[:, 0, 2*i], rec[:, 0, 2*i+1]; return (top+bot)/2 if mode == 'S0' else (top-bot)/2


def check_strip():
    from examples import q5_step2_free_edge as S2
    from examples.q5_phase3_analyze import propagate
    from traxis.mesh_pass_metrics import band_limit, e1_arrival
    from traxis.record_time import burst_response
    out = dict(dispersion={}, free_edge={})
    for cfg in ('ref', 'best'):
        rows = []; erows = []
        for mode in ('S0', 'A0'):
            R = dict(np.load(OUT/f'strip-{cfg}-R-{mode}.npz')); F = dict(np.load(OUT/f'strip-{cfg}-F-{mode}.npz')); dt = float(R['dt'])
            i2, i35 = OBS.index(.20), OBS.index(.35)
            for fc in FREQS6:
                t, y2 = burst_response(dt*_strip_ch(R['rec'], i2, mode), dt, fc); _, y35 = burst_response(dt*_strip_ch(R['rec'], i35, mode), dt, fc)
                a2, a35 = e1_arrival(t, y2, fc), e1_arrival(t, y35, fc); ref = e1_arrival(t, propagate(t, y2, fc, mode, .15), fc, prefiltered=True)
                err = None if a35 is None or ref is None else (a35['time_s']-ref['time_s'])*fc
                cg = None if a2 is None or a35 is None else .15/(a35['time_s']-a2['time_s'])
                b2, b35 = band_limit(t, y2, fc), band_limit(t, y35, fc); N = len(t)*4; fr = np.fft.rfftfreq(N, dt); k = int(np.argmin(abs(fr-fc)))
                ph = -np.angle(np.fft.rfft(b35, N)[k]/np.fft.rfft(b2, N)[k]); kx = 2*np.pi*fc/_csv(fc, mode, 'phase_speed_m_s')*.15
                nwrap = round((kx-ph)/(2*np.pi)); kmeas = (ph+2*np.pi*nwrap)/.15; cp_ = 2*np.pi*fr[k]/kmeas
                cg_a, cp_a = _csv(fc, mode, 'group_speed_m_s'), _csv(fc, mode, 'phase_speed_m_s')
                rows.append(dict(mode=mode, frequency_hz=fc, arrival_error_periods=err, group_velocity_m_s=cg, group_velocity_rel_error=None if cg is None else cg/cg_a-1,
                                 phase_velocity_m_s=cp_, phase_velocity_rel_error=cp_/cp_a-1,
                                 phase_delay_error_periods=.15*fr[k]*(1/cp_-1/cp_a), pass_=bool(err is not None and abs(err) < LIM['arrival_periods']
                                                                                           and abs(.15*fr[k]*(1/cp_-1/cp_a)) < LIM['phase_delay_periods'])))
                for x in OBS:
                    j = OBS.index(x); inc = _strip_ch(R['rec'], j, mode); rfl = _strip_ch(F['rec'], j, mode)-inc
                    # v2 (judged): Step 2's own burst convolution (examples.q5_step2_free_edge.conv: 5-cycle Hann, no end taper),
                    # i.e. the check exactly as defined. v1 (kept, not judged): traxis.record_time.burst_response, whose 5 us end
                    # taper acts on the S0 rigid-body drift that is still large at the record end (Step 2, section 7.1), so it
                    # weights incident and reflected differently (up to 2.7% at S0 50 kHz, identical for ref and best).
                    ib, rb = S2.conv(inc, dt, fc), S2.conv(rfl, dt, fc); e = float(np.sum(rb**2)/np.sum(ib**2))
                    _, ib1 = burst_response(inc, dt, fc); _, rb1 = burst_response(rfl, dt, fc); e1 = float(np.sum(rb1**2)/np.sum(ib1**2))
                    erows.append(dict(mode=mode, x_mm=x*1e3, frequency_hz=fc, energy_ratio=e, energy_ratio_v1_end_taper=e1, pass_=abs(e-1) < LIM['energy_ratio']))
        out['dispersion'][cfg] = rows; out['free_edge'][cfg] = erows
    return out


def check_recess():
    from examples import q5_recess_large as RL
    from examples import q5_recess_patch as Q
    Q.DOCS = DOCS/'recess-large-best'; RL.stage_analyze(OUT/'recess-best')
    def summ(p):
        r = json.loads(Path(p).read_text()); allr = [x for x in r['scattered_windowed'] if x['frequency_hz'] >= 150e3]
        rows = [x for x in allr if x['envelope_relative'] is not None]          # windowed metric applicable
        return dict(rows=len(allr), applicable=len(rows), passed=sum(bool(x['windowed_pass']) for x in rows),
                    max_envelope=max(x['envelope_relative'] for x in rows), max_phase_periods=max(abs(x['phase_periods']) for x in rows),
                    arrival_pass=sum(bool(x['arrival_pass']) for x in allr), max_arrival_periods=max(abs(x['arrival_difference_periods'] or 0.) for x in allr))
    return dict(reference_stored=summ('docs/research-results/q5-recess-large/results.json'), best=summ(DOCS/'recess-large-best'/'results.json'))


def check_energy():
    out = {}
    for tag in ('energy-ref', 'energy-best'):
        d = dict(np.load(OUT/f'{tag}.npz')); e = d['energy'][1:]; dt = float(d['dt']); meta = json.loads(str(d['meta']))
        k110 = int(110e-6/dt/10); out[tag] = dict(record_us=meta['steps']*dt*1e6, samples=len(e), max_rel_drift=float(abs(e-e[0]).max()/e[0]),
                                                 max_rel_drift_first_110us=float(abs(e[:k110]-e[0]).max()/e[0]), pass_=bool(abs(e-e[0]).max()/e[0] < LIM['drift']))
    return out


def check_recip():
    from traxis.record_time import burst_response
    out = {}
    for tag in ('recip-ref', 'recip-best', 'recip-best-fp64', 'recip-best-cd'):
        if not (OUT/f'{tag}.npz').exists(): continue
        d = dict(np.load(OUT/f'{tag}.npz')); dt = float(d['dt']); cap = json.loads(str(d['meta']))['capacitance_f']
        ab, ba = d['volt_ab'][:, 0]*cap[1], d['volt_ba'][:, 0]*cap[0]; rows = []
        for fc in T2.S5.FREQS:
            _, A = burst_response(ab, dt, fc); _, B = burst_response(ba, dt, fc); rows.append(dict(frequency_hz=fc, max_rel=float(abs(A-B).max()/abs(A).max())))
        w = max(r['max_rel'] for r in rows); out[tag] = dict(worst=w, rows=rows, pass_=w < LIM['reciprocity'])
    return out


def _layout_pairs():
    return dict(ref=(T2._src('C-D', 'ref'), T2._src('C-H', 'ref')), best=(T2._src('C-D', 'ig-me4x2'), T2._src('C-H', 'ig-me4x2')),
                best_without_e2=(T2._src('C-D', 'ig'), T2._src('C-H', 'ig')))


def _probe_geometry():
    """(probe channel name -> (x, y)) for the layout channels; receiver voltage at PZT B."""
    g = {f'{m} {nm}': xy for nm, xy in S5.PROBES.items() for m in ('S0', 'A0')}; g['receiver voltage'] = (S5.XB, 0.); return g


def check_causal_d4():
    from traxis.record_time import burst_response
    cl = _c_l(); geo = _probe_geometry(); A = np.array([S5.XA, 0.]); RA = .0035; Rc = np.array([S5.XR, 0.]); out = {}
    for cfg, (D, H) in _layout_pairs().items():
        CD, CH = S5.channels(D), S5.channels(H); dt = D['dt']; caus, d4 = [], []
        for q in CH:
            p = np.array(geo[q]); rr = RA if q == 'receiver voltage' else 0.
            tP = max(np.linalg.norm(p-A)-RA-rr, 0.)/cl
            tE = (max(np.linalg.norm(Rc-A)-RA-S5.RR, 0.)+max(np.linalg.norm(p-Rc)-S5.RR-rr, 0.))/cl
            for fc in T2.S5.FREQS:
                t, yh = burst_response(CH[q], dt, fc); _, yd = burst_response(CD[q], dt, fc); pk = abs(yh).max()
                caus.append(dict(quantity=q, frequency_hz=fc, t_bulkP_s=tP, value=float(abs(yh[t < tP]).max()/pk) if (t < tP).any() else 0.))
                d4.append(dict(quantity=q, frequency_hz=fc, t_first_defect_s=tE, value=float(abs((yd-yh)[t < tE]).max()/pk)))
        out[cfg] = dict(causality=dict(worst=max(caus, key=lambda r: r['value']), pass_=all(r['value'] < LIM['causal'] for r in caus), rows=caus),
                        d_minus_h_floor=dict(worst=max(d4, key=lambda r: r['value']), pass_=all(r['value'] < LIM['d4'] for r in d4), rows=d4))
    return out


def check_bond():
    from traxis.mesh_pass_metrics import padded_analytic
    from traxis.record_time import burst_response
    out = {}
    for cfg, salol in (('ref', T2._src('C-D', 'ref')), ('best', T2._src('C-D', 'ig-me4x2'))):
        d = dict(np.load(OUT/f'bond-{cfg}.npz')); dt = float(d['dt']); rows = []
        for fc in T2.S5.FREQS:
            _, b = burst_response(salol['volt'][:, 0], dt, fc); _, p = burst_response(d['volt'][:, 0], dt, fc)
            rows.append(dict(frequency_hz=fc, envelope_ratio=float(abs(padded_analytic(b)).max()/abs(padded_analytic(p)).max())))
        out[cfg] = rows
    ch = [abs(b['envelope_ratio']/a['envelope_ratio']-1) for a, b in zip(out['ref'], out['best'])]
    out['max_relative_change'] = max(ch); out['pass_'] = max(ch) < LIM['bond_ratio_change']
    return out


def analyze():
    res = dict(limits=LIM, best=BEST)
    for nm, fn in (('strip', check_strip), ('recess', check_recess), ('energy', check_energy), ('reciprocity', check_recip),
                   ('causality_d4', check_causal_d4), ('bond', check_bond)):
        try: res[nm] = fn(); print(nm, 'ok', flush=True)
        except FileNotFoundError as e: res[nm] = dict(missing=str(e)); print(nm, 'MISSING', e, flush=True)
    if (OUT/'datasheet.json').exists(): res['datasheet'] = json.loads((OUT/'datasheet.json').read_text())
    res['repeatability'] = dict(best=T2._exact(T2._src('C-D', 'ig-me4x2'), T2._src('C-D', 'ig-me4x2-rep')),
                                best_without_e2=T2._exact(T2._src('C-D', 'ig'), T2._src('C-D', 'ig-rep')))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'physics.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'strip': strip(a[1], a[2], a[3])
    elif a[0] == 'recess': recess(a[1], a[2], a[3], a[4])
    elif a[0] in ('energy', 'recip', 'bond'): coupled(a[0], a[1], *(a[2:3]))
    elif a[0] == 'datasheet': datasheet()
    elif a[0] == 'analyze': analyze()
    else: raise SystemExit(__doc__)
