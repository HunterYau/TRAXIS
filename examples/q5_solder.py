"""Part D3: solder blob on a PZT (5 / 20 / 50 mg), centred and 2.5 mm off centre, sending and receiving (registration in
docs/dsm-stage6-ray-walls-protocol.md, Part D). NEW module; rim_patch / sparse_pzt / q5_step4_bond are unchanged (the
half-plate mesh and host builders below are copies of rim_patch.build_mesh / host_system for a rectangle with one symmetry
plane).

Solder model: a rigid-free point mass (no stiffness, no rotary inertia), a hemisphere of 8.4 g/cm^3 on the top electrode:
its mass is spread over the top-face body nodes inside the footprint radius r = (3 m / (2 pi rho))^(1/3), weighted by the
nodes' GLL face areas, added to all three translational DOFs. In a symmetric model the modelled share of the mass is used
(quarter body, centred: m / 4; half body, on the symmetry line: m / 2).

Runs (GPU, SM412 'sm412-fitted', nominal T30 bond, 1 V impulse, Step 4 dt and 27,678 steps):
  * half plate x in [0, 0.2], y in [0, 0.1] m (symmetry y = 0), PZT at (0.1, 0), absorbing frame beyond 50 mm; ring probes
    at r = 25 mm, theta = 0, 30, ..., 180 deg, top and bottom: SEND cases base, c5, c20, c50 (centred), o5, o20, o50 (at
    +2.5 mm on x, towards theta = 0)
  * Step 4 quarter slab (C2): q-send20 (20 mg on the actuator), q-recv20 (20 mg on the open-circuit receiver); baseline =
    q5_effects_sm412 SM412-T30: checks the receiving rule below.
Receiving: by reciprocity the short-circuit charge received from direction theta equals the voltage-driven sending field
towards theta, so the receiving gain is the sending gain times a direction-independent factor C_eff,0(f) / C_eff,s(f) (in-situ
admittances of the PZT without / with solder). Checked against q-recv20.
  python -m examples.q5_solder run [names]    (GPU >= 3 GB free required)
  python -m examples.q5_solder analyze
"""
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples import q5_step4_bond as B

OUT = Path('outputs/q5-solder'); DOCS = Path('docs/research-results/q5-solder')
LX, LY, XC, H, TH, INT, W = .2, .1, .1, .0025, .003175, .05, .05
RING = .025; ANG = np.radians([0, 30, 60, 90, 120, 150, 180]); RHO_S = 8400.; OFF = .0025
PATCH = dict(c=(XC, 0.), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5)
HALF = {'base': 0., 'c5': 5e-6, 'c20': 20e-6, 'c50': 50e-6, 'o5': 5e-6, 'o20': 20e-6, 'o50': 50e-6}
QUARTER = {'q-send20': ('send', 20e-6), 'q-recv20': ('recv', 20e-6)}


def footprint_radius(m): return (3*m/(2*math.pi*RHO_S))**(1/3)


def build_mesh_rect(Lx, Ly, h, thickness, patches, z_layers=2):
    """rim_patch.build_mesh for the rectangle [0, Lx] x [0, Ly] (copy; the square original is unchanged)."""
    from scipy.spatial import cKDTree
    from traxis.rim_patch import _gll, patch_quads
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); nx, ny = int(round(Lx/h)), int(round(Ly/h))
    quads = []; boxes = []
    for p in patches:
        s = int(round(2*p['P']/h)); boxes.append((np.asarray(p['c'])-p['P'], np.asarray(p['c'])+p['P']))
        for q in patch_quads(p['c'], p['R'], p['P'], s, p['n_in'], p['n_out'], p.get('grade', 1.)):
            m = q.mean(axis=0)
            if m[0] > 0 and m[1] > 0 and m[0] < Lx and m[1] < Ly: quads.append(q)
    for i in range(nx):
        for j in range(ny):
            m = np.array([(i+.5)*h, (j+.5)*h])
            if any(np.all(m > lo) and np.all(m < hi) for lo, hi in boxes): continue
            quads.append(np.c_[i*h+h*U, j*h+h*V])
    ze = np.linspace(0, thickness, z_layers+1); X = []
    for q in quads:
        for k in range(z_layers):
            z = ze[k]+(ze[k+1]-ze[k])*g
            X.append(np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))])
    X = np.array(X); key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64)
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes: mesh not conforming')
    return SimpleNamespace(points=points, elements=elements, X=X, L=Lx, h=h, thickness=thickness, patches=list(patches))


def host_system_half(mesh, material, device_id=0, power_iterations=150):
    """rim_patch.host_system with only the y = 0 symmetry plane (u_y = 0); copy, the original is unchanged."""
    import cupy as cp
    from traxis.gpu_mapped_tensor import MappedTensorStorage
    from traxis.rim_patch import ORDER, geometry
    inv, vol, detmin = geometry(mesh); ns = len(mesh.points); ne = len(mesh.elements)
    mass = np.zeros(ns); np.add.at(mass, mesh.elements, material.density_kg_m3*vol); mass3 = np.tile(mass, 3)
    sysns = SimpleNamespace(mesh=SimpleNamespace(order=ORDER, element_nodes=mesh.elements), inverse_jacobians=inv,
                            volume_weights_m3=vol, material=material)
    screen = dict(scalar_dofs=ns, elements=ne, local_scalar_dofs=(ORDER+1)**3, kernel_threads=256)
    st = MappedTensorStorage(cp, sysns, screen, device_id, None)
    p = mesh.points; fixed = np.zeros(3*ns, bool); fixed[ns+np.flatnonzero(abs(p[:, 1]) < 1e-12)] = True
    free = cp.asarray(~fixed); s = cp.asarray(1/np.sqrt(mass3)); v = cp.asarray(np.random.default_rng(0).random(3*ns)-.5)*free
    w = cp.empty(3*ns); lam = 0.
    for _ in range(power_iterations):
        st._launch(s*v, w, 1.); w *= s*free; lam = float(cp.sqrt((w*w).sum())/cp.sqrt((v*v).sum())); v = w/cp.sqrt((w*w).sum())
    dt = 2/math.sqrt(1.02*lam); dev = (ne*(ORDER+1)**3*84+12*3*ns*8)/2**20
    base = SimpleNamespace(stiffness=SimpleNamespace(storage=st), mass_diagonal=mass3, stable_dt_s=dt,
                           screen=dict(device_storage_screen_mib=dev, max_device_mib=6000, vector_dofs=3*ns), layout=None, device=None)
    return base, fixed, dict(scalar_nodes=ns, vector_dofs=3*ns, elements=ne, min_gll_det=detmin, host_dt_s=dt, mass_kg=float(mass.sum()))


def add_solder(body, mesh, patch, geometry, quadrant, m_model, xy_rel, radius, z_order=3):
    """Add m_model (the modelled share) to the top-face nodes within `radius` of centre + xy_rel (body DOF order as
    sparse_pzt.build_body: kept = not symmetry-fixed). Returns a report."""
    from scipy import sparse
    from traxis.conforming_bond import face_areas
    from traxis.rim_patch import conforming_disk
    bm = conforming_disk(mesh, patch, geometry, quadrant, z_order); n = len(bm.points_m); T = geometry.thickness_m
    zl = bm.points_m[:, 2]; lower = np.flatnonzero(abs(zl) < 1e-9*T); upper = np.flatnonzero(abs(zl-T) < 1e-9*T)
    xyz = bm.points_m.copy(); xyz[:, :2] += geometry.center_xy_m
    bfix = np.zeros(3*n, bool)
    if quadrant != 'full':
        bfix[n+np.flatnonzero(abs(xyz[:, 1]) < 1e-12)] = True
        if quadrant == 'quarter': bfix[np.flatnonzero(abs(xyz[:, 0]) < 1e-12)] = True
    keep = np.flatnonzero(~bfix)
    areas = face_areas(bm); A = {tuple(np.round(bm.points_m[i, :2]*1e9).astype(np.int64)): areas[i] for i in lower}
    ua = np.array([A[tuple(np.round(bm.points_m[i, :2]*1e9).astype(np.int64))] for i in upper])
    d = np.linalg.norm(bm.points_m[upper, :2]-np.asarray(xy_rel, float), axis=1); inside = d <= radius
    if not inside.any(): inside = d <= d.min()*(1+1e-9)
    sel = upper[inside]; w = ua[inside]/ua[inside].sum(); dm = np.zeros(body.M.shape[0]); pos = {int(x): k for k, x in enumerate(keep)}
    for node, wn in zip(sel, w):
        for c in range(3):
            k = pos.get(c*n+int(node))
            if k is not None: dm[k] += m_model*wn
    body.M = (body.M+sparse.diags(dm)).tocsr()
    rep = dict(mass_model_kg=m_model, radius_m=radius, xy_rel_m=list(map(float, xy_rel)), nodes=int(len(sel)),
               added_per_direction_kg=[float(dm[[pos[c*n+int(x)] for x in sel if c*n+int(x) in pos]].sum()) for c in range(3)])
    body.report['solder'] = rep
    return rep


def build_half(case):
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    m = HALF[case]; mesh = build_mesh_rect(LX, LY, H, TH, [PATCH]); hm, _ = plate_material(); pm, _ = pzt_material('sm412-fitted')
    base, fixed, info = host_system_half(mesh, hm); geo = DiskGeometry((XC, 0.), .0035, .0002, 'top', 1)
    bond = load_bond(reference_frequency_hz=B.F_REF, log=None, **B.T30)
    body = build_body(mesh, PATCH, geo, 'half', pm, z_order=3, electrical='voltage', fixed=fixed, first_dof=3*len(mesh.points), bond=bond)
    rep = None
    if m > 0: rep = add_solder(body, mesh, PATCH, geo, 'half', m/2, (OFF if case.startswith('o') else 0., 0.), footprint_radius(m))
    p = mesh.points; dmax = np.maximum(abs(p[:, 0]-XC), p[:, 1]); eta = np.tile(9*5400*4/W*np.clip((dmax-INT)/W, 0, 1)**3, 3)
    probes = []
    for z in (TH, 0.):
        for a in ANG:
            tgt = np.array([XC+RING*math.cos(a), RING*math.sin(a), z]); probes.append(int(np.argmin(np.linalg.norm(p-tgt, axis=1))))
    probes = np.array(probes)
    slab = SparseCoupledSlab(base, fixed, [body], eta, iterations=(50, 64))
    return slab, probes, info, [body], rep, p[probes]


def build_quarter(case):
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import build_mesh, host_system
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    Q = B.Q; who, m = QUARTER[case]; cfg = Q.CONFIGS['C2']; mesh = build_mesh(Q.L, cfg['h'], Q.TH, cfg['patches'])
    hm, _ = plate_material(); pm, _ = pzt_material('sm412-fitted'); base, fixed, info = host_system(mesh, hm)
    first = 3*len(mesh.points); bodies = []; geos = []
    for (g, quad, patch), e in zip(((DiskGeometry((0., 0.), .0035, .0002, 'top', 1), 'quarter', cfg['patches'][0]),
                                    (DiskGeometry((Q.RX, 0.), .0035, .0002, 'top', 1), 'half', cfg['patches'][1])), ('voltage', 'open')):
        bond = load_bond(reference_frequency_hz=B.F_REF, log=None, **B.T30)
        b = build_body(mesh, patch, g, quad, pm, z_order=3, electrical=e, fixed=fixed, first_dof=first, bond=bond); bodies.append(b); geos.append((g, quad, patch)); first = b.next_dof
    j = 0 if who == 'send' else 1; g, quad, patch = geos[j]
    rep = add_solder(bodies[j], mesh, patch, g, quad, m/(4 if quad == 'quarter' else 2), (0., 0.), footprint_radius(m))
    p = mesh.points; eta = np.tile(9*5400*4/Q.W*np.clip((np.maximum(p[:, 0], p[:, 1])-Q.INT)/Q.W, 0, 1)**3, 3)
    probes = np.array([int(np.argmin(np.linalg.norm(p-[0., r, z], axis=1))) for z in (Q.TH, 0.) for r in Q.PROBE_R])
    slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    return slab, probes, info, bodies, rep, p[probes]


def gpu_free_gb():
    import subprocess
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])/1024


def run_case(name):
    import gc
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.time_step import coupled_step
    path = OUT/f'{name}.npz'
    if path.exists(): print('SKIP', name, flush=True); return
    free = gpu_free_gb()
    if free < 3.: raise SystemExit(f'GPU free {free:.1f} GB < 3 GB: not starting {name}')
    with PeakMonitor() as mon:
        slab, probes, info, bodies, rep, ppos = (build_half if name in HALF else build_quarter)(name)
        sdt = slab.stable_dt(200)
        if B.DT > .95*sdt: raise RuntimeError(f'{name}: dt above 0.95 x stable')
        coupled_step(slab, B.DT, policy='raise')
        imp = np.zeros(B.STEPS); imp[0] = 1.
        kw = dict(probes=probes, receivers=(0,) if name in HALF else (1, 0), residual_check_every=1000, log=lambda s: None)
        print(f'{name}: {info["vector_dofs"]:,} host + {slab.group.N:,} body DOFs, GPU free {free:.1f} GB, solder {rep}', flush=True)
        t0 = time.perf_counter(); r = slab.run(B.DT, imp, B.STEPS, **kw); wall = time.perf_counter()-t0
        resid = max(max(x['potential'], x['mass']) for x in slab.residual_log)
        meta = dict(name=name, host_dofs=info['vector_dofs'], body_dofs=int(slab.group.N), stable_dt_s=sdt, dt_s=B.DT, steps=B.STEPS, wall_s=wall,
                    max_cg_residual=resid, capacitance_f=[float(c) for c in slab.group.cap], solder=rep, probe_xyz=ppos.tolist(),
                    bodies=[b.report for b in bodies])
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta.update(mon.peaks())
    if name in HALF: np.savez(path, disp=r.disp, volt_act=r.volt[:, 0], dt=B.DT, meta=json.dumps(meta, default=str))
    else: np.savez(path, disp=r.disp, volt=r.volt[:, :1], volt_act=r.volt[:, 1], dt=B.DT, meta=json.dumps(meta, default=str))
    print('DONE', name, f'{wall:.0f} s, residual {resid:.1e}, device {meta.get("peak_device_used_bytes", 0)/1e9:.2f} GB', flush=True)


def run(names=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for nm in (names or list(HALF)+list(QUARTER)): run_case(nm)


# ------------------------------------------------------------------------------------------------------------ analysis
FC = (100e3, 150e3, 200e3, 250e3, 300e3)


def _modes(rec):
    """S0: radial in-plane displacement, A0: u_z, both averaged over top and bottom (mode separation by symmetry)."""
    d = rec['disp']; k = len(ANG); S0 = np.zeros((len(d), k)); A0 = np.zeros((len(d), k))
    for i, a in enumerate(ANG):
        ur = lambda j: d[:, 0, j]*math.cos(a)+d[:, 1, j]*math.sin(a)
        S0[:, i] = (ur(i)+ur(k+i))/2; A0[:, i] = (d[:, 2, i]+d[:, 2, k+i])/2
    return dict(S0=S0, A0=A0)


def _cap_eff(rec, nf):
    from traxis import electrical_loading as E
    q = E.charge_response(rec['volt_act'], json.loads(str(rec['meta']))['capacitance_f'][0])*E.end_taper(len(rec['volt_act']), B.DT)
    f, Y = E.admittance(q, B.DT, 1., nf); return f, Y/(1j*2*np.pi*np.where(f == 0, 1, f))


def analyze():
    from scipy.signal import fftconvolve
    from examples.q5_phase3_strip import burst
    from traxis.electrical_loading import end_taper
    from traxis.mesh_pass_metrics import windowed_errors
    R = {n: dict(np.load(OUT/f'{n}.npz')) for n in list(HALF)+list(QUARTER) if (OUT/f'{n}.npz').exists()}
    n = B.STEPS; nf = 4*n; tap = end_taper(n, B.DT); f = np.fft.rfftfreq(nf, B.DT); res = dict(cases={})
    base = _modes(R['base']); Fb = {m: np.fft.rfft(v*tap[:, None], nf, axis=0) for m, v in base.items()}
    _, C0 = _cap_eff(R['base'], nf)
    for case in [c for c in HALF if c != 'base' and c in R]:
        md = _modes(R[case]); _, Cs = _cap_eff(R[case], nf); out = {}
        for m in ('S0', 'A0'):
            Fs = np.fft.rfft(md[m]*tap[:, None], nf, axis=0); Hb = Fb[m]
            g = (Fs*Hb.conj()).sum(1)/np.maximum((abs(Hb)**2).sum(1), 1e-300)          # one complex gain per frequency (LS over directions)
            rows = {}
            for fc in FC:
                N = n+int(np.ceil(5/fc/B.DT)); t = np.arange(N)*B.DT; b = burst(t, fc)
                worst = 0.; per = []
                for i in range(len(ANG)):
                    ys = fftconvolve(md[m][:, i]*tap, b)[:N]
                    yp = fftconvolve(np.fft.irfft(Hb[:, i]*g, nf)[:n], b)[:N]
                    e = windowed_errors(t, yp, ys, t[-1], fc); per.append(float(e['envelope_relative'])); worst = max(worst, per[-1])
                j = int(np.argmin(abs(f-fc)))
                rows[f'{fc/1e3:.0f}kHz'] = dict(gain_abs=float(abs(g[j])), gain_deg=float(np.degrees(np.angle(g[j]))),
                                                worst_direction_envelope_error=worst, per_direction=per,
                                                direction_spread_abs=float(np.ptp(abs(Fs[j]/Hb[j]))), direction_spread_deg=float(np.degrees(np.ptp(np.unwrap(np.angle(Fs[j]/Hb[j]))))),
                                                receive_factor_C0_over_Cs=[float(abs(C0[j]/Cs[j])), float(np.degrees(np.angle(C0[j]/Cs[j])))])
            out[m] = rows
        res['cases'][case] = out
        print(case, {m: {k: f"|g| {v['gain_abs']:.3f} {v['gain_deg']:.1f} deg, dir err {100*v['worst_direction_envelope_error']:.2f}%" for k, v in out[m].items()} for m in out}, flush=True)
    # receiving rule check on the quarter slab: open-circuit receive gain vs send gain x C0 / Cs
    from examples import q5_effects_sm412 as EF
    p0 = EF.OUT/'SM412-T30.npz'
    if p0.exists() and all(k in R for k in QUARTER):
        b0 = dict(np.load(p0)); V0 = np.fft.rfft(b0['volt'][:, 0]*tap, nf); Vs = np.fft.rfft(R['q-send20']['volt'][:, 0]*tap, nf)
        Vr = np.fft.rfft(R['q-recv20']['volt'][:, 0]*tap, nf); gs = Vs/V0; gr = Vr/V0
        _, Cq0 = _cap_eff(dict(volt_act=b0['volt_act'], meta=b0['meta']), nf); _, Cqs = _cap_eff(R['q-send20'], nf)
        chk = {}
        for fc in FC:
            j = int(np.argmin(abs(f-fc))); pred = gs[j]*Cq0[j]/Cqs[j]
            chk[f'{fc/1e3:.0f}kHz'] = dict(send=[float(abs(gs[j])), float(np.degrees(np.angle(gs[j])))], recv=[float(abs(gr[j])), float(np.degrees(np.angle(gr[j])))],
                                           recv_predicted=[float(abs(pred)), float(np.degrees(np.angle(pred)))], rel_err=float(abs(gr[j]-pred)/abs(gr[j])))
        res['receiving_rule_check'] = chk; print('receiving rule', {k: f"{100*v['rel_err']:.2f}%" for k, v in chk.items()}, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'solder.json').write_text(json.dumps(res, indent=1)); return res


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2].split(',') if len(sys.argv) > 2 else None)
    else: analyze()
