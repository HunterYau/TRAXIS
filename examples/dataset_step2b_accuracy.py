"""Dataset step 2b, check (b) accuracy investigation and re-run (protocol amendment 1, section 2).

python -m examples.dataset_step2b_accuracy s1 [workers]           # synthesis validation vs time-stepped records
python -m examples.dataset_step2b_accuracy incident VARIANT [w]    # round model, healthy, orders to the rule (A0..A3)
python -m examples.dataset_step2b_accuracy reduced R0|R1|R2        # 3D reduced healthy slab runs
python -m examples.dataset_step2b_accuracy exact                   # exact Lamb theory at the receivers
python -m examples.dataset_step2b_accuracy decide                  # comparisons + decision
python -m examples.dataset_step2b_accuracy rerun [workers]         # check (b) with the refined round model (A3)
"""
import gc
import json
import math
import sys
import time

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT, T_PLATE, band, jdump, ram_guard
from examples.dataset_step2_crosscheck import (AXI_LAYER_START, DEPTH, ENV_LIMIT, FREQS, H, PHASE_LIMIT, R_REC, RECEIVERS,
                                               SRC_R, WIN_END, XC)
from examples.q5_phase3_strip import burst
from traxis import axisym_fd as fd, axisym_harmonic as ax

ACC = OUT/'acc'; VARIANTS = dict(A0=(False, False), A1=(True, False), A2=(False, True), A3=(True, True))
RULE_TOL, RULE_EXTRA = 1e-4, 3


def axi_mesh_variant(refine_r, refine_z):
    hp = H/2 if refine_r else H
    re = np.r_[ax.segment_edges([0., R_REC, .036, .044, AXI_LAYER_START], hp), ax.segment_edges([AXI_LAYER_START, AXI_LAYER_START+.54], H)[1:]]
    ze = [0., DEPTH/2, DEPTH, (DEPTH+T_PLATE)/2, T_PLATE] if refine_z else [0., DEPTH, T_PLATE]
    return ax.build(re, ze, recess=(R_REC, DEPTH), layer_start=AXI_LAYER_START)


def spec(variant):
    return ('examples.dataset_step2b_accuracy:axi_mesh_variant', VARIANTS[variant])


def base_meta():
    m = json.loads((OUT/'b3d_healthy.json').read_text()); return m['dt_s'], m['steps'], m['probes']


def point_loads():
    """The 3D source's nodal forces (half model), x and y entries of the same node merged."""
    src = np.load(OUT/'b3d_source.npz'); P = src['xyz']; F = np.zeros((len(P), 3)); F[np.arange(len(P)), src['comp']] = src['w']
    key = np.round(P*1e10).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Fm = np.zeros((len(first), 3)); np.add.at(Fm, inv.ravel(), F); return P[first], Fm


def axi_load(mesh, n, Pm, Fm):
    out = ax.project_point_forces(mesh, Pm, Fm, n, centre=(XC, 0.), factor=2.)
    if n == 0: out[1::3] = 0.          # n = 0 torsion: cancelled exactly by the mirror half
    return out


def receivers(probes):
    names = list(RECEIVERS)
    rz = [(math.hypot(probes[k][1][0]-XC, probes[k][1][1]), T_PLATE) for k in names]
    th = [math.atan2(probes[k][1][1], probes[k][1][0]-XC) for k in names]; return names, rz, th


class Model:
    """Round model of one variant: per-order receiver transforms (Cartesian xyz) on the synthesis grid."""

    def __init__(self, variant, pool=None):
        self.variant = variant; self.dt, self.steps, probes = base_meta(); self.nt = self.steps
        self.mesh = axi_mesh_variant(*VARIANTS[variant]); self.names, self.rz, self.th = receivers(probes)
        self.nodes, self.Wr = ax.receiver_operator(self.mesh, self.rz); self.gather = np.array([3*j+c for j in self.nodes for c in range(3)])
        self.syn = fd.Synthesis(self.dt, self.nt); self.Pm, self.Fm = point_loads(); self.pool = pool
        self.dir = ACC/variant; self.dir.mkdir(parents=True, exist_ok=True)
        self.B = {fc: self.syn.burst_spectrum(burst(np.arange(int(5/fc/self.dt)+2)*self.dt, fc)) for fc in FREQS}

    def order(self, n, which):
        path = self.dir/f'{which}_n{n}.npz'; old = None
        if path.exists():
            z = np.load(path); old = z['G']
            if len(old) >= len(self.syn.omegas): return old[:len(self.syn.omegas)]
            # cached on the same grid up to a lower cut-off (amendment 1: 800 kHz): solve only the missing frequencies
            if not np.isclose(float(z['clamp_r']), ax.clamp_radius(self.mesh, n, self.dt) if n >= 2 else 0., rtol=0, atol=1e-15): raise RuntimeError('cache clamp mismatch')
        tick = time.perf_counter(); rc = ax.clamp_radius(self.mesh, n, self.dt) if n >= 2 else 0.
        load = axi_load(self.mesh, n, self.Pm, self.Fm); om = self.syn.omegas[0 if old is None else len(old):]
        G, meta = self.pool.map_omegas(spec(self.variant), n, which == 'defect', rc, self.dt, om, load, self.gather)
        U = np.einsum('qj,mjc->mqc', self.Wr, G.reshape(len(G), len(self.nodes), 3))
        Gx = np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], self.th[q], n), axis=-1) for q in range(len(self.names))], axis=1)
        if old is not None: Gx = np.concatenate([old, Gx])
        fd.atomic_savez(path, G=Gx, clamp_r=rc)
        st = dict(n=n, which=which, n_solved=len(om), swap_peak=fd.Pool.peak_swap, clamp_r=rc, wall_s=time.perf_counter()-tick, max_residual=max(m['residual'] for m in meta),
                  peak_worker_rss=max(m['rss'] for m in meta), task_s=sum(m['wall_s'] for m in meta), tasks=len(meta), retries=sum(m.get('retries', 0) for m in meta))
        with open(self.dir/'log.jsonl', 'a') as fh: fh.write(json.dumps(st)+'\n')
        print(f'  {self.variant} {which} n={n}: {st["wall_s"]:.0f} s wall, {st["task_s"]:.0f} s CPU, residual {st["max_residual"]:.1e}, '
              f'worker RSS {st["peak_worker_rss"]/1e9:.2f} GB', flush=True)
        return Gx

    def processed(self, G, fc):
        """Burst-convolved, v3-band-filtered records (nt, receiver*3) of a receiver transform G (M+1, q, 3)."""
        return band(self.syn.records(G.reshape(len(G), -1), self.B[fc]), self.dt)

    def run_rule(self, which, field):
        """Orders 0, 1, ... until RULE_EXTRA consecutive orders contribute < RULE_TOL of every judged channel of `field`
        ('healthy' = incident, 'scattered' = defect - healthy) on the bursts within the window."""
        t = np.arange(self.nt)*self.dt+self.dt; keep = t <= WIN_END; tot = None; small = 0; n = 0; ratios = {}
        while True:
            Gn = self.order(n, 'healthy') if field == 'healthy' else self.order(n, 'defect')-self.order(n, 'healthy')
            tot = Gn.copy() if tot is None else tot+Gn; ratio = 0.
            for fc in FREQS:
                bt, bs = self.processed(tot, fc)[keep], self.processed(Gn, fc)[keep]
                nt_, ns_ = np.linalg.norm(bt, axis=0).reshape(-1, 3), np.linalg.norm(bs, axis=0).reshape(-1, 3)
                judged = nt_ >= .01*nt_.max(axis=1, keepdims=True); judged &= nt_ > 0
                ratio = max(ratio, float((ns_[judged]/nt_[judged]).max()))
            ratios[n] = ratio; print(f'  {self.variant} {field} order {n}: contribution {ratio:.2e}', flush=True)
            small = small+1 if ratio < RULE_TOL else 0
            if small >= RULE_EXTRA: break
            n += 1
        res = dict(N=n-RULE_EXTRA, orders_run=n+1, contribution=ratios)
        jdump(self.dir/f'rule_{field}.json', res); np.savez(self.dir/f'sum_{field}.npz', G=tot); return res


def pool_from(argv, default=10):
    return fd.Pool(int(argv[0]) if argv else default)


# -------------------------------------------------------------------------------------------------- S1
def s1(argv):
    from traxis.mesh_pass_metrics import compare
    pool = pool_from(argv); m = Model('A0', pool); t = np.arange(m.nt)*m.dt+m.dt; keep = t <= WIN_END; rows = []
    print(f'S1: grid {m.syn.meta()}', flush=True)
    for n in (0, 5, 17):
        td = np.load(OUT/f'b_axi_n{n}.npz')
        for which in ('healthy', 'defect'):
            G = m.order(n, which)
            U = np.einsum('qj,tjc->tqc', m.Wr, td[which])
            u = np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], m.th[q], n), axis=1) for q in range(len(m.names))], axis=1)
            x = u[1:m.nt+1].reshape(m.nt, -1)
            from examples.dataset_step2_axisym import bursts
            for fc in FREQS:
                a = band(np.stack([bursts(x[:, j], m.dt, [fc])[fc] for j in range(x.shape[1])], axis=1), m.dt)
                b = m.processed(G, fc); en = np.linalg.norm(a[keep], axis=0).reshape(-1, 3)
                for q in range(len(m.names)):
                    for c in range(3):
                        j = 3*q+c
                        if en[q, c] < .01*en[q].max() or en[q, c] == 0: continue
                        r = compare(t, b[:, j], a[:, j], fc, WIN_END, arrival=False)
                        rows.append(dict(order=n, which=which, frequency_hz=fc, receiver=m.names[q], component='xyz'[c], envelope_relative=r['envelope_relative'],
                                         phase_periods=r['phase_periods'], max_abs_rel=float(abs(a[keep, j]-b[keep, j]).max()/abs(a[keep, j]).max())))
            w = [r for r in rows if r['order'] == n and r['which'] == which]
            print(f'  S1 n={n} {which}: worst envelope {max(r["envelope_relative"] for r in w):.2e}, phase {max(r["phase_periods"] for r in w):.2e}, '
                  f'max |diff| {max(r["max_abs_rel"] for r in w):.2e}', flush=True)
    out = dict(limits=dict(envelope=1e-4, phase_periods=1e-5), synthesis=m.syn.meta(), rows=rows,
               worst_envelope=max(r['envelope_relative'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows))
    out['passed'] = bool(out['worst_envelope'] <= 1e-4 and out['worst_phase'] <= 1e-5)
    out['version'] = 'v2 (amendment 2: 1200 kHz cut-off, v3 band)'; out['swap_peak_bytes'] = fd.Pool.peak_swap
    jdump(DOCS/'s1_v2_synthesis.json', out); print(f"S1 v2 {'PASS' if out['passed'] else 'FAIL'}: worst envelope {out['worst_envelope']:.2e}, phase {out['worst_phase']:.2e}")
    pool.close(); return out


# -------------------------------------------------------------------------------------------------- incident (A0..A3)
def incident(variant, argv):
    pool = pool_from(argv, 6); m = Model(variant, pool); res = m.run_rule('healthy', 'healthy'); pool.close()
    print(f'{variant} incident: N = {res["N"]} (orders run {res["orders_run"]})'); return res


# -------------------------------------------------------------------------------------------------- 3D reduced slab
RED = dict(Lx=.135, Ly=.060, frame=.025, src=(.035, 0.))
RED_REC = dict(P1=(.1005, 0.), P2=(.075, .0255), P3=(.0555, .0195), P4=(.075, 0.))
RED_VAR = dict(R0=(H, (0., DEPTH, T_PLATE)), R1=(H/2, (0., DEPTH, T_PLATE)),
               R2=(H, (0., DEPTH/2, DEPTH, (DEPTH+T_PLATE)/2, T_PLATE)))


def layered_slab(Lx, Ly, h, z_edges):
    """Healthy uniform Q5 slab (half model y >= 0), any number of flat layers; same namespace as layout_slab.build_mesh."""
    from types import SimpleNamespace
    from scipy.spatial import cKDTree
    from traxis.layout_slab import ORDER, _gll
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); nx, ny = int(round(Lx/h)), int(round(Ly/h))
    if abs(nx*h-Lx) > 1e-12 or abs(ny*h-Ly) > 1e-12: raise ValueError('domain must be a multiple of h')
    quads = np.array([np.c_[i*h+h*U, j*h+h*V] for i in range(nx) for j in range(ny)]); X, layer = [], []
    for q in quads:
        for k in range(len(z_edges)-1):
            lo, hi = z_edges[k], z_edges[k+1]; z = lo+(hi-lo)*g
            X.append(np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))]); layer.append(k)
    X = np.array(X); key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64)
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes')
    return SimpleNamespace(points=points, elements=elements, X=X, h=h, thickness=z_edges[-1], Lx=Lx, Ly=Ly, order=ORDER, layer=np.array(layer),
                           interface_z=DEPTH, recess=None, recess_elements=np.zeros(len(X), bool), patches=[], full_width=False)


def reduced_dt():
    """Stable steps of R0, R1, R2 (host operators); common dt = 0.9 x min."""
    import cupy as cp
    from examples.dataset_step2_crosscheck import material
    from traxis.layout_slab import host_system
    path = ACC/'reduced_dt.json'
    if path.exists(): return json.loads(path.read_text())
    out = {}
    for v, (h, ze) in RED_VAR.items():
        mesh = layered_slab(RED['Lx'], RED['Ly'], h, list(ze)); base, fixed, info = host_system(mesh, material(), defect=False, deterministic=True)
        out[v] = dict(stable_dt_s=base.stable_dt_s, nodes=len(mesh.points)); print(v, out[v], flush=True)
        del base, fixed, mesh; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    out['dt_s'] = .9*min(o['stable_dt_s'] for o in out.values()); jdump(path, out); return out


def reduced(v):
    import cupy as cp
    from examples.dataset_step2_crosscheck import REC_S, material
    from examples.q5_plate8_protocol import dataset_config
    from traxis.layout_slab import frame_eta, host_system
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_force_source import PlateForceSolver, radial_disc_force
    path = ACC/f'red_{v}.npz'
    if path.exists(): print('skip', path); return
    fd.swap_check(f'before reduced {v}'); dtj = reduced_dt(); dt = dtj['dt_s']; h, ze = RED_VAR[v]; steps = math.ceil(REC_S/dt)
    nx, ny = round(RED['Lx']/h), round(RED['Ly']/h); dofs = 3*(5*(len(ze)-1)+1)*(5*nx+1)*(5*ny+1); est = steps*(dofs*.36e-9+.5e-3)
    free = ram_guard(dofs*260+.3e9)
    print(f'ESTIMATE {v}: {dofs/1e6:.2f} M DOFs, dt {dt*1e9:.4f} ns, {steps} steps, ~{est:.0f} s; RAM free {free/1e9:.1f} GB', flush=True)
    if est > 600: raise RuntimeError('projected over the 10 min limit')
    t0 = time.perf_counter(); m = material()
    with PeakMonitor() as mon:
        mesh = layered_slab(RED['Lx'], RED['Ly'], h, list(ze)); base, fixed, info = host_system(mesh, m, defect=False, deterministic=True)
        if dt > base.stable_dt_s: raise RuntimeError('dt above the stable step')
        eta = frame_eta(mesh.points, RED['Lx'], RED['Ly'], RED['frame']); P = mesh.points; probes = []
        for name, (x, y) in RED_REC.items():
            d = np.linalg.norm(P-np.array([x, y, T_PLATE]), axis=1); k = int(np.argmin(d))
            if d[k] > 1e-9: raise RuntimeError(f'{name} is not a node')
            probes.append(k)
        idx, w = radial_disc_force(mesh, base.mass_diagonal, fixed, RED['src'], SRC_R); ns = len(P)
        np.savez(ACC/f'red_{v}_source.npz', xyz=P[idx % ns], comp=idx//ns, w=w)
        solver = PlateForceSolver(dataset_config(), mesh, m, base, fixed, eta, defect=False); del mesh; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=np.array(probes), progress=lambda d, t, e: print(f'  step {d}/{t}, {e:.0f} s', flush=True))
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(variant=v, h=h, z_edges=ze, dt_s=dt, steps=steps, dofs=dofs, **r.metadata, **mon.peaks(), total_s=time.perf_counter()-t0)
    np.savez(path, disp=r.disp, dt=dt); jdump(ACC/f'red_{v}.json', meta)
    print(f"DONE {v}: {r.wall_s:.0f} s, peak RSS {meta.get('peak_rss_bytes', 0)/1e9:.2f} GB, device {meta.get('peak_device_used_bytes', 0)/1e9:.2f} GB", flush=True)


# -------------------------------------------------------------------------------------------------- exact theory
def _exact_one(args):
    w, src, F, rec, centre = args
    from traxis.lamb_exact import Plate
    P = Plate(68.9e9, .33, 2700., T_PLATE); u, d = P.response(w, src, F, rec, centre)
    return u, dict(orders=d['orders'], n_modes=d['n_modes'], worst_I_radius=d['worst_I_radius'], worst_cross=d['worst_cross'])


def exact_set(name, dt, nt, src, F, rec, centre, workers=6, strict=True):
    from concurrent.futures import ProcessPoolExecutor
    path = ACC/f'exact_{name}.npz'
    if path.exists(): return np.load(path)['G']
    syn = fd.Synthesis(dt, nt); t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_exact_one, [(w, src, F, rec, centre) for w in syn.omegas], chunksize=4))
    G = np.array([r[0] for r in res]); d = [r[1] for r in res]
    diag = dict(worst_I_radius=max(x['worst_I_radius'] for x in d), worst_cross=max(x['worst_cross'] for x in d),
                max_orders=max(x['orders'] for x in d), max_modes=max(x['n_modes'] for x in d), wall_s=time.perf_counter()-t0, synthesis=syn.meta())
    np.savez(path, G=G); jdump(ACC/f'exact_{name}.json', diag)
    print(f'exact {name}: {diag}', flush=True)
    diag['per_freq_cross'] = [x['worst_cross'] for x in d]; jdump(ACC/f'exact_{name}.json', diag)
    if strict and (diag['worst_I_radius'] > 1e-8 or diag['worst_cross'] > 1e-8): raise ArithmeticError('exact-theory self-check failed')
    return G


def exact():
    from examples.dataset_step2_crosscheck import XS
    dt, steps, probes = base_meta(); Pm, Fm = point_loads()
    rec = np.array([probes[k][1] for k in RECEIVERS]); exact_set('b', dt, steps, Pm, Fm, rec, (XS, 0.), strict=False)
    for v in RED_VAR:
        if not (ACC/f'red_{v}_source.npz').exists(): continue
        src = np.load(ACC/f'red_{v}_source.npz'); P = src['xyz']; F = np.zeros((len(P), 3)); F[np.arange(len(P)), src['comp']] = src['w']
        key = np.round(P*1e10).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        Fv = np.zeros((len(first), 3)); np.add.at(Fv, inv.ravel(), F); meta = json.loads((ACC/f'red_{v}.json').read_text())
        recv = np.array([[x, y, T_PLATE] for x, y in RED_REC.values()]); exact_set(f'red_{v}', meta['dt_s'], meta['steps'], P[first], Fv, recv, RED['src'], strict=False)


# -------------------------------------------------------------------------------------------------- comparisons + decision
def _proc_time(x, dt, fc):
    from examples.dataset_step2_axisym import bursts
    return band(np.stack([bursts(x[:, j], dt, [fc])[fc] for j in range(x.shape[1])], axis=1), dt)


def _proc_freq(G, dt, nt, fc):
    syn = fd.Synthesis(dt, nt); B = syn.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc))
    return band(syn.records(G.reshape(len(G), -1), B), dt)


def _cmp(test, ref, dt, nt, label):
    """test/ref: dict fc -> processed (nt, 12). Judged on ref energy (>= 1 % of the receiver's largest)."""
    from traxis.mesh_pass_metrics import compare
    t = np.arange(nt)*dt+dt; keep = t <= WIN_END; rows = []
    for fc in FREQS:
        a, b = test[fc], ref[fc]; en = np.linalg.norm(b[keep], axis=0).reshape(-1, 3)
        for q in range(4):
            for c in range(3):
                j = 3*q+c
                if en[q, c] == 0 or en[q, c] < .01*en[q].max(): continue
                r = compare(t, a[:, j], b[:, j], fc, WIN_END, arrival=False)
                rows.append(dict(frequency_hz=fc, receiver=list(RECEIVERS)[q], component='xyz'[c], envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods']))
    out = dict(label=label, rows=rows, worst_envelope=max(r['envelope_relative'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows))
    print(f"  {label}: worst envelope {100*out['worst_envelope']:.4f} %, phase {out['worst_phase']:.5f}", flush=True); return out


def decide():
    dt, nt, _ = base_meta(); P = {}
    h3 = np.load(OUT/'b3d_healthy.npz'); x3 = np.transpose(h3['disp'], (0, 2, 1)).reshape(len(h3['disp']), -1)[:nt]
    P['3D check (b)'] = {fc: _proc_time(x3, dt, fc) for fc in FREQS}
    for v in VARIANTS:
        if (ACC/v/'sum_healthy.npz').exists(): P[v] = {fc: _proc_freq(np.load(ACC/v/'sum_healthy.npz')['G'], dt, nt, fc) for fc in FREQS}
    P['exact b'] = {fc: _proc_freq(np.load(ACC/'exact_b.npz')['G'], dt, nt, fc) for fc in FREQS}
    red = {}
    for v in RED_VAR:
        z = np.load(ACC/f'red_{v}.npz'); d = float(z['dt']); x = np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1); red[v] = (d, len(x))
        P[v] = {fc: _proc_time(x, d, fc) for fc in FREQS}
        if (ACC/f'exact_red_{v}.npz').exists(): P['exact '+v] = {fc: _proc_freq(np.load(ACC/f'exact_red_{v}.npz')['G'], d, len(x), fc) for fc in FREQS}
    res = dict(refinement={}, exact={})
    print('refinement (base vs refined):')
    for a, b in (('R0', 'R1'), ('R0', 'R2')): res['refinement'][f'3D {a} vs {b}'] = _cmp(P[a], P[b], *red[b], f'3D {a} vs {b}')
    for b in ('A1', 'A2', 'A3'):
        if b in P: res['refinement'][f'round A0 vs {b}'] = _cmp(P['A0'], P[b], dt, nt, f'round A0 vs {b}')
    print('vs exact Lamb theory:')
    for a in ('3D check (b)', 'A0', 'A1', 'A2', 'A3'):
        if a in P: res['exact'][f'{a} vs exact'] = _cmp(P[a], P['exact b'], dt, nt, f'{a} vs exact')
    for v in RED_VAR:
        if 'exact '+v in P: res['exact'][f'{v} vs exact'] = _cmp(P[v], P['exact '+v], *red[v], f'{v} vs exact')
    c3 = [r for k, r in res['refinement'].items() if k.startswith('3D')]; cr = [r for k, r in res['refinement'].items() if k.startswith('round')]
    e3, er = max(r['worst_envelope'] for r in c3), max(r['worst_envelope'] for r in cr)
    p3, pr = max(r['worst_phase'] for r in c3), max(r['worst_phase'] for r in cr)
    if abs(e3-er) <= .1*max(e3, er): less = '3D' if p3 > pr else 'round'; basis = 'phase (envelopes tie within 10 %)'
    else: less = '3D' if e3 > er else 'round'; basis = 'envelope'
    res['decision'] = dict(change_3d=dict(envelope=e3, phase=p3), change_round=dict(envelope=er, phase=pr), less_accurate=less, basis=basis)
    jdump(DOCS/'check_b_accuracy.json', res)
    print(f"DECISION: less accurate = {less} ({basis}); 3D change {100*e3:.4f} % / {p3:.5f}, round change {100*er:.4f} % / {pr:.5f}")
    return res


# -------------------------------------------------------------------------------------------------- check (b) re-run (round model refined)
def rerun(argv, variant='A3'):
    from examples.dataset_step2_axisym import bursts
    from traxis.mesh_pass_metrics import compare
    pool = pool_from(argv, 6); m = Model(variant, pool); rule = m.run_rule('defect', 'scattered'); pool.close()
    dt, nt = m.dt, m.nt; N = rule['orders_run']
    Gh = sum(m.order(n, 'healthy') for n in range(N)); Gd = sum(m.order(n, 'defect') for n in range(N))
    h3, d3 = np.load(OUT/'b3d_healthy.npz'), np.load(OUT/'b3d_defect.npz')
    U3 = {k: np.transpose(v['disp'], (0, 2, 1)).reshape(len(v['disp']), -1)[:nt] for k, v in (('healthy', h3), ('defect', d3))}
    t = np.arange(nt)*dt+dt; keep = t <= WIN_END; rows = []; names = list(RECEIVERS)
    for field in ('scattered', 'total', 'incident'):
        x3 = dict(scattered=U3['defect']-U3['healthy'], total=U3['defect'], incident=U3['healthy'])[field]
        Ga = dict(scattered=Gd-Gh, total=Gd, incident=Gh)[field]
        for fc in FREQS:
            b3 = _proc_time(x3, dt, fc); ba = m.processed(Ga, fc); en = np.linalg.norm(b3[keep], axis=0).reshape(4, 3)
            for q, name in enumerate(names):
                for c, comp in enumerate('xyz'):
                    j = 3*q+c
                    if en[q, c] == 0: continue
                    judged = bool(en[q, c] >= .01*en[q].max()); r = compare(t, ba[:, j], b3[:, j], fc, WIN_END, arrival=False)
                    rows.append(dict(field=field, frequency_hz=fc, receiver=name, component=comp, judged=judged, energy_rel=float(en[q, c]/en[q].max()),
                                     envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods'],
                                     pass_=bool(r['envelope_relative'] <= ENV_LIMIT and r['phase_periods'] <= PHASE_LIMIT) if judged else None))
    sc = [r for r in rows if r['field'] == 'scattered' and r['judged']]
    out = dict(variant=variant, limits=dict(envelope=ENV_LIMIT, phase_periods=PHASE_LIMIT), N_x=rule['N'], orders_run=N, rows=rows,
               all_pass=all(r['pass_'] for r in sc), worst_envelope=max(r['envelope_relative'] for r in sc),
               worst_phase_periods=max(r['phase_periods'] for r in sc), judged_channels=len(sc), synthesis=m.syn.meta())
    jdump(DOCS/'check_b_rerun.json', out)
    print(f"check (b) re-run ({variant}): all pass {out['all_pass']} over {len(sc)} judged scattered channels; worst envelope "
          f"{100*out['worst_envelope']:.3f} %, worst phase {out['worst_phase_periods']:.5f} periods; N_x {rule['N']}")
    for r in sc:
        if not r['pass_']: print(f"  FAIL {r['frequency_hz']/1e3:.0f} kHz {r['receiver']} u{r['component']}: env {100*r['envelope_relative']:.3f} % ph {r['phase_periods']:.5f}")
    for fld in ('incident', 'total'):
        rr = [r for r in rows if r['field'] == fld and r['energy_rel'] >= .01]
        print(f"  info {fld}: worst envelope {100*max(r['envelope_relative'] for r in rr):.3f} %, worst phase {max(r['phase_periods'] for r in rr):.5f}")
    return out


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 's1': s1(sys.argv[2:])
    elif cmd == 'incident': incident(sys.argv[2], sys.argv[3:])
    elif cmd == 'reduced-dt': reduced_dt()
    elif cmd == 'reduced': reduced(sys.argv[2])
    elif cmd == 'exact': exact()
    elif cmd == 'decide': decide()
    elif cmd == 'rerun': rerun(sys.argv[2:])
