"""Dataset method step 2b, check (b): the round-recess harmonic model (sum over orders) vs the 3-D Cartesian Q5 solver
(dataset profile, CD) on a small slab with one round recess (30 mm x 1.5 mm), same incoming wave, same dt, same impulse.
Protocol: docs/dataset-step2-protocol.md.

python -m examples.dataset_step2_crosscheck run3d healthy|defect
python -m examples.dataset_step2_crosscheck axi
python -m examples.dataset_step2_crosscheck analyse
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from examples.dataset_step2_axisym import DOCS, GUARD_S, OUT, T_PLATE, band, bursts, jdump, ram_guard
from traxis import axisym_harmonic as ax

H = 1.5e-3; FRAME = .10; R_REC, DEPTH = .015, .0015
XC = .1575; LX, LY = .2955, .1365; XS = XC-.040; SRC_R = .004
PATCH = dict(P=.0225, n_in=5, n_out=12, a_frac=.55)
RECEIVERS = dict(P1=(.025, 0.), P2=(0., .025), P3=(-.020, .020), P4=(0., 0.))
REC_S = 250e-6; WIN_END = 200e-6; FREQS = (100e3, 150e3, 200e3, 250e3, 300e3, 400e3)
ENV_LIMIT, PHASE_LIMIT = .003, .002
AXI_LAYER_START = .060


def material():
    from traxis.config import Material
    return Material()


def mesh3d():
    from traxis.layout_slab import build_mesh
    return build_mesh(LX, LY, H, T_PLATE, recess=dict(c=(XC, 0.), R=R_REC, depth=DEPTH, **PATCH))


def probes3d(points):
    out = {}
    for name, (x, y) in RECEIVERS.items():
        d = np.linalg.norm(points-np.array([XC+x, y, T_PLATE]), axis=1); k = int(np.argmin(d)); out[name] = (k, points[k].tolist(), float(d[k]))
    return out


def run3d(which):
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config
    from traxis.layout_slab import frame_eta, host_system
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_force_source import PlateForceSolver, radial_disc_force
    path = OUT/f'b3d_{which}.npz'
    if path.exists(): print('skip', path); return
    nx, ny = round(LX/H), round(LY/H); dofs = 33*(5*nx+1)*(5*ny+1); need = dofs*260+.3e9
    free = ram_guard(need); print(f'RAM GUARD 3d-{which}: ~{dofs/1e6:.1f} M DOFs, need {(need+1.5e9)/1e9:.1f} GB, have {free/1e9:.1f} GB', flush=True)
    t0 = time.perf_counter(); cfg = dataset_config(); m = material()
    with PeakMonitor() as mon:
        mesh = mesh3d(); base, fixed, info = host_system(mesh, m, defect=(which == 'defect'), deterministic=True)
        eta = frame_eta(mesh.points, LX, LY, FRAME); pr = probes3d(mesh.points)
        idx, w = radial_disc_force(mesh, base.mass_diagonal, fixed, (XS, 0.), SRC_R); ns = len(mesh.points)
        np.savez(OUT/'b3d_source.npz', xyz=mesh.points[idx % ns], comp=idx//ns, w=w)
        dt = .9*base.stable_dt_s if which == 'healthy' else float(np.load(OUT/'b3d_healthy.npz')['dt'])
        steps = math.ceil(REC_S/dt); est = steps*(3*ns*.36e-9+.5e-3)
        print(f'ESTIMATE 3d-{which}: {3*ns:,} DOFs, dt {dt*1e9:.4f} ns (host stable {base.stable_dt_s*1e9:.4f}), {steps} steps, ~{est:.0f} s', flush=True)
        if est > 600: raise RuntimeError('projected over the 10 min limit')
        solver = PlateForceSolver(cfg, mesh, m, base, fixed, eta, defect=(which == 'defect'))
        probes = np.array([v[0] for v in pr.values()]); del mesh; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=probes, progress=lambda d, t, e: print(f'  step {d}/{t}, {e:.0f} s', flush=True))
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(which=which, dt_s=dt, steps=steps, probes={k: v for k, v in pr.items()}, info=info, host_stable_dt_s=base.stable_dt_s,
                **r.metadata, **mon.peaks(), total_s=time.perf_counter()-t0)
    np.savez(path, disp=r.disp, dt=dt); jdump(OUT/f'b3d_{which}.json', meta)
    print(f"DONE 3d-{which}: {r.wall_s:.0f} s, precision {r.metadata['solver']['plate_precision_used']}, peak RSS {meta.get('peak_rss_bytes', 0)/1e9:.2f} GB, "
          f"device {meta.get('peak_device_used_bytes', 0)/1e9:.2f} GB", flush=True)


def axi_mesh():
    re = ax.segment_edges([0., R_REC, .036, .044, AXI_LAYER_START, AXI_LAYER_START+.54], H)
    return ax.build(re, [0., DEPTH, T_PLATE], recess=(R_REC, DEPTH), layer_start=AXI_LAYER_START)


def run_axi(max_order=120, extra=3, tol=1e-4):
    """Orders 0, 1, ... until `extra` consecutive orders each contribute < tol of every judged channel (scattered,
    W-band full-record norm); healthy and defect per order on the same mesh."""
    meta3 = json.loads((OUT/'b3d_healthy.json').read_text()); dt = meta3['dt_s']; steps = meta3['steps']
    src = np.load(OUT/'b3d_source.npz'); P = src['xyz']; F = np.zeros((len(P), 3)); F[np.arange(len(P)), src['comp']] = src['w']
    # merge the x and y entries of the same node
    key = np.round(P*1e10).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Fm = np.zeros((len(first), 3)); np.add.at(Fm, inv.ravel(), F); Pm = P[first]
    mesh = axi_mesh(); pr = meta3['probes']; names = list(RECEIVERS)
    rz = [(math.hypot(pr[k][1][0]-XC, pr[k][1][1]), T_PLATE) for k in names]; th = [math.atan2(pr[k][1][1], pr[k][1][0]-XC) for k in names]
    dx, dy = Pm[:, 0]-XC, Pm[:, 1]; rr = np.hypot(dx, dy); tt = np.arctan2(dy, dx); loc = [mesh.locate(a, b) for a, b in zip(rr, Pm[:, 2])]
    Fr = Fm[:, 0]*np.cos(tt)+Fm[:, 1]*np.sin(tt); Ft = -Fm[:, 0]*np.sin(tt)+Fm[:, 1]*np.cos(tt)

    def load(n):                    # = ax.project_point_forces(mesh, Pm, Fm, n, centre=(XC, 0), factor=2), locations cached
        cn = 2*math.pi if n == 0 else math.pi; cs, sn = (np.ones_like(tt), np.ones_like(tt)) if n == 0 else (np.cos(n*tt), np.sin(n*tt))
        out = np.zeros(3*mesh.nodes)
        for p, (e, v) in enumerate(loc):
            nd = mesh.elements[e]; out[3*nd] += v*Fr[p]*cs[p]; out[3*nd+1] += v*Ft[p]*sn[p]; out[3*nd+2] += v*Fm[p, 2]*cs[p]
        if n == 0: out[1::3] = 0.      # torsion: the mirror half's F_theta cancels it exactly (the x2 symmetric-half rule holds for the cos family only)
        return out*2./cn
    chk = ax.project_point_forces(mesh, Pm[:50], Fm[:50], 3, centre=(XC, 0.), factor=2.); loc50, loc = loc, loc[:50]
    Fr0, Ft0 = Fr, Ft; Fr, Ft, tt0 = Fr[:50], Ft[:50], tt; tt = tt[:50]
    if abs(load(3)-chk).max() > 1e-12*abs(chk).max(): raise ArithmeticError('cached projection differs')   # (n >= 1)
    loc, Fr, Ft, tt = loc50, Fr0, Ft0, tt0
    nodes, Wr = ax.receiver_operator(mesh, rz); state = dict(dt_s=dt, steps=steps, mesh=mesh.info, orders={}, receivers_rz=rz, receivers_theta=th)
    acc = {}; small = 0; n = 0; tick = time.perf_counter()
    while n <= max_order:
        path = OUT/f'b_axi_n{n}.npz'
        if not path.exists():
            rc = ax.clamp_radius(mesh, n, dt); recs = {}
            for which in ('healthy', 'defect'):
                s = mesh.system(n, defect=(which == 'defect'), clamp_r=rc)
                f = s.reduce_load(load(n))
                dofs = np.array([s.red[3*j+c] for j in nodes for c in range(3)]); ram_guard(s.K.nnz*30+s.dofs*200)
                imp = np.zeros(steps); imp[0] = 1.; rec, meta = ax.run(s, f, imp, dt, np.maximum(dofs, 0))
                rec = rec[:, :, 0]*(dofs >= 0)[None, :]*np.repeat(s.coef[np.array([3*j+c for j in nodes for c in range(3)])], 1)[None, :]
                recs[which] = rec.reshape(len(rec), len(nodes), 3); state['orders'].setdefault(n, {})[which] = meta
            np.savez(path, healthy=recs['healthy'], defect=recs['defect'], clamp_r=rc)
        d = np.load(path)
        for which in ('healthy', 'defect'):
            U = np.einsum('qj,tjc->tqc', Wr, d[which])                                   # (t, receiver, (Ur, Ut, Uz))
            u = np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], th[q], n), axis=1) for q in range(len(names))], axis=1)
            acc.setdefault(which, []).append(u)
        # contribution of this order to every judged channel, on the burst signals (never raw impulse responses),
        # W band on the full record, inside the comparison window (t <= WIN_END), as judged by analyse()
        sc = acc['defect'][-1]-acc['healthy'][-1]; tot = sum(a-b for a, b in zip(acc['defect'], acc['healthy']))
        keep = (np.arange(steps+1)*dt) <= WIN_END; ratio = 0.
        for fc in FREQS:
            bt = band(np.stack([bursts(tot[:, q, c], dt, [fc])[fc] for q in range(len(names)) for c in range(3)], axis=1), dt)[keep]
            bs = band(np.stack([bursts(sc[:, q, c], dt, [fc])[fc] for q in range(len(names)) for c in range(3)], axis=1), dt)[keep]
            nt_, ns_ = np.linalg.norm(bt, axis=0).reshape(len(names), 3), np.linalg.norm(bs, axis=0).reshape(len(names), 3)
            judged = nt_ >= .01*nt_.max(axis=1, keepdims=True)
            ratio = max(ratio, float((ns_[judged]/nt_[judged]).max()))
        state['orders'].setdefault(n, {})['contribution_max_rel'] = ratio
        print(f'  axi order {n}: max contribution (bursts, window) {ratio:.2e}, {time.perf_counter()-tick:.0f} s', flush=True)
        small = small+1 if ratio < tol else 0
        if small >= extra: break
        n += 1
    state['N_x'] = n-extra; state['orders_run'] = n+1; state['total_s'] = time.perf_counter()-tick
    np.savez(OUT/'b_axi_sum.npz', healthy=sum(acc['healthy']), defect=sum(acc['defect']), dt=dt)
    jdump(DOCS/'check_b_axi_runs.json', state); print(f'N_x = {state["N_x"]} (orders run 0..{n})')


def analyse():
    from traxis.mesh_pass_metrics import compare
    a = np.load(OUT/'b_axi_sum.npz'); h3, d3 = np.load(OUT/'b3d_healthy.npz'), np.load(OUT/'b3d_defect.npz'); dt = float(a['dt'])
    if abs(float(h3['dt'])-dt) > 0 or abs(float(d3['dt'])-dt) > 0: raise RuntimeError('time steps differ')
    U3 = {k: np.transpose(v['disp'], (0, 2, 1)) for k, v in (('healthy', h3), ('defect', d3))}   # (t, receiver, xyz), slot k = u^(k+1)
    UA = {k: a[k][1:] for k in ('healthy', 'defect')}                                           # axi slot k+1 = u^(k+1)
    nt = min(len(UA['healthy']), len(U3['healthy'])); t = np.arange(nt)*dt+dt; rows = []; names = list(RECEIVERS)
    for field in ('scattered', 'total', 'incident'):
        if field == 'scattered': x3, xa = U3['defect'][:nt]-U3['healthy'][:nt], UA['defect'][:nt]-UA['healthy'][:nt]
        elif field == 'total': x3, xa = U3['defect'][:nt], UA['defect'][:nt]
        else: x3, xa = U3['healthy'][:nt], UA['healthy'][:nt]
        for fc in FREQS:
            b3 = band(np.stack([bursts(x3[:, q, c], dt, [fc])[fc] for q in range(len(names)) for c in range(3)], axis=1), dt)
            ba = band(np.stack([bursts(xa[:, q, c], dt, [fc])[fc] for q in range(len(names)) for c in range(3)], axis=1), dt)
            keep = t <= WIN_END; en = np.linalg.norm(b3[keep], axis=0).reshape(len(names), 3)
            for q, name in enumerate(names):
                for c, comp in enumerate('xyz'):
                    j = 3*q+c; judged = bool(en[q, c] >= .01*en[q].max() and en[q, c] > 0)
                    if en[q, c] == 0: continue
                    r = compare(t, ba[:, j], b3[:, j], fc, WIN_END, arrival=False)
                    rows.append(dict(field=field, frequency_hz=fc, receiver=name, component=comp, judged=judged, energy_rel=float(en[q, c]/en[q].max()),
                                     envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods'],
                                     pass_=bool(r['envelope_relative'] <= ENV_LIMIT and r['phase_periods'] <= PHASE_LIMIT) if judged else None))
    sc = [r for r in rows if r['field'] == 'scattered' and r['judged']]
    out = dict(limits=dict(envelope=ENV_LIMIT, phase_periods=PHASE_LIMIT), window_end_s=WIN_END, record_s=REC_S, rows=rows,
               all_pass=all(r['pass_'] for r in sc), worst_envelope=max(r['envelope_relative'] for r in sc),
               worst_phase_periods=max(r['phase_periods'] for r in sc), judged_channels=len(sc))
    jdump(DOCS/'check_b.json', out)
    print(f"check (b): all pass {out['all_pass']} over {len(sc)} judged scattered channels; worst envelope {100*out['worst_envelope']:.3f} %, "
          f"worst phase {out['worst_phase_periods']:.5f} periods")
    for r in rows:
        if r['field'] != 'scattered' or r['judged'] is False: continue
        print(f"  {r['frequency_hz']/1e3:3.0f} kHz {r['receiver']} u{r['component']}: env {100*r['envelope_relative']:.3f} % ph {r['phase_periods']:.5f} "
              f"{'PASS' if r['pass_'] else 'FAIL'}")
    for fld in ('incident', 'total'):
        rr = [r for r in rows if r['field'] == fld and r['energy_rel'] >= .01]
        print(f"  info {fld}: worst envelope {100*max(r['envelope_relative'] for r in rr):.3f} %, worst phase {max(r['phase_periods'] for r in rr):.5f}")
    return out


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run3d': run3d(sys.argv[2])
    elif cmd == 'axi': run_axi()
    elif cmd == 'analyse': analyse()
