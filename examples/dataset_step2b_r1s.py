"""Amendment 4, section 3: refined 3D reduced slabs driven by R0's exact nodal forces (mesh-only refinement change).

python -m examples.dataset_step2b_r1s transfer      # build + check the transferred loads (R1s, R2s), no run
python -m examples.dataset_step2b_r1s run R1s|R2s   # GPU run (same dt, steps, receivers as R0/R1/R2)

Each R0 nodal force F_i at node x_i is applied as a point force at x_i through the refined mesh's Q5 shape functions:
F_j = N_j(x_i) F_i. R0's Q5 space is nested in R1's (h/2) and R2's (layers split), so for every R0 field the load work
is identical. Entries on fixed DOFs (u_y on y = 0) are dropped: they do no work on admissible fields.
"""
import gc
import json
import math
import sys
import time

import numpy as np

from examples.dataset_step2_axisym import T_PLATE, jdump
from examples.dataset_step2b_accuracy import ACC, RED, RED_REC, RED_VAR, layered_slab, reduced_dt
from traxis import axisym_fd as fd

TARGET = dict(R1s='R1', R2s='R2')


def lagrange(nodes, x):
    """Values of the Lagrange basis on `nodes` at x."""
    out = np.ones(len(nodes))
    for a in range(len(nodes)):
        for b in range(len(nodes)):
            if a != b: out[a] *= (x-nodes[b])/(nodes[a]-nodes[b])
    return out


def transfer(v, mesh, fixed):
    from traxis.layout_slab import _gll
    g = _gll(); h, ze = RED_VAR[TARGET[v]]; ze = np.asarray(ze); nx, ny, nl = round(RED['Lx']/h), round(RED['Ly']/h), len(ze)-1
    src = np.load(ACC/'red_R0_source.npz'); P0, comp0, w0 = src['xyz'], src['comp'], src['w']; ns = len(mesh.points)
    F = {}; tol = 1e-13
    for p, c, w in zip(P0, comp0, w0):
        i = min(int(math.floor(p[0]/h+1e-12)), nx-1); j = min(int(math.floor(p[1]/h+1e-12)), ny-1); k = min(int(np.searchsorted(ze, p[2]+1e-15)-1), nl-1); k = max(k, 0)
        lx = lagrange(g, (p[0]-i*h)/h); ly = lagrange(g, (p[1]-j*h)/h); lz = lagrange(g, (p[2]-ze[k])/(ze[k+1]-ze[k]))
        e = (i*ny+j)*nl+k; nodes = mesh.elements[e]
        Xe = mesh.X[e]
        for a in range(6):
            if abs(lx[a]) < tol: continue
            for b in range(6):
                if abs(ly[b]) < tol: continue
                for cc in range(6):
                    if abs(lz[cc]) < tol: continue
                    loc = (a*6+b)*6+cc; node = int(nodes[loc])
                    if not np.allclose(Xe[loc], [i*h+h*g[a], j*h+h*g[b], ze[k]+(ze[k+1]-ze[k])*g[cc]], atol=1e-12): raise RuntimeError('node order')
                    dof = int(c)*ns+node; F[dof] = F.get(dof, 0.)+lx[a]*ly[b]*lz[cc]*w
    idx = np.array(sorted(F), np.int64); w = np.array([F[k] for k in idx])
    keep = ~np.asarray(fixed, bool)[idx] & (np.abs(w) > 0); dropped = float(np.abs(w[~keep]).sum())
    idx, w = idx[keep], w[keep]
    # checks: total force per component, and first moments (the point-force distribution is reproduced exactly)
    P = mesh.points
    chk = {}
    for c in range(3):
        m0 = comp0 == c; m1 = idx//ns == c
        if not m0.any(): continue
        chk['xyz'[c]] = dict(sum_R0=float(w0[m0].sum()), sum_new=float(w[m1].sum()),
                             moment_x_R0=float((w0[m0]*P0[m0, 0]).sum()), moment_x_new=float((w[m1]*P[idx[m1] % ns, 0]).sum()),
                             moment_y_R0=float((w0[m0]*P0[m0, 1]).sum()), moment_y_new=float((w[m1]*P[idx[m1] % ns, 1]).sum()))
    return idx, w, dict(n_src_R0=len(w0), n_src_new=len(w), dropped_on_fixed_abs=dropped, checks=chk)


def build(v):
    from examples.dataset_step2_crosscheck import material
    from traxis.layout_slab import host_system
    h, ze = RED_VAR[TARGET[v]]; mesh = layered_slab(RED['Lx'], RED['Ly'], h, list(ze)); m = material()
    base, fixed, info = host_system(mesh, m, defect=False, deterministic=True); return mesh, m, base, fixed


def transfer_only():
    out = {}
    for v in TARGET:
        mesh, m, base, fixed = build(v); idx, w, info = transfer(v, mesh, fixed); out[v] = info; print(v, json.dumps(info, indent=1), flush=True)
        del mesh, base, fixed; gc.collect()
    return out


def run(v):
    import cupy as cp
    from examples.dataset_step2_crosscheck import REC_S
    from examples.q5_plate8_protocol import dataset_config
    from traxis.layout_slab import frame_eta
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_force_source import PlateForceSolver
    path = ACC/f'red_{v}.npz'
    if path.exists(): print('skip', path); return
    fd.swap_check(f'before reduced {v}'); dt = reduced_dt()['dt_s']; steps = math.ceil(REC_S/dt); t0 = time.perf_counter()
    ref = json.loads((ACC/f'red_{TARGET[v]}.json').read_text())
    if abs(ref['dt_s']-dt) > 0 or ref['steps'] != steps: raise RuntimeError('dt/steps differ from the own-source run')
    with PeakMonitor() as mon:
        mesh, m, base, fixed = build(v)
        if dt > base.stable_dt_s: raise RuntimeError('dt above the stable step')
        idx, w, tinfo = transfer(v, mesh, fixed)
        eta = frame_eta(mesh.points, RED['Lx'], RED['Ly'], RED['frame']); P = mesh.points; probes = []
        for name, (x, y) in RED_REC.items():
            d = np.linalg.norm(P-np.array([x, y, T_PLATE]), axis=1); k = int(np.argmin(d))
            if d[k] > 1e-9: raise RuntimeError(f'{name} is not a node')
            probes.append(k)
        ns = len(P); np.savez(ACC/f'red_{v}_source.npz', xyz=P[idx % ns], comp=idx//ns, w=w)
        solver = PlateForceSolver(dataset_config(), mesh, m, base, fixed, eta, defect=False); del mesh; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=np.array(probes), progress=lambda d, t, e: print(f'  step {d}/{t}, {e:.0f} s', flush=True))
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    h, ze = RED_VAR[TARGET[v]]
    meta = dict(variant=v, mesh=TARGET[v], source='R0 nodal forces transferred (amendment 4)', transfer=tinfo, h=h, z_edges=ze, dt_s=dt, steps=steps,
                **r.metadata, **mon.peaks(), total_s=time.perf_counter()-t0)
    np.savez(path, disp=r.disp, dt=dt); jdump(ACC/f'red_{v}.json', meta)
    print(f"DONE {v}: {r.wall_s:.0f} s, peak RSS {meta.get('peak_rss_bytes', 0)/1e9:.2f} GB, device {meta.get('peak_device_used_bytes', 0)/1e9:.2f} GB", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'transfer': transfer_only()
    elif sys.argv[1] == 'run': run(sys.argv[2])
