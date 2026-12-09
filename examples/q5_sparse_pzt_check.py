"""Sparse conforming Q5xQ3 PZT body operator: verification on the C2 quarter slab and full-disk cost.
python -m examples.q5_sparse_pzt_check"""
import json
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_rim_refinement as Q

Z = 3


def setup():
    from examples.q5_pzt_refinement import material
    from traxis.config import Material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import CoupledSlab, body_blocks, build_mesh, host_system, top_face_locator
    from traxis.sparse_pzt import build_body
    pm = material(); cfg = Q.CONFIGS['C2']; mesh = build_mesh(Q.L, cfg['h'], Q.TH, cfg['patches'])
    base, fixed, info = host_system(mesh, Material()); loc = top_face_locator(mesh)
    geoms = [(DiskGeometry((0., 0.), .0035, .0002, 'top', 1), 'quarter', 'voltage', cfg['patches'][0]),
             (DiskGeometry((Q.RX, 0.), .0035, .0002, 'top', 1), 'half', 'open', cfg['patches'][1])]
    dense = [body_blocks(mesh, loc, fixed, pm, g, q, electrical=e, patch=p, z_order=Z) for g, q, e, p in geoms]
    sp, first = [], 3*len(mesh.points)
    for g, q, e, p in geoms:
        b = build_body(mesh, p, g, q, pm, z_order=Z, electrical=e, fixed=fixed, first_dof=first); sp.append(b); first = b.next_dof
    p = mesh.points; eta = np.tile(9*5400*4/Q.W*np.clip((np.maximum(p[:, 0], p[:, 1])-Q.INT)/Q.W, 0, 1)**3, 3)
    probes = np.array([int(np.argmin(np.linalg.norm(p-[0., r, z], axis=1))) for z in (Q.TH, 0.) for r in Q.PROBE_R])
    return mesh, base, fixed, eta, dense, sp, probes, CoupledSlab


def main():
    import cupy as cp
    import psutil
    from traxis.sparse_pzt import SparseCoupledSlab
    mesh, base, fixed, eta, dense, sp, probes, CoupledSlab = setup(); out = {}
    ref = CoupledSlab(base, fixed, dense, eta); dt_ref = ref.stable_dt()
    gpu = SparseCoupledSlab(base, fixed, sp, eta, body_backend='gpu'); dt_sp = gpu.stable_dt()
    cpu = SparseCoupledSlab(base, fixed, sp, eta, body_backend='cpu')
    out['stable_dt_s'] = dict(dense=dt_ref, sparse=dt_sp)
    out['cg_iterations'] = dict(potential=gpu.group.it_d, mass=gpu.group.it_m); out['body_device_bytes'] = gpu.group.device_bytes()
    out['bodies'] = [b.report for b in sp]
    dt = .95*min(dt_ref, dt_sp); steps = 3000; imp = np.zeros(steps); imp[0] = 1.
    print('dt', dt, 'iterations', out['cg_iterations'], flush=True)
    res = {}
    for name, s in (('dense', ref), ('gpu', gpu), ('cpu', cpu)):
        n = 300 if name == 'cpu' else steps
        t0 = time.perf_counter(); res[name] = s.run(dt, imp, n, probes=probes); el = time.perf_counter()-t0
        out.setdefault('step_s', {})[name] = el/n; print(name, f'{el/n*1e3:.2f} ms/step', flush=True)
    def rel(a, b, n): return float(abs(a[:n]-b[:n]).max()/abs(b[:n]).max())
    out['sparse_gpu_vs_dense'] = dict(disp=rel(res['gpu'].disp, res['dense'].disp, steps), volt=rel(res['gpu'].volt, res['dense'].volt, steps))
    out['cpu_vs_gpu'] = dict(disp=rel(res['cpu'].disp, res['gpu'].disp, 300), volt=rel(res['cpu'].volt, res['gpu'].volt, 300),
                             disp_abs=float(abs(res['cpu'].disp-res['gpu'].disp[:300]).max()), volt_abs=float(abs(res['cpu'].volt-res['gpu'].volt[:300]).max()))
    e = gpu.run(dt, imp, 4000, probes=probes, energy_every=20, damping=False).energy[1:]
    out['energy_drift_rel'] = float((e.max()-e.min())/abs(e).mean())
    out['peak'] = dict(device_bytes=int(cp.get_default_memory_pool().total_bytes()), rss_bytes=psutil.Process().memory_info().rss)
    print(json.dumps({k: v for k, v in out.items() if k != 'bodies'}, indent=1), flush=True)
    return out


def full_disks():
    """Full actuator (C2 patch) and full receiver disks, standalone, GPU: memory and per-step cost."""
    import cupy as cp
    from examples.q5_pzt_refinement import material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import build_mesh
    from traxis.sparse_pzt import BodyGroup, build_body
    from types import SimpleNamespace
    pm = material(); res = {}; keep = []
    for tag, n_in in (('actuator (2 in-rim rings)', 2), ('receiver (1 in-rim ring)', 1), ('receiver (2 in-rim rings)', 2)):
        patch = dict(c=(0., 0.), R=.0035, P=.005, n_in=n_in, n_out=2, grade=1.5)
        quarter = build_mesh(.025, .0025, Q.TH, [patch])          # only for host-mass values (mirrored)
        X = quarter.points; top = np.flatnonzero(abs(X[:, 2]-Q.TH) < 1e-12)
        from traxis.rim_patch import host_system
        from traxis.config import Material
        base, _, _ = host_system(quarter, Material()); Dq = base.mass_diagonal[:len(X)]
        # fake full host: body bonded nodes -> mirrored quarter nodes; symmetry-plane masses doubled
        from traxis.rim_patch import conforming_disk
        g = DiskGeometry((0., 0.), .0035, .0002, 'top', 1)
        bm = conforming_disk(quarter, patch, g, 'full', Z); lower = np.flatnonzero(abs(bm.points_m[:, 2]) < 1e-12)
        from scipy.spatial import cKDTree
        d, near = cKDTree(X[top, :2]).query(abs(bm.points_m[lower, :2])); assert d.max() < 1e-9
        hmass = Dq[top[near]]*np.where(abs(bm.points_m[lower, 0]) < 1e-12, 2, 1)*np.where(abs(bm.points_m[lower, 1]) < 1e-12, 2, 1)
        fmesh = SimpleNamespace(points=np.c_[bm.points_m[lower, :2], np.full(len(lower), Q.TH)], thickness=Q.TH, h=.0025)
        nh = len(lower); b = build_body(fmesh, patch, g, 'full', pm, z_order=Z, electrical='open', fixed=np.zeros(3*nh, bool), first_dof=3*nh)
        if n_in == 2: keep.append((b, np.tile(hmass, 3)))
        cp.get_default_memory_pool().free_all_blocks(); m0 = cp.get_default_memory_pool().used_bytes()
        body = BodyGroup([b], np.tile(hmass, 3), cp)
        u = cp.asarray(np.random.default_rng(1).standard_normal(len(b.gmap)))
        for _ in range(5): body.mass_solve(body.stiffness(u))
        cp.cuda.Device().synchronize(); t0 = time.perf_counter()
        for _ in range(50): body.mass_solve(body.stiffness(u)); body.voltages(u)
        cp.cuda.Device().synchronize(); t = (time.perf_counter()-t0)/50
        res[tag] = dict(body_dofs=len(b.gmap), free_dofs=b.nfree, nnz=b.report['nnz'], it=dict(potential=body.it_d, mass=body.it_m),
                        operator_bytes=body.device_bytes(), pool_bytes=int(cp.get_default_memory_pool().used_bytes()-m0),
                        dense_blocks_bytes_estimate=int(8*len(b.gmap)**2*4), step_s=t)
        print(tag, res[tag], flush=True)
    # actuator + receiver (both 2 in-rim rings) as one group, as in the full plate
    (b1, h1), (b2, h2) = keep[0], keep[-1]; b2.gmap = b2.gmap+len(h1); b1.electrical = 'voltage'
    body = BodyGroup([b1, b2], np.r_[h1, h2], cp); u = cp.asarray(np.random.default_rng(1).standard_normal(body.N))
    for _ in range(5): body.mass_solve(body.stiffness(u))
    cp.cuda.Device().synchronize(); t0 = time.perf_counter()
    for _ in range(50): body.mass_solve(body.stiffness(u)); body.voltages(u)
    cp.cuda.Device().synchronize()
    res['actuator + receiver, one group'] = dict(body_dofs=body.N, operator_bytes=body.device_bytes(), step_s=(time.perf_counter()-t0)/50,
                                                 it=dict(potential=body.it_d, mass=body.it_m))
    print(res['actuator + receiver, one group'], flush=True)
    return res


if __name__ == '__main__':
    import sys
    out = main() if 'full' not in sys.argv else {}
    if 'full' in sys.argv or 'all' in sys.argv: out['full_disks'] = full_disks()
    Q.DOCS.mkdir(parents=True, exist_ok=True)
    path = Q.DOCS/'sparse_pzt.json'; old = json.loads(path.read_text()) if path.exists() else {}
    old.update(out); path.write_text(json.dumps(old, indent=1))
