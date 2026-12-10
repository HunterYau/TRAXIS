"""Step 3 (d): regression. Perfect bond with the current values must reproduce the current C2 small-slab results.

1. Build identity (bitwise): mesh and sparse bodies from the pre-Step-3 copies of rim_patch / sparse_pzt
   (outputs/*.before.py, saved before editing) vs the edited modules with default arguments.
2. Runs (C2 quarter slab, sparse Q5 x Q3 bodies, GPU, CG 50/64, residual check every 1000 steps, dt and length of
   the stored C2-z3 run): 'old' = previous default path (Material(), example NCE51 loader, build_body without bond);
   'new' = config-loaded materials, explicit bond=None, patch dicts with disk_offset=None.
   Compared with each other and with the stored C2-z3 result (dense coupling, outputs/q5-rim/C2-z3.npz).
python -m examples.q5_step3_regression
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from examples import q5_rim_refinement as Q

DOCS = Path('docs/research-results/q5-step3'); STORED = Path('outputs/q5-rim/C2-z3.npz')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def bodies(mesh, fixed, pm, build_body, new):
    from traxis.pzt_receiver import DiskGeometry
    cfg = Q.CONFIGS['C2']; out = []; first = 3*len(mesh.points)
    for g, quad, el, patch in ((DiskGeometry((0., 0.), .0035, .0002, 'top', 1), 'quarter', 'voltage', cfg['patches'][0]),
                               (DiskGeometry((Q.RX, 0.), .0035, .0002, 'top', 1), 'half', 'open', cfg['patches'][1])):
        kw = dict(bond=None) if new else {}
        p = dict(patch, disk_offset=None) if new else patch
        b = build_body(mesh, p, g, quad, pm, z_order=3, electrical=el, fixed=fixed, first_dof=first, **kw); out.append(b); first = b.next_dof
    return out


def build_identity():
    from examples.q5_pzt_refinement import material
    import traxis.rim_patch as new_rp
    from traxis.sparse_pzt import build_body as new_bb
    old_rp = _load('rim_patch_before', 'outputs/rim_patch.before.py'); old_sp = _load('sparse_pzt_before', 'outputs/sparse_pzt.before.py')
    cfg = Q.CONFIGS['C2']; m_old = old_rp.build_mesh(Q.L, cfg['h'], Q.TH, cfg['patches']); m_new = new_rp.build_mesh(Q.L, cfg['h'], Q.TH, cfg['patches'])
    res = dict(mesh_points_identical=bool(np.array_equal(m_old.points, m_new.points)),
               mesh_elements_identical=bool(np.array_equal(m_old.elements, m_new.elements)))
    fixed = np.zeros(3*len(m_new.points), bool); p = m_new.points; ns = len(p)
    fixed[np.flatnonzero(abs(p[:, 0]) < 1e-12)] = True; fixed[ns+np.flatnonzero(abs(p[:, 1]) < 1e-12)] = True
    pm = material(); bo = bodies(m_new, fixed, pm, old_sp.build_body, False); bn = bodies(m_new, fixed, pm, new_bb, True)
    same = True
    for a, b in zip(bo, bn):
        for k in ('K', 'M', 'B', 'D'): same &= (getattr(a, k)-getattr(b, k)).nnz == 0 and getattr(a, k).nnz == getattr(b, k).nnz
        same &= np.array_equal(a.g, b.g) and np.array_equal(a.gmap, b.gmap) and np.array_equal(a.tied, b.tied) and a.cap == b.cap
    res['bodies_identical'] = bool(same); return res


def run(new, dt, steps):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.rim_patch import build_mesh, host_system
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    with PeakMonitor() as mon:
        cfg = Q.CONFIGS['C2']; mesh = build_mesh(Q.L, cfg['h'], Q.TH, cfg['patches'])
        if new:
            from traxis.material_config import plate_material, pzt_material
            hm, hlog = plate_material(); pm, plog = pzt_material()
        else:
            from examples.q5_pzt_refinement import material
            from traxis.config import Material
            hm, pm, hlog, plog = Material(), material(), 'Material()', 'examples.q5_pzt_refinement.material()'
        base, fixed, info = host_system(mesh, hm); bs = bodies(mesh, fixed, pm, build_body, new)
        p = mesh.points; eta = np.tile(9*5400*4/Q.W*np.clip((np.maximum(p[:, 0], p[:, 1])-Q.INT)/Q.W, 0, 1)**3, 3)
        probes = np.array([int(np.argmin(np.linalg.norm(p-[0., r, z], axis=1))) for z in (Q.TH, 0.) for r in Q.PROBE_R])
        slab = SparseCoupledSlab(base, fixed, bs, eta, iterations=(50, 64))
        print(f"ESTIMATE {'new' if new else 'old'}: {info['vector_dofs']:,} host DOFs + {slab.group.N:,} body DOFs, {steps} steps at "
              f"{dt*1e9:.4f} ns, ~{steps*6.5e-3:.0f} s", flush=True)
        imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()
        r = slab.run(dt, imp, steps, probes=probes, residual_check_every=1000, log=lambda s: None); wall = time.perf_counter()-t0
        resid = max(max(e['potential'], e['mass']) for e in slab.residual_log)
        del slab; cp.get_default_memory_pool().free_all_blocks()
    return r, dict(wall_s=wall, max_cg_residual=resid, materials=dict(host=hlog, pzt=plog), **mon.peaks())


def main():
    DOCS.mkdir(parents=True, exist_ok=True); res = dict(build_identity=build_identity()); print(res, flush=True)
    z = np.load(STORED); dt = float(z['dt']); steps = len(z['disp'])
    out = {}
    for new in (False, True):
        out[new], res['run_new' if new else 'run_old'] = run(new, dt, steps); print(res['run_new' if new else 'run_old'], flush=True)
    def rel(a, b): return float(abs(a-b).max()/abs(b).max())
    res['new_vs_old'] = dict(disp=rel(out[True].disp, out[False].disp), volt=rel(out[True].volt, out[False].volt),
                             disp_abs=float(abs(out[True].disp-out[False].disp).max()), volt_abs=float(abs(out[True].volt-out[False].volt).max()),
                             bitwise_identical=bool(np.array_equal(out[True].disp, out[False].disp) and np.array_equal(out[True].volt, out[False].volt)))
    res['new_vs_stored_C2_z3_dense'] = dict(disp=rel(out[True].disp, z['disp']), volt=rel(out[True].volt, z['volt']))
    res['old_vs_stored_C2_z3_dense'] = dict(disp=rel(out[False].disp, z['disp']), volt=rel(out[False].volt, z['volt']))
    res['dt_s'] = dt; res['steps'] = steps
    (DOCS/'regression.json').write_text(json.dumps(res, indent=1, default=str)); print(json.dumps({k: v for k, v in res.items() if not k.startswith('run_')}, indent=1))


if __name__ == '__main__':
    main()
