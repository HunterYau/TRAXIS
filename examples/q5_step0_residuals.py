"""Step 0: final CG residuals of the sparse PZT operator on FULL C2 disks at the fixed counts
(50 potential, 64 mass), and the in-run residual check on the C2 quarter slab.
python -m examples.q5_step0_residuals"""
import json
import time
import warnings
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_rim_refinement as Q

Z = 3; FIXED = (50, 64)
DISKS = {'actuator, C2 patch (2 in-rim rings, 2 out)': dict(n_in=2, electrical='voltage'),
         'receiver, C2 patch (1 in-rim ring, 2 out)': dict(n_in=1, electrical='open'),
         'receiver, 2 in-rim rings (candidate for Step 5)': dict(n_in=2, electrical='open')}


def full_disk(n_in, electrical, pm):
    """Full disk on a stand-in host: bonded nodes -> mirrored nodes of a quarter C2-patch mesh for the host
    GLL mass (symmetry-plane masses doubled to full-plate values)."""
    from scipy.spatial import cKDTree
    from traxis.config import Material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import build_mesh, conforming_disk, host_system
    from traxis.sparse_pzt import build_body
    patch = dict(c=(0., 0.), R=.0035, P=.005, n_in=n_in, n_out=2, grade=1.5)
    quarter = build_mesh(.025, .0025, Q.TH, [patch]); X = quarter.points; top = np.flatnonzero(abs(X[:, 2]-Q.TH) < 1e-12)
    base, _, _ = host_system(quarter, Material()); Dq = base.mass_diagonal[:len(X)]
    g = DiskGeometry((0., 0.), .0035, .0002, 'top', 1)
    bm = conforming_disk(quarter, patch, g, 'full', Z); lower = np.flatnonzero(abs(bm.points_m[:, 2]) < 1e-12)
    d, near = cKDTree(X[top, :2]).query(abs(bm.points_m[lower, :2])); assert d.max() < 1e-9
    xy = bm.points_m[lower, :2]
    hmass = Dq[top[near]]*np.where(abs(xy[:, 0]) < 1e-12, 2, 1)*np.where(abs(xy[:, 1]) < 1e-12, 2, 1)
    fmesh = SimpleNamespace(points=np.c_[xy, np.full(len(lower), Q.TH)], thickness=Q.TH, h=.0025); nh = len(lower)
    b = build_body(fmesh, patch, g, 'full', pm, z_order=Z, electrical=electrical, fixed=np.zeros(3*nh, bool), first_dof=3*nh)
    return b, np.tile(hmass, 3)


def residual_table(group, cp, body, rng):
    rows = []; N = group.N
    fields = [('random', cp.asarray(rng.standard_normal(N)))]
    for cyc in (1.3, 3.9):      # smooth sine over the DOF numbering (not a physical plane wave)
        fields.append((f'sine over DOF index, {cyc} cycles', cp.asarray(np.sin(2*np.pi*cyc*np.arange(N)/N+.3))))
    fields.append(('alternating sign', cp.asarray((-1.)**np.arange(N))))
    for name, u in fields:
        f = group.stiffness(u); r1 = group.residuals()['potential']
        group.mass_solve(f); r2 = group.residuals()['mass']
        group.mass_solve(u); r3 = group.residuals()['mass']
        rows.append(dict(field=name, potential=r1, mass_rhs_Ku=r2, mass_rhs_u=r3))
    return rows


def disks():
    import cupy as cp
    from examples.q5_pzt_refinement import material
    from traxis.sparse_pzt import BodyGroup
    pm = material(); res = {}; rng = np.random.default_rng(11)
    for tag, cfg in DISKS.items():
        b, h = full_disk(cfg['n_in'], cfg['electrical'], pm)
        for label, it in (('fixed 50/64', FIXED), ('auto', None)):
            grp = BodyGroup([b], h, cp, it)
            rows = residual_table(grp, cp, b, rng)
            res.setdefault(tag, {})[label] = dict(iterations=dict(potential=grp.it_d, mass=grp.it_m), body_dofs=grp.N,
                                                   interior_potential=grp.nd, rows=rows,
                                                   max=dict(potential=max(r['potential'] for r in rows),
                                                            mass=max(max(r['mass_rhs_Ku'], r['mass_rhs_u']) for r in rows)))
            print(tag, label, res[tag][label]['iterations'], res[tag][label]['max'], flush=True)
            del grp; cp.get_default_memory_pool().free_all_blocks()
    return res


def slab():
    import cupy as cp
    import psutil
    from examples.q5_sparse_pzt_check import setup
    from traxis.sparse_pzt import SparseCoupledSlab
    mesh, base, fixed, eta, dense, sp, probes, _ = setup(); del dense
    s = SparseCoupledSlab(base, fixed, sp, eta, iterations=FIXED)
    dt = 3.25e-9*2.0261; steps = 6000; imp = np.zeros(steps); imp[0] = 1.
    print(f'ESTIMATE slab: {s.n:,} DOFs, {steps} steps at {dt*1e9:.2f} ns, ~45 s', flush=True)
    t0 = time.perf_counter(); s.run(dt, imp, steps, probes=probes, residual_check_every=1000); wall = time.perf_counter()-t0
    return dict(dofs=s.n, dt_s=dt, steps=steps, wall_s=wall, iterations=dict(potential=s.group.it_d, mass=s.group.it_m),
                log=s.residual_log, device_bytes=int(cp.get_default_memory_pool().total_bytes()), rss_bytes=psutil.Process().memory_info().rss)


if __name__ == '__main__':
    out = dict(full_disks=disks(), c2_quarter_slab_run=slab())
    Q.DOCS.mkdir(parents=True, exist_ok=True); (Q.DOCS/'step0_residuals.json').write_text(json.dumps(out, indent=1))
