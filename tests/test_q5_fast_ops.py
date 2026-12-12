"""Test-only speed options (traxis.q5_fast_ops) on a small GPU layout: bitwise and roundoff properties."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')


def _small(defect=True, lumped=False):
    from tests.test_layout_slab import LX, LY, H, T, PA, PB, REC
    from traxis.conforming_bond import load_bond
    from traxis.layout_slab import build_mesh, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import build_body
    mesh = build_mesh(LX, LY, H, T, pzt_patches=[PA, PB], recess=REC)
    hm, _ = plate_material(); pm, _ = pzt_material()
    base, fixed, _ = host_system(mesh, hm, defect=defect, power_iterations=20, deterministic=True)
    bond = load_bond(thickness_m=30e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3, log=None)
    first = 3*len(mesh.points); bodies = []
    for p, e in zip(mesh.patches, ('voltage', 'open')):
        b = build_body(mesh, p, DiskGeometry(p['c'], p['R'], .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=bond, body_mass='lumped' if lumped else 'consistent'); bodies.append(b); first = b.next_dof
    return mesh, hm, base, fixed, bodies


class FastOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp; cls.mesh, cls.hm, cls.base, cls.fixed, cls.bodies = _small()

    def _field(self, seed=0):
        return self.cp.asarray(np.random.default_rng(seed).random(3*len(self.mesh.points))-.5)

    def test_plate_fp64_bitwise_and_options(self):
        from traxis.q5_fast_ops import plate_storage
        cp = self.cp; ref = self.base.stiffness.storage; x = self._field(); ns = len(self.mesh.points)
        y0 = cp.empty(3*ns); ref._launch(x, y0, 1.)
        st = plate_storage(self.mesh, self.hm, defect=True); y = cp.empty(3*ns); st._launch(x, y, 1.)
        self.assertTrue(bool(cp.array_equal(y, y0)), 'FP64 general path must be bitwise equal to DeterministicMappedStorage')
        st._launch(x, y, -1.); self.assertTrue(bool(cp.array_equal(-y, y0)), 'scale -1 must be an exact negation')
        aff = plate_storage(self.mesh, self.hm, defect=True, affine=True); aff._launch(x, y, 1.)
        self.assertGreater(aff.report['uniform_cells'], 0)
        self.assertLess(float(cp.linalg.norm(y-y0)/cp.linalg.norm(y0)), 1e-11)
        f32 = plate_storage(self.mesh, self.hm, defect=True, fp32=True); f32._launch(x, y, 1.)
        e32 = float(cp.linalg.norm(y-y0)/cp.linalg.norm(y0)); self.assertLess(e32, 1e-5); self.assertGreater(e32, 1e-12)
        y1 = cp.empty(3*ns); f32._launch(x, y1, 1.); self.assertTrue(bool(cp.array_equal(y, y1)), 'FP32 path must be deterministic')

    def test_deterministic_body_cg(self):
        from traxis.q5_fast_ops import DeterministicBodyGroup
        from traxis.sparse_pzt import BodyGroup
        cp = self.cp; D = self.base.mass_diagonal
        ref = BodyGroup(self.bodies, D, cp, (50, 64)); det = DeterministicBodyGroup(self.bodies, D, cp, (50, 64))
        ref.set_damping_dt(4e-9); det.set_damping_dt(4e-9)
        u = cp.asarray(np.random.default_rng(1).random(det.N)-.5)
        for damped in (False, True):
            a0 = ref.mass_solve(u, damped).copy(); a1 = det.mass_solve(u, damped).copy(); a2 = det.mass_solve(u, damped).copy()
            self.assertTrue(bool(cp.array_equal(a1, a2)))
            self.assertLess(float(cp.abs(a1-a0).max()/cp.abs(a0).max()), 1e-12)
        f0 = ref.stiffness(u).copy(); f1 = det.stiffness(u).copy(); f2 = det.stiffness(u).copy()
        self.assertTrue(bool(cp.array_equal(f1, f2))); self.assertLess(float(cp.abs(f1-f0).max()/cp.abs(f0).max()), 1e-12)

    def test_fused_run_bitwise(self):
        from traxis.q5_fast_ops import FastSlab
        eta = np.zeros(3*len(self.mesh.points))
        probes = np.array([0, 5, 17]); dt = .9*self.base.stable_dt_s*.3; imp = np.zeros(150); imp[0] = 1.
        out = []
        for fused in (False, True, True):
            s = FastSlab(self.base, self.fixed, self.bodies, eta, iterations=(50, 64), det_cg=True)
            kw = dict(actuator=0, receivers=(1, 0), probes=probes, residual_check_every=50, log=lambda m: None)
            r = s.run_fused(dt, imp, 150, **kw) if fused else s.run(dt, imp, 150, **kw); out.append(r)
        for r in out[1:]:
            self.assertTrue(np.array_equal(r.disp, out[0].disp) and np.array_equal(r.volt, out[0].volt))
        self.assertGreater(abs(out[0].volt).max(), 0)


if __name__ == '__main__':
    unittest.main()
