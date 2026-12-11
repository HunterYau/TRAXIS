"""Per-run coupled time-step guard: a 10 um bond on the planned full-plate step (6.58 ns) must be caught (policy
'raise') or lowered (policy 'adjust'), never run unstable. 40 x 40 mm slab, two full PZTs on C2 rim patches (GPU)."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
FULL_PLATE_DT = 6.58e-9


class TimeStepGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.q5_pzt_refinement import material
        from traxis.config import Material
        from traxis.conforming_bond import load_bond
        from traxis.pzt_receiver import DiskGeometry
        from traxis.rim_patch import build_mesh, host_system
        from traxis.sparse_pzt import SparseCoupledSlab, build_body
        patches = [dict(c=(.01, .02), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5), dict(c=(.03, .02), R=.0035, P=.005, n_in=1, n_out=2, grade=1.5)]
        mesh = build_mesh(.04, .0025, .003175, patches); pm = material(); base, _, _ = host_system(mesh, Material(), power_iterations=60)
        n = 3*len(mesh.points); fixed = np.zeros(n, bool)

        def slab(bond):
            first = n; bodies = []
            for c, p, e in zip(((.01, .02), (.03, .02)), patches, ('voltage', 'open')):
                b = build_body(mesh, p, DiskGeometry(c, .0035, .0002, 'top', 1), 'full', pm, z_order=3, electrical=e, fixed=fixed,
                               first_dof=first, bond=bond); bodies.append(b); first = b.next_dof
            return SparseCoupledSlab(base, fixed, bodies, np.zeros(n), iterations=(50, 64))
        cls.slab10 = slab(load_bond(thickness_m=10e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3, log=None))
        cls.slab_perfect = slab(None)

    def run_(self, s, dt, steps):
        sig = np.zeros(steps); sig[0] = 1.
        return s.run(dt, sig, steps, receivers=(1, 0), log=lambda m: None).volt

    def test_10um_bond_on_full_plate_step(self):
        from traxis.time_step import UnstableStepError, coupled_step
        stable = min(self.slab10.stable_dt(200), self.slab10.stable_dt(400))
        stable_perfect = self.slab_perfect.stable_dt(400)
        print(f'coupled stable step: perfect bond {stable_perfect*1e9:.3f} ns, 10 um bond {stable*1e9:.3f} ns; full-plate step {FULL_PLATE_DT*1e9:.2f} ns')
        self.assertLess(stable, stable_perfect)                                  # the thin bond lowers the coupled step
        with self.assertRaises(UnstableStepError): coupled_step(self.slab10, FULL_PLATE_DT, policy='raise', log=None)
        dt, rep = coupled_step(self.slab10, FULL_PLATE_DT, policy='adjust', log=None)
        self.assertEqual(rep['action'], 'adjusted'); self.assertLessEqual(dt, .9*stable*(1+1e-12)); self.assertLess(dt, FULL_PLATE_DT)
        v = self.run_(self.slab10, dt, 3000)                                    # adjusted step: bounded
        self.assertTrue(np.isfinite(v).all())
        early, late = abs(v[:1000]).max(), abs(v[2000:]).max(); self.assertLess(late, 2*early)
        if stable < FULL_PLATE_DT:                                              # the requested step really is unstable here
            bad = self.run_(self.slab10, FULL_PLATE_DT, 3000)
            self.assertTrue((~np.isfinite(bad)).any() or abs(bad[2000:]).max() > 1e3*early)

    def test_randomizer_sample_gets_own_step(self):
        from traxis.randomizer import Randomizer, time_step
        r = Randomizer(0); s = r.sample(0)
        dt = time_step(s, self.slab10, FULL_PLATE_DT, randomizer=r, log=None)
        self.assertEqual(s['dt_s'], dt); self.assertEqual(s['time_step']['safety'], r.config['time_step_safety_factor'])
        self.assertLessEqual(dt, s['time_step']['limit_dt_s'])
        ok = time_step(r.sample(1), self.slab_perfect, 1e-9, randomizer=r, log=None)      # small requested dt accepted unchanged
        self.assertEqual(ok, 1e-9)


if __name__ == '__main__':
    unittest.main()
