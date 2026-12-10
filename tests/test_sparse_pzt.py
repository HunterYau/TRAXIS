"""Sparse conforming PZT body operator vs the dense electrode-condensed body (small quarter slab)."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')


class SparsePzt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.q5_pzt_refinement import material
        from traxis.config import Material
        from traxis.pzt_receiver import DiskGeometry
        from traxis.rim_patch import body_blocks, build_mesh, host_system, top_face_locator
        from traxis.sparse_pzt import build_body
        patch = dict(c=(0., 0.), R=.0035, P=.005, n_in=1, n_out=1, grade=1.5)
        mesh = build_mesh(.0125, .0025, .003175, [patch]); base, fixed, _ = host_system(mesh, Material())
        cls.base, cls.fixed, cls.mesh = base, fixed, mesh
        geo = DiskGeometry((0., 0.), .0035, .0002, 'top', 1); pm = material(); cls.D = base.mass_diagonal
        cls.dense = {e: body_blocks(mesh, top_face_locator(mesh), fixed, pm, geo, 'quarter', electrical=e, patch=patch, z_order=3)
                     for e in ('voltage', 'open')}
        cls.sparse = {e: build_body(mesh, patch, geo, 'quarter', pm, z_order=3, electrical=e, fixed=fixed, first_dof=3*len(mesh.points))
                      for e in ('voltage', 'open')}

    @staticmethod
    def perm(s):
        """Dense order (tied, then free, each ascending in body DOF numbering) -> sparse positions."""
        return np.r_[np.flatnonzero(s.tied), np.flatnonzero(~s.tied)]

    def test_operators_match_dense(self):
        import cupy as cp
        from traxis.sparse_pzt import BodyGroup
        rng = np.random.default_rng(3)
        for e in ('voltage', 'open'):
            d, s = self.dense[e], self.sparse[e]; p = self.perm(s)
            self.assertLess(abs(s.g[p]-d.g).max(), 1e-12*abs(d.g).max()); self.assertAlmostEqual(s.cap/d.cap, 1., 12)
            for xp in (np, cp):
                grp = BodyGroup([s], self.D, xp); u = rng.standard_normal(len(p)); ud = u[p]
                f = grp.stiffness(xp.asarray(u)); f = f.get() if xp is cp else f
                self.assertLess(abs(f[p]-d.K@ud).max(), 1e-10*abs(d.K@ud).max())
                dvec = np.zeros(len(p)); dvec[s.tied] = self.D[s.gmap[s.tied]]
                a = grp.mass_solve(xp.asarray(u)); a = a.get() if xp is cp else a
                ref = np.linalg.solve(np.diag(dvec[p])+d.M, ud)
                self.assertLess(abs(a[p]-ref).max(), 1e-10*abs(ref).max())


    def test_residuals_and_check(self):
        import cupy as cp
        from traxis.sparse_pzt import BodyGroup, SparseCoupledSlab
        s = self.sparse['open']; u = np.random.default_rng(5).standard_normal(len(s.gmap))
        for xp in (np, cp):
            for it, ok in ((None, True), ((2, 2), False)):
                grp = BodyGroup([s], self.D, xp, it); grp.mass_solve(grp.stiffness(xp.asarray(u)))
                r = grp.residuals(); self.assertEqual(max(r.values()) < 1e-12, ok, (xp.__name__, it, r))
        eta = np.zeros(3*len(self.mesh.points)); imp = np.zeros(30); imp[0] = 1.
        slab = SparseCoupledSlab(self.base, self.fixed, [s], eta)                       # default: check off
        slab.run(1e-9, imp, 30, receivers=(0,)); self.assertEqual(slab.residual_log, [])
        slab.run(1e-9, imp, 30, receivers=(0,), residual_check_every=10, log=lambda m: None)
        self.assertEqual(len(slab.residual_log), 2)
        bad = SparseCoupledSlab(self.base, self.fixed, [s], eta, iterations=(2, 2))
        with self.assertRaises(ArithmeticError):
            bad.run(1e-9, imp, 30, receivers=(0,), residual_check_every=10, log=lambda m: None)


if __name__ == '__main__':
    unittest.main()
