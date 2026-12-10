"""Recess-patch slab mesh and operators (small mesh)."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
T = .003175; REC = dict(c=(.025, 0.), R=.006, depth=.0015, P=.0075, n_in=2, n_out=2)


class RecessSlab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from traxis.recess_slab import build_mesh
        cls.meshes = {p: build_mesh(.05, .025, .0025, T, p, recess=REC) for p in (4, 5)}

    def test_geometry(self):
        from traxis.recess_slab import PointLocator, geometry, line_source
        for p, m in self.meshes.items():
            vol = geometry(m)[1].sum(); vrec = geometry(m, m.recess_elements)[1].sum()
            self.assertLess(abs(vol/(.05*.025*T)-1), 1e-12)
            self.assertLess(abs(vrec/(np.pi*REC['R']**2*REC['depth']/2)-1), 1e-6)     # polynomial circle
            r = np.linalg.norm(m.points[:, :2]-REC['c'], axis=1); on = abs(r-REC['R']) < 1e-9
            self.assertGreater(on.sum(), 0)
            floor = (r < REC['R']-1e-9) & (abs(m.points[:, 2]-REC['depth']) < 1e-12)
            self.assertGreater(floor.sum(), 0)                                        # flat recess floor nodes
            loc = PointLocator(m)
            for x in ([.03, .004, .0016], [.025+.0061*np.cos(1.), .0061*np.sin(1.), 0.], [.01, .02, T]):
                ids, w = loc.weights(x); self.assertLess(abs(w@m.points[ids]-x).max(), 1e-12)
            f = line_source(m, .005, 'S0'); self.assertAlmostEqual(f.sum(), 2*.025, 12)
            self.assertAlmostEqual(line_source(m, .005, 'A0').sum(), 0., 12)

    def test_operator_patch_test_and_defect(self):
        import cupy as cp
        from examples.q5_recess_patch import material
        from traxis.recess_slab import HostOperator
        from traxis.recess_slab import build_mesh
        A = np.array([[1., .3, -.2], [.5, -1., .7], [.1, .4, .9]])*1e-6

        def interior_residual(m):
            op = HostOperator(m, material(), power_iterations=2); P = m.points
            u = (P@A.T).T.ravel(); y = cp.empty(3*len(P)); op.apply(cp.asarray(u), y); y = cp.asnumpy(y)
            inner = ((P[:, 0] > 1e-9) & (P[:, 0] < .05-1e-9) & (P[:, 1] > 1e-9) & (P[:, 1] < .025-1e-9)
                     & (P[:, 2] > 1e-9) & (P[:, 2] < T-1e-9))
            return abs(y[np.tile(inner, 3)]).max()/abs(y).max()
        for p, m in self.meshes.items():
            # Constant-strain patch test. Exact when the layer interface is flat (in-plane curved elements only).
            # With the warped floor interface the elements are curved in 3-D and the kernel's nodal inverse-Jacobian
            # metric terms do not satisfy the discrete metric identities: a small, documented consistency error
            # (Step 1 report: 5-9e-5 of a surface nodal force on the production meshes).
            flat = build_mesh(.05, .025, .0025, T, p, recess=dict(REC, depth=T/2))
            self.assertLess(interior_residual(flat), 1e-10)
            self.assertLess(interior_residual(m), 1e-3)
            op = HostOperator(m, material(), power_iterations=20); ns = len(m.points)
            d = HostOperator(m, material(), keep_elements=~m.recess_elements, power_iterations=20)
            removed = op.info['mass_kg']-d.info['mass_kg']
            self.assertLess(abs(removed/(2700*np.pi*REC['R']**2*REC['depth']/2)-1), 1e-6)
            self.assertTrue(np.all(d.fixed[np.tile(d.mass[:ns] == 1., 3)]))           # inert nodes are fixed

    def test_flat_interface_and_deterministic_kernel(self):
        import cupy as cp
        from examples.q5_recess_patch import material
        from traxis.recess_slab import HostOperator, build_mesh, geometry
        A = np.array([[1., .3, -.2], [.5, -1., .7], [.1, .4, .9]])*1e-6
        with self.assertRaises(ValueError): build_mesh(.05, .025, .0025, T, 5, recess=REC, interface_z=.001)
        default = build_mesh(.05, .025, .0025, T, 5, recess=REC)
        self.assertIsNone(default.interface_z)                                    # warped interface stays the default
        m = build_mesh(.05, .025, .0025, T, 5, recess=REC, interface_z=REC['depth'])
        self.assertLess(abs(geometry(m)[1].sum()/(.05*.025*T)-1), 1e-12)
        self.assertTrue(np.all(np.isclose(m.points[:, 2], 0) | np.isclose(m.points[:, 2], T) | (m.points[:, 2] > 0)))
        P = m.points; u = cp.asarray((P@A.T).T.ravel())
        inner = np.tile((P[:, 0] > 1e-9) & (P[:, 0] < .05-1e-9) & (P[:, 1] > 1e-9) & (P[:, 1] < .025-1e-9)
                        & (P[:, 2] > 1e-9) & (P[:, 2] < T-1e-9), 3)
        ys = {}
        for det in (False, True):
            op = HostOperator(m, material(), power_iterations=2, deterministic=det)
            y = cp.empty_like(u); op.apply(u, y); ys[det] = cp.asnumpy(y)
            self.assertLess(abs(ys[det][inner]).max()/abs(ys[det]).max(), 1e-10)    # exact patch test, flat interface
        self.assertLess(abs(ys[True]-ys[False]).max()/abs(ys[False]).max(), 1e-14)
        x = cp.asarray(np.random.default_rng(0).standard_normal(3*len(P))); y1, y2 = cp.empty_like(x), cp.empty_like(x)
        op.apply(x, y1); op.apply(x, y2); self.assertTrue(bool(cp.all(y1 == y2)))  # bitwise reproducible


if __name__ == '__main__':
    unittest.main()
