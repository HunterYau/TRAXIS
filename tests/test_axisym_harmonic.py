import math
import unittest

import numpy as np

from traxis import axisym_harmonic as ax


def small(recess=None):
    re = ax.segment_edges([0., .002, .004, .01], .002); ze = [0., .0015, .003175]
    return ax.build(re, ze, recess=recess, layer_start=.009, layer_m=.001)


class Rules(unittest.TestCase):
    def test_glj01_exact_to_degree_2n_minus_1(self):
        x, w, D = ax.glj01_rule(5); self.assertTrue(np.all(w > 0)); self.assertEqual(x[0], -1.)
        for k in range(10):
            exact = 2/(k+1)*(k % 2 == 0)+(2/(k+2))*((k+1) % 2 == 0)       # int (1+x) x^k
            self.assertAlmostEqual(float(w@x**k), exact, places=13)
        self.assertTrue(np.allclose(D@x**3, 3*x**2))


class Operator(unittest.TestCase):
    def setUp(self):
        self.m = small(); self.P = self.m.points

    def apply(self, n, U):
        s = self.m.system(n, defect=False); u = np.zeros(s.dofs)
        use = s.red >= 0
        for j in np.flatnonzero(use & (s.coef > 0)): u[s.red[j]] = U[j]
        full = s.expand(u)
        self.assertTrue(np.allclose(full, U, atol=1e-14), 'motion violates the axis conditions')
        return s.K@u, s

    def motion(self, Ur, Ut, Uz):
        U = np.zeros(3*self.m.nodes); U[0::3], U[1::3], U[2::3] = Ur, Ut, Uz; return U

    def test_rigid_motions_have_zero_force(self):
        r, z = self.P[:, 0], self.P[:, 1]; o = np.zeros_like(r)
        cases = [(0, self.motion(o, o, 1+o)), (0, self.motion(o, r, o)),                # z translation, rotation about z
                 (1, self.motion(1+o, -1-o, o)), (1, self.motion(z, -z, -r))]           # x translation, rotation about y
        for n, U in cases:
            f, s = self.apply(n, U); scale = abs(s.K).max()*np.abs(U).max()
            self.assertLess(np.abs(f).max(), 1e-9*scale, f'order {n}')

    def test_constant_strain_patch(self):
        r, z = self.P[:, 0], self.P[:, 1]; o = np.zeros_like(r); U = self.motion(r, o, o)         # eps_rr = eps_tt = 1
        f, s = self.apply(0, U); inner = (r > 1e-9) & (r < .01-1e-9) & (z > 1e-9) & (z < .003175-1e-9)
        dof = s.red[3*np.flatnonzero(inner)]; scale = abs(s.K).max()*.01
        self.assertLess(np.abs(f[dof[dof >= 0]]).max(), 1e-9*scale)

    def test_mass_and_recess(self):
        mass = ax.nodal_weights(self.m); self.assertAlmostEqual(mass.sum()/(2700*.01**2/2*.003175), 1., places=12)
        d = small(recess=(.004, .0015)); md = ax.nodal_weights(d, defect=True)
        self.assertAlmostEqual(md.sum()/(2700*(.01**2/2*.003175-.004**2/2*.0015)), 1., places=12)

    def test_high_order_symmetric_positive(self):
        for n in (0, 1, 2, 7):
            K = self.m.system(n, defect=False).K; self.assertLess(abs(K-K.T).max(), 1e-12*abs(K).max())
            w = np.linalg.eigvalsh(K.toarray()); self.assertGreater(w.min(), -1e-9*w.max())

    def test_point_force_projection_is_virtual_work(self):
        # sum_n c_n f_n . U_n = F . u(x_p) for any cos-family field u = sum_n (U_r cos, U_t sin, U_z cos)
        rng = np.random.default_rng(1); x = np.array([[.0031, .0012, .0021]]); F = np.array([[.3, -1.1, .7]])
        r, th = math.hypot(.0031, .0012), math.atan2(.0012, .0031); e, v = self.m.locate(r, .0021); nd = self.m.elements[e]
        lhs = 0.; u = np.zeros(3)
        for n in range(4):
            U = rng.standard_normal(3*self.m.nodes); f = ax.project_point_forces(self.m, x, F, n)
            lhs += (2*math.pi if n == 0 else math.pi)*f@U
            u += ax.cartesian(v@U[3*nd], v@U[3*nd+1], v@U[3*nd+2], th, n)
        self.assertAlmostEqual(lhs, float(F[0]@u), places=12)

if __name__ == '__main__':
    unittest.main()
