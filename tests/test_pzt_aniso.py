"""Anisotropic-order PZT element: reduces exactly to the isotropic spectral element."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from examples.q5_pzt_refinement import material
from traxis.pzt_aniso import element_matrices as aniso
from traxis.spectral_piezoelectric import element_matrices as iso
from traxis.tensor_hex import line_rule


def box(p, pz, curved=True):
    g, gz = line_rule(p)[0], line_rule(pz)[0]
    X = np.stack(np.meshgrid(g, g, gz, indexing='ij'), -1).reshape(-1, 3)*[1e-3, 1e-3, 1e-4]
    if curved: X[:, 0] += 2e-5*np.sin(X[:, 1]*2e3)
    return X


class Aniso(unittest.TestCase):
    def test_equal_orders_match_spectral_element(self):
        pm = material()
        for p in (3, 5):
            for a, b in zip(aniso(box(p, p), pm, p, p), iso(box(p, p), pm, p)):
                a, b = np.asarray(a), np.asarray(b)
                self.assertLess(abs(a-b).max(), 1e-12*abs(b).max())

    def test_lower_thickness_order_volume_and_rigid_modes(self):
        pm = material()
        for pz in (2, 3):
            K, M, B, D, v = aniso(box(5, pz), pm, 5, pz)
            n = len(M); X = box(5, pz)
            self.assertLess(abs(v-8e-10)/8e-10, 1e-12)                       # shear map keeps volume
            for c in range(3):
                u = np.zeros(3*n); u[c*n:(c+1)*n] = 1.
                self.assertLess(abs(K@u).max(), 1e-9*abs(K).max())
                self.assertLess(abs(B.T@u).max(), 1e-9*abs(B).max())


if __name__ == '__main__':
    unittest.main()
