"""strip_ends: equivalence with plane_strain_sem.build_strip, shared mesh between free-edge and reference strips."""
import unittest

import numpy as np

from traxis.plane_strain_sem import build_strip
from traxis.strip_ends import build_strip_ends

Z = [0, 1.5e-3, 3.175e-3]; BP = [.15, .2, .3, .35, .45]


class StripEnds(unittest.TestCase):
    def test_equal_layers_reproduce_build_strip(self):
        for notch in (None, (.235, .265, 1.5e-3)):
            a = build_strip(5, 5e-3, Z, breakpoints_x=BP, notch=notch)
            b = build_strip_ends(5, 5e-3, Z, breakpoints_x=BP, notch=notch)
            self.assertTrue(np.array_equal(a.points, b.points)); self.assertEqual(abs(a.K-b.K).max(), 0.)
            self.assertTrue(np.array_equal(a.mass, b.mass)); self.assertTrue(np.array_equal(a.eta, b.eta))

    def test_free_edge_and_reference_share_the_plate_mesh(self):
        free = build_strip_ends(5, 5e-3, Z, breakpoints_x=BP, right_layer_m=0.)
        ref = build_strip_ends(5, 5e-3, Z, breakpoints_x=BP, right_layer_m=1.08)
        self.assertAlmostEqual(free.points[:, 0].max(), .5, 15); self.assertEqual(free.eta[free.points.repeat(2, 0)[:, 0] > 0].max(), 0.)
        n = len(free.points); self.assertTrue(np.array_equal(free.points, ref.points[:n]))   # x-major numbering
        inner = free.points[:, 0] < .5-1e-9; dof = np.flatnonzero(np.repeat(inner, 2))
        self.assertEqual(abs(free.K[dof][:, dof]-ref.K[dof][:, dof]).max(), 0.)
        self.assertTrue(np.array_equal(free.mass[dof], ref.mass[dof])); self.assertTrue(np.array_equal(free.eta[dof], ref.eta[dof]))
        self.assertEqual(free.info['eta_max_left'], ref.info['eta_max_left'])


if __name__ == '__main__':
    unittest.main()
