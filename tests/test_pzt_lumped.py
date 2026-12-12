"""GLL-lumped PZT body mass (traxis.pzt_lumped) and the off-by-default build_body option."""
import unittest
import warnings
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings('ignore')


def box_element(pxy=5, pz=3, size=(.002, .0015, .0002)):
    """One affine (box) element, node ordering as pzt_aniso.basis (x slowest, z fastest)."""
    from traxis.tensor_hex import line_rule
    gx, gz = line_rule(pxy)[0], line_rule(pz)[0]
    pts = np.array([[(x+1)/2*size[0], (y+1)/2*size[1], (z+1)/2*size[2]] for x in gx for y in gx for z in gz])
    return SimpleNamespace(points_m=pts, hexahedra=[np.arange(len(pts))])


class LumpedMass(unittest.TestCase):
    def setUp(self):
        from traxis.material_config import pzt_material
        self.pm, _ = pzt_material()

    def test_affine_equals_row_sum(self):
        """Affine element: GLL lumping == row sum of the exactly integrated consistent mass; total = rho V."""
        from traxis.pzt_aniso import assemble
        from traxis.pzt_lumped import lumped_diagonal
        m = box_element(); a = assemble(m, self.pm, 5, 3); d = lumped_diagonal(m, self.pm, 5, 3)
        n = len(m.points_m); rows = np.asarray(a.mass[:n, :n].sum(axis=1)).ravel()
        np.testing.assert_allclose(d, rows, rtol=1e-12, atol=0)
        self.assertAlmostEqual(d.sum()/(self.pm.density_kg_m3*.002*.0015*.0002), 1., places=12)
        self.assertTrue(np.all(d > 0))

    def test_build_body_option(self):
        """Default body unchanged (bitwise); 'lumped' gives a diagonal M (with the bond), same K/B/D/C/g/map."""
        from tests.test_layout_slab import LX, LY, H, T, PA, PB, REC
        from traxis.conforming_bond import load_bond
        from traxis.config import Material
        from traxis.layout_slab import build_mesh, host_system
        from traxis.pzt_receiver import DiskGeometry
        from traxis.sparse_pzt import build_body
        mesh = build_mesh(LX, LY, H, T, pzt_patches=[PA, PB], recess=REC)
        base, fixed, _ = host_system(mesh, Material(), defect=True, power_iterations=20)
        bond = load_bond(thickness_m=30e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3, log=None)
        p = mesh.patches[0]; geo = DiskGeometry(p['c'], .0035, .0002, 'top', 1); first = 3*len(mesh.points)
        kw = dict(z_order=3, electrical='voltage', fixed=fixed, first_dof=first, bond=bond)
        ref = build_body(mesh, p, geo, 'half', self.pm, **kw)
        dflt = build_body(mesh, p, geo, 'half', self.pm, body_mass='consistent', **kw)
        lump = build_body(mesh, p, geo, 'half', self.pm, body_mass='lumped', **kw)
        for f in ('K', 'M', 'B', 'D', 'C'):
            self.assertEqual((getattr(ref, f) != getattr(dflt, f)).nnz, 0)
        self.assertNotIn('body_mass', ref.report); self.assertEqual(lump.report['body_mass'], 'lumped')
        off = lump.M - __import__('scipy').sparse.diags(lump.M.diagonal())
        self.assertEqual(abs(off).max(), 0.); self.assertTrue(np.all(lump.M.diagonal() > 0))
        for f in ('K', 'B', 'D', 'C'):
            self.assertEqual((getattr(ref, f) != getattr(lump, f)).nnz, 0)
        for f in ('g', 'gmap', 'tied'):
            np.testing.assert_array_equal(getattr(ref, f), getattr(lump, f))
        # full (unreduced) body: lumped total == consistent total; per node == row sum up to the curved rim elements
        # (the reduced matrices are not comparable: removing symmetry DOFs drops off-diagonal consistent entries)
        from traxis.pzt_aniso import assemble
        from traxis.pzt_lumped import lumped_diagonal
        from traxis.rim_patch import ORDER, conforming_disk
        bm = conforming_disk(mesh, p, geo, 'half', 3); n = len(bm.points_m)
        cm = assemble(bm, self.pm, ORDER, 3).mass[:n, :n]; d = lumped_diagonal(bm, self.pm, ORDER, 3)
        self.assertLess(abs(d.sum()/cm.sum()-1), 1e-12)
        self.assertLess(abs(d/np.asarray(cm.sum(axis=1)).ravel()-1).max(), 1e-5)


if __name__ == '__main__':
    unittest.main()
