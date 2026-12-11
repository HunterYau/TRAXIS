"""traxis.layout_slab: combined PZT-patch + recess-patch half-symmetric slab. Small 80 x 20 mm layout (GPU).
Thresholds fixed before any Step 5 result: volume 1e-9 (healthy) / 1e-6 (recess, quintic circle); rigid translation
residual 1e-9 of a random-field response; short-circuit reciprocity 1e-8 of the peak."""
import math
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
LX, LY, H, T, DEPTH, RR = .08, .02, .0025, .003175, .0015, .005
PA = dict(c=(.015, 0.), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5); PB = dict(PA, c=(.065, 0.))
REC = dict(c=(.04, 0.), R=RR, depth=DEPTH, P=.0075, n_in=2, n_out=2)


class LayoutSlab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from traxis.config import Material
        from traxis.layout_slab import build_mesh, host_system
        cls.mesh = build_mesh(LX, LY, H, T, pzt_patches=[PA, PB], recess=REC); cls.mat = Material()
        cls.healthy = host_system(cls.mesh, cls.mat, power_iterations=60); cls.defect = host_system(cls.mesh, cls.mat, defect=True, power_iterations=60)

    def test_volume_and_floor(self):
        rho = self.mat.density_kg_m3; vh = self.healthy[2]['mass_kg']/rho; vd = self.defect[2]['mass_kg']/rho
        self.assertLess(abs(vh/(LX*LY*T)-1), 1e-9)
        self.assertLess(abs((vh-vd)/(math.pi*RR**2/2*DEPTH)-1), 1e-6)
        X = self.mesh.X[self.mesh.recess_elements]; self.assertGreater(len(X), 0)
        self.assertLess(abs(X[:, :, 2].max()-DEPTH), 1e-15); self.assertEqual(self.mesh.interface_z, DEPTH)
        self.assertGreater(self.defect[2]['inert_nodes'], 0); self.assertEqual(self.healthy[2]['inert_nodes'], 0)

    def test_rigid_translation(self):
        import cupy as cp
        for base, fixed, info in (self.healthy, self.defect):
            st = base.stiffness.storage; ns = st.ns; y = cp.empty(3*ns); free = cp.asarray(~fixed)
            for comp in (0, 2):                                       # x and z translations respect u_y = 0 on y = 0
                u = cp.zeros(3*ns); u[comp*ns:(comp+1)*ns] = 1.; st._launch(u, y, 1.); y *= free
                ref = cp.empty(3*ns); st._launch(cp.asarray(np.random.default_rng(0).random(3*ns)), ref, 1.)
                self.assertLess(float(abs(y).max()/abs(ref).max()), 1e-9)

    def test_short_circuit_reciprocity(self):
        """Different bonds on A and B (perfect vs 30 um) so the layout is not mirror symmetric; both electrodes
        shorted; charge Q = -C x recorded induced voltage. Y_BA(t) = Y_AB(t) to roundoff."""
        from examples.q5_pzt_refinement import material
        from traxis.conforming_bond import load_bond
        from traxis.layout_slab import frame_eta
        from traxis.pzt_receiver import DiskGeometry
        from traxis.sparse_pzt import SparseCoupledSlab, build_body
        base, fixed, _ = self.defect; pm = material(); n = 3*len(self.mesh.points); first = n; bodies = []
        for p, bond in ((PA, None), (PB, load_bond(thickness_m=30e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3, log=None))):
            b = build_body(self.mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical='voltage', fixed=fixed,
                           first_dof=first, bond=bond); bodies.append(b); first = b.next_dof
        eta = frame_eta(self.mesh.points, LX, LY, .004)
        slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64)); dt = .9*slab.stable_dt(200); steps = 1500
        sig = np.zeros(steps); sig[0] = 1.; cap = slab.group.cap
        ab = slab.run(dt, sig, steps, actuator=0, receivers=(1,), log=lambda m: None).volt[:, 0]*cap[1]
        ba = slab.run(dt, sig, steps, actuator=1, receivers=(0,), log=lambda m: None).volt[:, 0]*cap[0]
        err = abs(ab-ba).max()/abs(ab).max(); print('layout reciprocity error', err)
        self.assertGreater(abs(ab).max(), 0); self.assertLess(err, 1e-8)


if __name__ == '__main__':
    unittest.main()
