"""Step 4 (f) known-answer tests: electrical loading (post-processing and in-loop circuit), aluminum damping,
PZT internal damper, thin-bond limit. Small 40 x 40 mm slab with two full PZTs (GPU)."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')


class Postprocessing(unittest.TestCase):
    def test_electrical_factors(self):
        from traxis import electrical_loading as E
        f = np.linspace(1e3, 5e5, 50); Z = 1/(1j*2*np.pi*f*3e-9)+5.
        self.assertTrue(np.array_equal(E.source_factor(Z, 0.), np.ones_like(Z)))
        self.assertTrue(np.allclose(E.receiver_factor(E.load_impedance(f, 0., np.inf), Z), 1.))
        big = abs(E.receiver_factor(E.load_impedance(f, 1e-3, 1e6), Z)); self.assertLess(big.max(), 1e-4)
        h = np.random.default_rng(0).standard_normal((300, 3)); self.assertTrue(np.allclose(E.apply(h, np.ones(601), 1200), h))
        cfg = E.load_config(); self.assertAlmostEqual(cfg['load_capacitance_f'], 115e-12); self.assertEqual(cfg['source_series_ohm'], 50.)

    def test_damping_decay(self):
        from traxis.aluminum_damping import damp_impulse, loss_factor
        eta, log = loss_factor(); self.assertTrue(1e-3 < eta < 1.3e-3, eta)
        t = np.arange(4000)*1e-8; h = np.sin(2*np.pi*2e5*t)
        self.assertTrue(np.array_equal(damp_impulse(h, 1e-8, 2e5, 0.), h))
        a, b = damp_impulse(h, 1e-8, 2e5, eta), damp_impulse(h, 1e-8, 2e5, 4*eta)
        self.assertTrue(np.all(abs(b) <= abs(a)+1e-15) and np.all(abs(a) <= abs(h)+1e-15))
        early, late = slice(0, 400), slice(3600, 4000)
        self.assertGreater(abs(h[late]).max()-abs(b[late]).max(), abs(h[early]).max()-abs(b[early]).max())   # more loss later


class InLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.q5_pzt_refinement import material
        from traxis.config import Material
        from traxis.pzt_receiver import DiskGeometry
        from traxis.rim_patch import build_mesh, host_system
        cls.patches = [dict(c=(.01, .02), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5), dict(c=(.03, .02), R=.0035, P=.005, n_in=1, n_out=2, grade=1.5)]
        cls.mesh = build_mesh(.04, .0025, .003175, cls.patches); cls.pm = material()
        cls.geoms = [DiskGeometry((.01, .02), .0035, .0002, 'top', 1), DiskGeometry((.03, .02), .0035, .0002, 'top', 1)]
        cls.base, _, _ = host_system(cls.mesh, Material(), power_iterations=60); cls.n = 3*len(cls.mesh.points); cls.fixed = np.zeros(cls.n, bool)

    def slab(self, rx='open', bond=None, body_damping=None):
        from traxis.sparse_pzt import SparseCoupledSlab, build_body
        first = self.n; bodies = []
        for g, p, e in zip(self.geoms, self.patches, ('voltage', rx)):
            b = build_body(self.mesh, p, g, 'full', self.pm, z_order=3, electrical=e, fixed=self.fixed, first_dof=first, bond=bond,
                           body_damping=body_damping); bodies.append(b); first = b.next_dof
        return SparseCoupledSlab(self.base, self.fixed, bodies, np.zeros(self.n), iterations=(50, 64))

    def run_(self, s, steps=400, dt=None, **kw):
        dt = dt or .9*s.stable_dt(200); sig = np.zeros(steps); sig[0] = 1.
        return s.run(dt, sig, steps, receivers=(1, 0), **kw), dt

    def test_circuit_identity_and_heavy_load(self):
        ref, dt = self.run_(self.slab())
        ideal = dict(source_series_ohm=0., source_scale=1., loads={1: dict(capacitance_f=0., resistance_ohm=np.inf, scale=1.)})
        got, _ = self.run_(self.slab('voltage'), dt=dt, circuit=ideal)
        self.assertLess(abs(got.volt-ref.volt).max()/abs(ref.volt).max(), 1e-10)         # R_s = 0, cable 0 pF: unchanged
        heavy = dict(ideal, loads={1: dict(capacitance_f=1e-6, resistance_ohm=np.inf, scale=1.)})
        h, _ = self.run_(self.slab('voltage'), dt=dt, circuit=heavy)
        self.assertLess(abs(h.volt[:, 0]).max()/abs(ref.volt[:, 0]).max(), 2e-3)        # huge load capacitance: V -> 0
        rs, _ = self.run_(self.slab(), dt=dt, circuit=dict(source_series_ohm=1e9, source_scale=1.))
        self.assertLess(abs(rs.volt[:, 0]).max()/abs(ref.volt[:, 0]).max(), 1e-3)        # huge source resistance: no drive

    def test_thin_bond_approaches_perfect(self):
        """Band-limited drive (3-cycle Hann, 300 kHz), common dt = 0.9 x the thinnest bond's stable step."""
        from traxis.conforming_bond import load_bond
        slabs = [self.slab()]+[self.slab(bond=load_bond(thickness_m=t, log=None)) for t in (1e-5, 1e-6, 1e-7)]
        dt = .9*min(s.stable_dt(200) for s in slabs); steps = int(12e-6/dt); t = np.arange(steps)*dt
        sig = np.where(t < 1e-5, np.sin(np.pi*t/1e-5)**2*np.sin(2*np.pi*3e5*t), 0.)
        v = [s.run(dt, sig, steps, receivers=(1, 0)).volt[:, 0] for s in slabs]
        errs = [abs(x-v[0]).max()/abs(v[0]).max() for x in v[1:]]
        self.assertTrue(errs[0] > errs[1] > errs[2], errs); self.assertLess(errs[2], 1e-2, errs)
        self.thin_errors = errs; print('thin-bond receiver-voltage error vs perfect (10, 1, 0.1 um):', errs)

    def test_pzt_damper_off_by_default_and_dissipative(self):
        s0 = self.slab(); self.assertIsNone(s0.group.C)
        sd = self.slab(body_damping=dict(quality_factor=100., reference_frequency_hz=3e5)); self.assertIsNotNone(sd.group.C)
        r, dt = self.run_(sd, steps=400, energy_every=10); e = r.energy[1:]
        self.assertTrue(np.all(np.diff(e) <= 1e-12*e.max()))


if __name__ == '__main__':
    unittest.main()
