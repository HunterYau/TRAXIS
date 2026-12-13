"""Test-only step engine (traxis.q5_engine) on a small GPU layout: bitwise and roundoff properties of (i), (g), (h), (j)
and an ME4 sanity check."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
STEPS = 150


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from tests.test_q5_fast_ops import _small
        cls.cp = cp; cls.mesh, cls.hm, cls.base, cls.fixed, cls.bodies = _small()
        cls.eta = np.zeros(3*len(cls.mesh.points)); cls.dt = .9*cls.base.stable_dt_s*.3
        cls.imp = np.zeros(STEPS); cls.imp[0] = 1.; cls.probes = np.array([0, 5, 17])
        cls.kw = dict(probes=cls.probes, residual_check_every=50, log=None)

    def slab(self, fp32=False):
        from traxis.q5_fast_ops import FastSlab, plate_storage
        st = plate_storage(self.mesh, self.hm, defect=True, affine=fp32, fp32=fp32)
        return FastSlab(self.base, self.fixed, self.bodies, self.eta, iterations=(50, 64), det_cg=True, plate=st)

    def engine(self, **kw):
        from traxis.q5_engine import Engine
        fp32 = kw.pop('fp32', False); return Engine(self.slab(fp32), self.bodies, **kw)

    def test_eager_equals_run_fused_and_graph(self):
        for fp32 in (False, True):
            r0 = self.slab(fp32).run_fused(self.dt, self.imp, STEPS, actuator=0, receivers=(1, 0), probes=self.probes, log=lambda m: None)
            e = self.engine(fp32=fp32); o1 = e.member(e.run(self.dt, self.imp, STEPS, **self.kw), 0)
            o2 = e.member(e.run(self.dt, self.imp, STEPS, graph=6, **self.kw), 0)
            for o in (o1, o2):
                self.assertTrue(np.array_equal(o.disp, r0.disp) and np.array_equal(o.volt, r0.volt), f'fp32={fp32}')
            self.assertGreater(abs(r0.volt).max(), 0)

    def test_batched_members_bitwise(self):
        single = {a: self.engine(actuators=(a,)) for a in (0, 1)}
        ref = {a: single[a].member(single[a].run(self.dt, self.imp, STEPS, **self.kw), 0) for a in (0, 1)}
        e = self.engine(actuators=(0, 1, 0)); out = e.run(self.dt, self.imp, STEPS, graph=6, **self.kw)
        for m, a in enumerate((0, 1, 0)):
            o = e.member(out, m)
            self.assertTrue(np.array_equal(o.disp, ref[a].disp) and np.array_equal(o.volt, ref[a].volt), f'member {m}')
        self.assertFalse(np.array_equal(ref[0].volt, ref[1].volt))

    def test_condensed_potential_roundoff(self):
        e0 = self.engine(); e1 = self.engine(condensed=True)
        o0 = e0.member(e0.run(self.dt, self.imp, STEPS, **self.kw), 0); o1 = e1.member(e1.run(self.dt, self.imp, STEPS, **self.kw), 0)
        for k in ('disp', 'volt'):
            a, b = getattr(o0, k), getattr(o1, k); self.assertLess(abs(a-b).max()/abs(a).max(), 1e-9)
        self.assertLess(e1.residuals()['potential'], 1e-12)
        self.assertLess(abs(e1.stable_dt(60)/e0.stable_dt(60)-1), 1e-9)

    def test_dft_matches_fft(self):
        e = self.engine(); top = np.flatnonzero(abs(self.mesh.points[:, 2]-self.mesh.points[:, 2].max()) < 1e-12)[::7]
        ns = len(self.mesh.points); dofs = np.concatenate([top+c*ns for c in range(3)]); bins = [3, 11, 40]
        out = e.run(self.dt, self.imp, STEPS, probes=top, dft=dict(dofs=dofs, bins=bins), log=None)
        hist = out.disp[0].transpose(0, 1, 2).reshape(STEPS, -1)          # (steps, 3*P) in the same c-major order as dofs
        F = np.fft.fft(hist, axis=0)[bins]; X = out.dft[0]
        self.assertLess(abs(X-F).max()/abs(F).max(), 1e-10)

    def test_me4_close_to_cd(self):
        e = self.engine(); o_cd = e.member(e.run(self.dt, self.imp, STEPS, **self.kw), 0)
        m = self.engine(scheme='me4'); o_me = m.member(m.run(self.dt, self.imp, STEPS, **self.kw), 0)
        d = abs(o_cd.disp-o_me.disp).max()/abs(o_cd.disp).max()
        self.assertTrue(np.isfinite(o_me.disp).all()); self.assertLess(d, 5e-2); self.assertGreater(d, 0)

    def test_energy_conserved_undamped_and_graph_boundaries(self):
        for scheme in ('cd', 'me4'):
            e = self.engine(scheme=scheme); e.run(self.dt, self.imp, STEPS, probes=self.probes, damping=False, energy_every=12, log=None)
            E = np.array(e.energies); self.assertGreater(len(E), 5); self.assertLess(abs(E-E[0]).max()/E[0], 1e-10, scheme)
            eager = dict(zip(e.energy_steps, e.energies))
            e.run(self.dt, self.imp, STEPS, probes=self.probes, damping=False, energy_every=12, graph=6, log=None)
            for k, v in zip(e.energy_steps, e.energies):
                self.assertEqual(v, eager[k])

    def test_shorted_receivers_reciprocity(self):
        e = self.engine(actuators=(0, 1), receivers_open=False); out = e.run(self.dt, self.imp, STEPS, probes=self.probes, log=None)
        cap = e.g.cap; ab, ba = out.volt[0][:, 1]*cap[1], out.volt[1][:, 0]*cap[0]
        self.assertLess(abs(ab-ba).max()/abs(ab).max(), 1e-9)


if __name__ == '__main__':
    unittest.main()
