"""Record-slot time labels (traxis.record_time): slot k of SparseCoupledSlab.run holds u^(k+1), i.e. t = (k+1) dt.

1. Independent replay: the CD recurrence is stepped by hand with the slab's own operators (deterministic host kernel,
   CPU bodies, so everything is bitwise reproducible); the recorded probe slot k must equal u^(k+1) bitwise and differ
   from u^k.
2. Analysis labels: a delta recorded in slot k0 (an event at (k0+1) dt) convolved with the burst must put the burst
   envelope peak at (k0+1) dt + 2.5/fc (5-cycle Hann centre) on the burst_response time axis.
Small GPU test (80 x 20 mm layout slab, 60 steps)."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')


class RecordTime(unittest.TestCase):
    def test_labels_helpers(self):
        from traxis.record_time import record_times, with_rest_state
        self.assertTrue(np.array_equal(record_times(3, .5), [.5, 1., 1.5]))
        r = with_rest_state(np.ones((4, 2))); self.assertEqual(r.shape, (5, 2)); self.assertTrue(np.all(r[0] == 0))

    def test_slot_k_is_state_k_plus_1(self):
        import cupy as cp
        from tests.test_layout_slab import LX, LY, H, T, PA, PB, REC
        from traxis.config import Material
        from traxis.layout_slab import build_mesh, host_system
        from traxis.material_config import pzt_material
        from traxis.pzt_receiver import DiskGeometry
        from traxis.sparse_pzt import SparseCoupledSlab, build_body
        mesh = build_mesh(LX, LY, H, T, pzt_patches=[PA, PB], recess=REC)
        base, fixed, _ = host_system(mesh, Material(), defect=True, power_iterations=40, deterministic=True)
        pm, _ = pzt_material(); first = 3*len(mesh.points); bodies = []
        for p, e in ((PA, 'voltage'), (PB, 'open')):
            b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                           first_dof=first); bodies.append(b); first = b.next_dof
        slab = SparseCoupledSlab(base, fixed, bodies, np.zeros(3*len(mesh.points)), body_backend='cpu', iterations=(50, 64))
        dt = .9*base.stable_dt_s*.5; steps = 60; sig = np.zeros(steps); sig[0] = 1.
        probe = int(np.argmin(np.linalg.norm(mesh.points-np.array([.03, 0., T]), axis=1)))
        rec = slab.run(dt, sig, steps, probes=np.array([probe]), receivers=(1,), log=lambda s: None)
        n = slab.n; ns = slab.nh//3; c = cp.zeros(n); u = cp.zeros(n); uo = cp.zeros(n); r = cp.empty(n); states = [cp.asnumpy(u)]
        for k in range(steps):                                     # CD by hand: drive of step k at t_k = k dt
            slab.stiffness(u, r); r *= -1.
            if sig[k] != 0.: slab.force(0, r, -sig[k])
            a = slab.mass_solve(r); un = slab.update(u, uo, a, c, dt*dt); un *= slab.keep; uo, u = u, un; states.append(cp.asnumpy(u))
        S = np.array(states)                                       # S[j] = u^j, the state at t = j dt
        for cc in range(3):
            self.assertTrue(np.array_equal(rec.disp[:, cc, 0], S[1:, probe+cc*ns]))          # slot k == u^(k+1), bitwise
        self.assertFalse(np.array_equal(rec.disp[:, 2, 0], S[:-1, probe+2*ns]))
        self.assertTrue(np.abs(rec.disp[-10:, 2, 0]).max() > 0)

    def test_burst_labels(self):
        from traxis.record_time import burst_response
        dt, fc, k0 = 5e-9, 200e3, 400; h = np.zeros(4000); h[k0] = 1.
        t, y = burst_response(h, dt, fc, taper_s=0.)
        from scipy.signal import hilbert
        tp = t[np.argmax(abs(hilbert(y)))]
        self.assertLess(abs(tp-((k0+1)*dt+2.5/fc)), 1.01*dt)


if __name__ == '__main__':
    unittest.main()
