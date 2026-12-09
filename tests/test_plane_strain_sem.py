import unittest
import warnings

import numpy as np
from scipy.signal import fftconvolve

from traxis.fourth_lts_research import me4_step
from traxis.plane_strain_sem import build_strip, run, stable_dt
from traxis.time_workload_research import fourth_order_step

warnings.filterwarnings('ignore')


def tiny():
    s = build_strip(5, .01, [0, 3.175e-3], breakpoints_x=[], plate_length=.02, layer_m=.01)
    load = np.zeros(s.dofs); load[2*s.node(0., 3.175e-3)] = 1; load[2*s.node(0., 0.)] = -1
    return s, load


class PlaneStrainTests(unittest.TestCase):
    def test_me4_matches_existing_fourth_order_updates(self):
        s, load = tiny(); self.assertLessEqual(s.dofs, 650)
        dt = .8*stable_dt(s)[0]; n = 25; t = np.arange(n)*dt
        sig = np.sin(2e6*t); sig2 = -4e12*np.sin(2e6*t)
        A = (s.K.multiply(1/s.mass[:, None])).tocsr(); action = lambda x: A@x
        old = np.zeros(s.dofs); u = np.zeros(s.dofs); ref_me4 = []; ref_prod = []
        o2 = old.copy(); u2 = u.copy()
        for j in range(n):
            f = load/s.mass*sig[j]; f2 = load/s.mass*sig2[j]
            old, u = u, me4_step(old, u, dt, 1, action, action, f, f2)
            o2, u2 = u2, fourth_order_step(o2, u2, dt, action, f, f2)
            ref_me4.append(u.copy()); ref_prod.append(u2.copy())
        dofs = np.arange(s.dofs)
        for gpu in (False, True):
            mine, _ = run(s, load, sig, dt, dofs, damping=False, method='me4', signal_second=sig2, use_gpu=gpu)
            for ref in (ref_me4, ref_prod):
                self.assertLess(np.abs(mine[1:]-np.array(ref)).max()/np.abs(ref).max(), 1e-12)

    def test_impulse_convolution_equals_direct_burst(self):
        s, load = tiny(); dt = .9*stable_dt(s)[0]; n = 3000; fc = 300e3; T = 5/fc
        t = np.arange(n)*dt; burst = np.where(t <= T, np.sin(np.pi*t/T)**2*np.sin(2*np.pi*fc*t), 0.)
        rec = [2*s.node(.01, 3.175e-3)]; impulse = np.zeros(n); impulse[0] = 1
        h, _ = run(s, load, impulse, dt, rec); d, _ = run(s, load, burst, dt, rec)
        y = fftconvolve(h[:, 0], burst)[:n+1]
        self.assertLess(np.abs(y-d[:, 0]).max()/np.abs(d).max(), 1e-10)


if __name__ == '__main__':
    unittest.main()
