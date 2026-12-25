"""Imperfections: right size, own switches, and the same in the healthy and the new recording."""
import unittest

import numpy as np
import torch

from rehearsal import imperfect as I
from rehearsal.common import DT, T
from rehearsal.plates import Plates
from rehearsal.signals import F, H, Maker, load_fit, wavenumber


class ImperfectTests(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.P = Plates('validation'); c.healthy = next(i for i, d in enumerate(c.P.defects) if not len(d)); c.hurt = next(i for i, d in enumerate(c.P.defects) if len(d))

    def test_everything_off_changes_nothing(self):
        for i in (self.healthy, self.hurt):
            for a, b in zip(I.fixed(self.P, i, ()), self.P.fixed(i)): torch.testing.assert_close(a, b, rtol=1e-4, atol=float(b.abs().max())*2e-6)
        a, b = Maker(load_fit()), Maker(load_fit(), shift=np.zeros((8, 2)), thickness=H); torch.testing.assert_close(a.healthy(), b.healthy(), rtol=0, atol=0)

    def test_glue_delays_and_scales_as_asked(self):
        t = torch.arange(T, device='cuda')*DT; x = (torch.exp(-((t-1.5e-4)/2e-5)**2)*torch.cos(2*torch.pi*2e5*t))[None]; v = torch.zeros(1, 8, 5, 2, device='cuda'); v[0, 2, :, 0] = np.log(1.2); v[0, 5, :, 1] = 1e-6; one = torch.tensor([2], device='cuda'); two = torch.tensor([5], device='cuda')
        torch.testing.assert_close(I.glued(x, v, one, two), 1.2*x.roll(5, 1), atol=1e-4, rtol=0); torch.testing.assert_close(I.glued(x, v*0, one, two), x, atol=1e-5, rtol=0)

    def test_scope_rounds_to_256_levels_with_one_range(self):
        a, b = self.P.fixed(self.hurt); room = torch.full((280,), 2., device='cuda'); x, y = I.rounded(a, b, room); step = b.abs().amax(1, keepdim=True)*2/128; k = x/step; torch.testing.assert_close(k, k.round(), atol=2e-3, rtol=0); self.assertLessEqual(float(((y-b)/step).abs().max()), .501); self.assertGreater(float((y-b).abs().max()), 0)

    def test_healthy_plates_stay_unchanged_between_the_two_recordings(self):
        """Without defects and at the same temperature the only difference is what noise, sensor drift and rounding make, so all kinds are the same in both recordings."""
        d = lambda q: float(((q[0]-q[1])/self.P.unit[self.P.freq][:, None]).square().mean().sqrt()); plain = d(self.P.fixed(self.healthy)); self.assertLess(d(I.fixed(self.P, self.healthy, ('glue',))), 1.05*plain); self.assertLess(d(I.fixed(self.P, self.healthy, ('scope',))), 1.6*plain)
        M = Maker(load_fit(), stretch=1.01, shift=np.full((8, 2), 1.), thickness=H*1.03); s = (M.healthy().reshape(28, 5, T)/self.P.unit[None, :, None]).reshape(1, 1, 140, T).half().expand(len(self.P), 2, -1, -1); self.assertLess(d(I.fixed(self.P, self.healthy, ('positions', 'speeds'), dict(healthy=s, new=s))), 1.05*plain)

    def test_moved_sensors_and_thicker_plate_shift_arrivals(self):
        """Two sensors 1 mm further apart: the direct waves arrive later by the distance over the speed. Thicker plate: other wave numbers, exact table for the normal plate."""
        shift = np.zeros((8, 2)); a = Maker(load_fit()); shift[0] = (0, 1.); b = Maker(load_fit(), shift=shift); self.assertAlmostEqual(float(b.xy[0, b.zero, 1]-a.xy[0, a.zero, 1]), 1., places=9); self.assertGreater(float((a.healthy()-b.healthy())[:35].abs().max()), 0); torch.testing.assert_close(a.healthy()[35:], b.healthy()[35:], rtol=0, atol=0)
        for m in ('S0', 'A0'): k, q = wavenumber(m, F, H), wavenumber(m, F, H*1.03); self.assertTrue(np.isfinite(q).all() and (np.diff(q) > 0).all()); self.assertLess(np.abs(q/k-1).max(), .03); self.assertGreater(np.abs(q/k-1).max(), .001)


if __name__ == '__main__': unittest.main()
