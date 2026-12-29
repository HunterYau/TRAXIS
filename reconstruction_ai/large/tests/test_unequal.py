"""Plates of different thickness and rolling direction: the correction.  python -B -m unittest reconstruction_ai.large.tests.test_unequal"""
import copy
import inspect
import unittest

import numpy as np
import torch

from reconstruction_ai.large import calculated, core, differences as D, unequal, unequal_check as C
from reconstruction_ai.large.prepare import Prepare
from reconstruction_ai.large.tests import test_adaptive_again as again


class Numbers(unittest.TestCase):
    def test_two_plates_from_one_sheet(self):
        for k, size in (('one sheet, up to 0.01 mm', .01), ('one sheet, up to 0.03 mm', .03)):
            for p in range(30):
                n = C.numbers(f'p{p}', C.CONDITIONS[k]); a, b = n['tested'], n['healthy']; self.assertTrue(size/2-1e-9 <= abs(a['thickness']-b['thickness']) <= size+1e-9); self.assertAlmostEqual(abs(a['direction']-b['direction']), .001); self.assertAlmostEqual(abs(b['direction']), .01); self.assertLessEqual(abs(b['thickness']), C.COMMON)

    def test_same_numbers_as_in_the_first_check(self):
        for r in ('tested', 'healthy'): self.assertEqual(C.numbers('x', C.CONDITIONS['thickness 0.03 mm'])[r]['thickness'], D.own_numbers('x', r, dict(thickness=.03))['thickness'])

    def test_the_ruler_has_an_error(self):
        c = C.CONDITIONS['thickness 0.10 mm, measured']; self.assertIsNone(C.ruler(C.CONDITIONS['thickness 0.10 mm'])); f = C.ruler(c); e = []
        for p in range(400): n = C.numbers(f'p{p}', c); m, s = f(f'p{p}', 0); e.append(m-float(n['tested']['thickness']-n['healthy']['thickness'])); self.assertEqual(s, .01)
        self.assertAlmostEqual(np.std(e), .01, delta=.0015); self.assertAlmostEqual(np.mean(e), 0, delta=.002)

    def test_verdict(self):
        cell = lambda f, w: {35: dict(found=f, false_per_100=w)}; make = lambda t, d, n: dict(all={'thickness 0.03 mm': dict(new=t), 'direction 0.5%': dict(new=d), 'no extra difference': {'new': n, 'as it was': cell(95., 4)}})
        self.assertTrue(C.verdict(make(cell(90, 8), cell(95, 0), cell(93, 30)))['all_held']); self.assertFalse(C.verdict(make(cell(89.9, 8), cell(95, 0), cell(95, 0)))['all_held']); self.assertFalse(C.verdict(make(cell(95, 8.1), cell(95, 0), cell(95, 0)))['all_held']); self.assertFalse(C.verdict(make(cell(95, 8), cell(95, 0), cell(92.9, 0)))['all_held'])

    def test_off_unless_switched_on(self):
        s = core.load_settings(); self.assertFalse(unequal.on(s)); self.assertTrue(unequal.on(C.with_method(s, unequal.NAME))); self.assertFalse(unequal.on(s))

    def test_true_values_can_not_reach_the_correction(self): self.assertEqual(list(inspect.signature(unequal.Unequal.estimate).parameters)[1:], ['raw', 'base', 'option', 'mask', 'group', 'phase', 'start', 'places', 'thickness', 'alone']); self.assertEqual(list(inspect.signature(unequal.Unequal.alone).parameters)[1:], ['base', 'option', 'mask', 'group'])          # alone: what the healthy recordings themselves say, see test_honest


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Correction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        again.Whole.setUpClass.__func__(cls); cls.q = unequal.Unequal(C.with_method(cls.link.settings, unequal.NAME), 'cuda')
        # the made-up plates have random healthy signals; thickness can only be found in real waves, so they get the simulator's own healthy signals (size 1 on average, as in the dataset)
        g = cls.P.glue; z = np.load(core.HERE/'glue_tables/move.npz'); q = [int(np.flatnonzero(np.isclose(z['burst_hz'], v*1e3))[0]) for v in core.KHZ]; o = torch.arange(280, device='cuda'); g.H[:] = torch.tensor(z['response'].astype(np.complex64), device='cuda'); g.window = torch.ones_like(g.window); g.S = torch.tensor(z['burst_filter'][q].astype(np.complex64), device='cuda')*float(z['scale']); y = g.bursts(g.H[0, g.pair[o]], o)[:, :core.T]; g.S = g.S/torch.stack([y[g.freq == k].square().mean().sqrt() for k in range(5)])[:, None]

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def test_changed_waves_are_those_of_the_check(self):
        g = self.q.shift_; w = g.w; x = torch.tensor([[.05, .007, 0.]], device='cuda', dtype=torch.float64); a = g(x); self.assertLess(float((g(0*x)[:, :, :9]-g.plain).abs().max()/g.plain.abs().max()), 1e-5); z = np.load(core.HERE/'glue_tables/move.npz'); from reconstruction_ai.large.positions import Exact, PAIRS
        X = Exact('cuda').X; H = torch.tensor(z['response'].astype(np.complex64), device='cuda'); s = torch.tensor(core.OPT.sensors, dtype=torch.float32, device='cuda'); p = torch.tensor(PAIRS, device='cuda'); f, c = w.ways(s[p[:, 0]], s[p[:, 1]], None, np.zeros(4)); k = w.thicker(.05/core.THICK); Y = sum(w.change(P, m, k, f, -.007*c) for P, m in ((X[:, 0], 0.), (X[:, 1], 1.), (H-X.sum(1), .5))); o = torch.arange(280, device='cuda')
        mine = self.q.at(o, a[:, :, :1], 0*o, None, None, 3000)[:, 0]; z = torch.zeros(56, 9000, dtype=torch.complex64, device='cuda'); first = np.round(w.f*1800e-6).astype(int); z[:, torch.tensor(first, device='cuda')] = Y; full = torch.zeros(280, 9000, dtype=torch.complex64, device='cuda'); move = np.load(core.HERE/'glue_tables/move.npz'); q = [int(np.flatnonzero(np.isclose(move['burst_hz'], v*1e3))[0]) for v in core.KHZ]; B = torch.tensor(move['burst_filter'][q].astype(np.complex64), device='cuda')*float(move['scale']); full[:, torch.tensor(first, device='cuda')] = Y[self.q.pair]*B[self.q.f]; want = (torch.fft.ifft(full)*9000)[:, :core.T]; got = (mine*self.q._carry(self.q.f, 3000)[:, 0]*self.q.top_); scale = (got.conj()*want).sum()/got.abs().square().sum(); self.assertLess(float((got*scale-want).norm()/want.norm()), .02)

    def test_changes_are_the_slopes(self):
        g = self.q.shift_; x = torch.tensor([[.02, -.004, .003]], device='cuda', dtype=torch.float64); Y = g(x)
        for j, h in enumerate((2e-3, 1e-4, 1e-4)): d = torch.zeros_like(x); d[0, j] = h; s = (g(x+d, False)-g(x-d, False))[:, :, 0]/(2*h); self.assertLess(float((s-Y[:, :, 9+j]).norm()/s.norm()), .03)

    def scan(self, c, draw=0, prep=None, **k): d = C.Plates(self.P, D.Waves()); keep = self.P.signals; self.P.signals = d.set(c); out = C.hole_signal(prep or self.prep(), self.P, self.link.settings, 0, draw, 35, **k); self.P.signals = keep; return out

    def prep(self, how=unequal.NAME): return Prepare(self.link.prep.scale, C.with_method(self.link.settings, how))

    def test_finds_the_difference_and_leaves_the_hole(self):
        c = C.CONDITIONS['both small']; n = C.numbers(self.P.ids[0], c); r, old = self.scan(c), self.scan(c, prep=self.prep('speed')); self.assertAlmostEqual(r['thickness'], n['tested']['thickness']-n['healthy']['thickness'], delta=.005); self.assertAlmostEqual(r['direction'], n['tested']['direction']-n['healthy']['direction'], delta=.0005); self.assertLess(r['left'], .5*old['left']); self.assertLess(abs(r['lost']), .15)

    def test_a_measured_thickness_pulls_the_estimate(self):
        c = C.CONDITIONS['thickness 0.03 mm']; free = self.scan(c); far = self.scan(c, measured=lambda *_: (.1, 1e-5)); vague = self.scan(c, measured=lambda *_: (float('nan'), .01)); self.assertAlmostEqual(far['thickness'], .1, delta=.01); self.assertAlmostEqual(vague['thickness'], free['thickness'], delta=1e-5)

    def test_numbers_can_be_used_again_and_scans_do_not_mix(self):
        from reconstruction_ai.large.examples import fixed_scan
        from reconstruction_ai.large.examples import Effects
        fx = Effects(self.link.settings, self.P.unit); raw, base, have, x, *_ = fixed_scan(self.P, 0, fx, 'real life', 0); g, ph = fx.assumed(self.link.prep, self.P.group[:1], self.P.phase[:1], x); o = have.nonzero()[:20, 0]; O = torch.stack([o, o.flip(0)]); M = torch.ones_like(O, dtype=torch.bool); M[1, 7:] = False; prep = self.prep(); two = lambda v: v.expand(2, -1, -1); A, line = prep(raw[O], base[O], O, M, two(g), two(ph)); B, one = prep(raw[O[:1]], base[O[:1]], O[:1], M[:1], g, ph); self.assertLess(float((A['signals'][:1]-B['signals']).norm()/B['signals'].norm()), .02)
        again_, _ = prep(raw[O], base[O], O, M, two(g), two(ph), given={k: v for k, v in line.items() if k != 'left'}); torch.testing.assert_close(again_['signals'], A['signals']); self.assertEqual(float(A['signals'][1, 7:].abs().max()), 0)
        none, l = prep(raw[O], base[O], O, M, two(g), two(ph), torch.tensor([True, False], device='cuda')); self.assertEqual(float(none['signals'][1, :, 1].abs().max()), 0); self.assertTrue(all(bool(torch.isfinite(v).all()) for v in l.values()))

    def test_arrival_times_follow_the_tested_plate(self):
        prep = self.prep(); o = torch.arange(280, device='cuda')[None]; zero = torch.zeros(1, device='cuda'); g = self.P.group[:1]; line = dict(self.q.numbers(torch.zeros(1, 151, device='cuda'), zero), base_thickness=zero, base_direction=zero); plain = prep.echoes(o, g, zero, zero); torch.testing.assert_close(prep.echoes(o, g, zero, zero, None, line), plain, rtol=1e-4, atol=1e-2); self.assertIs(type(self.link.prep.other), calculated.Calculated)
        t = prep.echoes(o, g, zero, zero, None, dict(line, thickness=zero+.1))-plain; self.assertLess(float(t[:, :, 1].mean()), 5*float(t[:, :, 0].mean())-.5)          # thicker: A0 arrives earlier, S0 hardly changes
        t = prep.echoes(o, g, zero, zero, None, dict(line, direction=zero+.01)); i = int(np.flatnonzero((core.TX == 0) & (core.RX == 2))[0]); cell = 5*64+32; wait = float(prep.wait[prep.freq[i]]); self.assertAlmostEqual(float((t[0, i, 0, cell]-wait)/(plain[0, i, 0, cell]-wait)), .99, delta=.001)          # P1 to P3 lie along x: 1% faster


if __name__ == '__main__': unittest.main()
