"""Crosstalk removal and the fine-tuning plan.  python -B -m unittest reconstruction_ai.large.tests.test_tune"""
import copy
import unittest

import numpy as np
import torch

from reconstruction_ai.large import core, crosstalk as X, fit, honest as H, prepare, retrain as R, tune_plan as P, varied
from reconstruction_ai.large.bad import Check
from reconstruction_ai.large.core import DT, FREQ, KHZ
from reconstruction_ai.large.tests import test_honest


class Rules(unittest.TestCase):
    def test_settings(self):
        s = core.load_settings(); q = X.with_crosstalk_removed(s); self.assertEqual(prepare.steps_version(q), 3); self.assertNotIn('crosstalk', s['bad_readings']); a, b = copy.deepcopy(q), H.nothing_hidden(s); a['bad_readings'].pop('crosstalk'); a['preparation'] = b['preparation']; self.assertEqual(a, b); self.assertEqual(X.with_crosstalk_removed(q), q); self.assertNotIn('crosstalk', H.nothing_hidden(s)['bad_readings'])
        self.assertEqual(s['limits']['gpu_hours'], 20)

    def test_limits_of_step_1(self):
        def go(refused=10., now=70., found=68., without=95., with_=94.):
            L = {c: dict(refused=0., broken_found_now_without_crosstalk=70., broken_found=70.) for c in P.TOGETHER}; L['all strong'] = dict(refused=refused, broken_found_now_without_crosstalk=now, broken_found=found); t = {w: {R.NONE: {'35': dict(found=v)}} for w, v in ((P.WITHOUT, without), (P.WITH, with_))}; return P.judge_cross(L, dict(all=t))['go_on']
        self.assertTrue(go()); self.assertFalse(go(refused=10.1) or go(found=67.9) or go(with_=93.9))

    def test_skip(self):
        go = lambda m, s: P.enough_already(dict(all={P.WITH: {'all medium': {'35': dict(found=m)}, 'all strong': {'35': dict(found=s)}}}))['skip']; self.assertTrue(go(92., 85.)); self.assertFalse(go(91.9, 99.) or go(99., 84.9))

    def test_limits_of_step_5(self):
        def go(n=93., w=6., m=85., healthy=1):
            t = lambda a, b, c: {R.NONE: {'35': dict(found=a, false_per_100=b)}, 'all medium': {'35': dict(found=c)}}; return P.judge_tuned(t(95., 4., 80.), t(n, w, m), 1, healthy)['use_new']
        self.assertTrue(go()); self.assertFalse(go(n=92.9) or go(w=6.1) or go(m=84.9) or go(healthy=2)); self.assertTrue(P.judge_tuned({R.NONE: {'35': dict(found=95., false_per_100=4.)}, 'all medium': {'35': dict(found=90.)}}, {R.NONE: {'35': dict(found=95., false_per_100=4.)}, 'all medium': {'35': dict(found=92.)}}, 0, 0)['use_new'])

    def test_random_differences_of_the_gentler_mix(self):
        s = core.load_settings(); s['differences'].update(P.MIX); x = varied.Draw(s, 'cpu')(20000, torch.Generator().manual_seed(0)); n = x['level']; self.assertAlmostEqual(float(x['none'].float().mean()), .25, delta=.02); [self.assertAlmostEqual(float((n == k).float().mean()), v, delta=.02) for k, v in enumerate((.5, .35, .15))]
        o = x['none']; self.assertTrue(bool((n[o] == 0).all()) and bool((x['noise'][o] == 1).all()) and not bool(x['hum'][o].any())); [self.assertFalse(bool(v[o].any())) for q in varied.ROLES for v in x[q].values()]; self.assertTrue(bool(x['tested']['crosstalk'][~o].any()))
        a, b = (varied.Draw(core.load_settings(), 'cpu')(50, torch.Generator().manual_seed(3)) for _ in range(2)); self.assertNotIn('none', a); self.assertTrue(torch.equal(a['hum'], b['hum']))


class Removal(unittest.TestCase):
    """On made-up recordings: noise, a wave that starts when the first real one can and echoes until the end, and crosstalk of any sign, phase and a small delay."""
    @classmethod
    def setUpClass(cls):
        g = np.random.default_rng(0); cls.x = X.Crosstalk(dict(X.WHAT), 'cpu'); cls.o = torch.arange(280); t = np.arange(core.T)*DT; P_ = {k: X.pulse(k, core.T) for k in KHZ}; cls.wire, cls.wave = [], []
        for i in range(280):
            k = KHZ[FREQ[i]]; p = P_[k]*np.exp(1j*g.uniform(-3, 3)); late = g.uniform(-.4, .4)*1e-6; cls.wire.append(g.uniform(-.3, .3)*np.interp(t-late, t, p.real)); start = X.FAR[i]/5700; w = np.interp(t-start, t, P_[k].real, left=0.); cls.wave.append(w+sum(g.uniform(.25, .6)*np.interp(t-start-e, t, P_[k].real, left=0.) for e in np.arange(.7*start, t[-1], 25e-6)))
        put = lambda v: torch.tensor(np.stack(v), dtype=torch.float32); cls.wire, cls.wave = put(cls.wire), put(cls.wave); cls.noise = .004*torch.tensor(g.standard_normal((280, core.T)), dtype=torch.float32)

    def test_what_is_left(self):
        y = self.wave+self.noise; left = (self.x(y+self.wire, self.o)-y).norm(dim=1)/self.wire.norm(dim=1); self.assertLess(float(left.median()), .15); harm = (self.x(y, self.o)-y).norm(dim=1)/y.norm(dim=1); self.assertLess(float(harm.max()), .06); self.assertLess(float(harm.median()), .01)

    def test_only_the_time_before_the_first_wave_is_used(self):
        y = self.wave+self.noise+self.wire; z = y.clone(); z[torch.arange(core.T)[None] >= torch.tensor(self.x.wait)[:, None]] += 5.; torch.testing.assert_close(self.x.part(y, self.o), self.x.part(z, self.o)); self.assertTrue(bool((torch.tensor(self.x.wait)*DT <= torch.tensor(X.FAR)/5900+1e-12).all()))

    def test_check(self):
        """Strong crosstalk alone is no reason to refuse; dead, cut off, noisy and stopped recordings are still found."""
        s = core.load_settings()['bad_readings']; rms = [float(self.wave[FREQ == k].square().mean().sqrt()) for k in range(5)]; old, new = Check(s, rms, device='cpu'), Check(dict(s, crosstalk=dict(X.WHAT)), rms, device='cpu'); base = self.wave+self.noise; y = base+self.wire; self.assertGreater(int((old(y, base, self.o) > 0).sum()), 50); self.assertLess(int((new(y, base, self.o) > 0).sum()), 6)
        bad = lambda v: float((new(v, base, self.o) > 0).float().mean()); self.assertGreater(bad(self.noise*.02+self.wire*.0), .99); self.assertGreater(bad(self.noise*.02+self.wire), .95); cut = lambda v: v.clamp(-.2*v.abs().amax(1, keepdim=True), .2*v.abs().amax(1, keepdim=True)); self.assertGreaterEqual(bad(cut(y)), float((old(cut(base), base, self.o) > 0).float().mean())-.02); self.assertGreater(bad(y+torch.randn_like(y)*y.square().mean().sqrt()), .99); v = y.clone(); v[:, core.T//2:] = 0.; self.assertGreater(bad(v), .95); v = y.clone(); v[:, 100] = float('nan'); self.assertEqual(bad(v), 1.)



class WithoutHiddenValues(test_honest.Same):
    """The checks of test_honest on the graphics card with crosstalk removed (preparation 3) and the gentler mix: the true values can be erased, and training and tests prepare a recording in the same way."""
    @classmethod
    def setUpClass(cls): super().setUpClass(); cls.two = X.with_crosstalk_removed(cls.two); cls.two['differences'].update(P.MIX)

    def test_fine_tuning_starts_only_from_the_planned_ai(self):
        s = copy.deepcopy(self.two); s['training'].update(steps=2, batch=4, recordings_per_step=40, start_from=dict(file=str(core.places(s)['work']/'plates-work/reconstruction.pt'), sha256='0'*64))
        with self.assertRaisesRegex(SystemExit, 'is not the AI'): fit.train(self.f/'ai', s, 'tuned', self.f/'tuned', test_honest.Free(), ([0, 1, 2], [3]), results=self.f/'tuned')


if __name__ == '__main__': unittest.main()
