"""Real-world differences the AI never practised.  python -B -m unittest reconstruction_ai.large.tests.test_differences"""
import contextlib
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import torch

from reconstruction_ai.large import core, differences as D, glue, store
from reconstruction_ai.large.tests import test_adaptive_again as again
from reconstruction_ai.large.tests.test_large import Free


class Signals(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.w = D.Waves('cpu'); cls.on, cls.off = torch.ones(1, len(cls.w.L)), torch.zeros(1, len(cls.w.L))

    def wave(self, m, L, k=None): return np.exp(-1j*(self.w.k if k is None else k)[m]*L)*np.hanning(807)

    def change(self, R, m, k=None, f=None, t=None): return self.w.change(torch.tensor(R[None], dtype=torch.complex64), float(m), self.w.k if k is None else k, self.on if f is None else f, self.off if t is None else t)[0].numpy()

    def test_thickness_and_direction_move_every_wave_as_calculated(self):
        for m in (0, 1):
            for L in (300., 1100.):
                R = self.wave(m, L); np.testing.assert_allclose(self.change(R, m), R, atol=1e-5)          # no change: the same signal
                for e in (-.0315, .0094): want = self.wave(m, L, self.w.thicker(e)); self.assertLess(np.linalg.norm(self.change(R, m, self.w.thicker(e))-want)/np.linalg.norm(want), .05); np.testing.assert_allclose(self.change(np.ones(807)*self.wave(m, L)/np.hanning(807).clip(1e-9), m, self.w.thicker(e))[200:-200], (want/np.hanning(807).clip(1e-9))[200:-200], atol=.01)          # the small error is only the strength per frequency; for an even strength it is exact
                want = self.wave(m, L*.985); self.assertLess(np.linalg.norm(self.change(R, m, t=-.015*self.w.Lt[None])-want)/np.linalg.norm(want), .05)          # the packet itself is stretched by 1.5% too
        late = (self.w.thicker(.0315)-self.w.k)*1e3/(2*np.pi*self.w.f)*1e6; i = np.argmin(abs(self.w.f-2e5)); self.assertAlmostEqual(late[1, i], -4.9, delta=.1); self.assertLess(abs(late[0, i]), .15)          # us per metre: thicker makes A0 clearly faster, S0 hardly changes

    def test_the_known_wave_numbers_are_those_of_the_dataset(self):
        v = store.wave_speeds(); k = self.w.k; f = self.w.f
        for m in (0, 1):
            for q, khz in enumerate(core.KHZ): i = np.argmin(abs(f-khz*1e3)); w = 2*np.pi*f[i]; self.assertLess(abs(w/k[m, i]/1e3/v['phase'][m][q]-1), .01); self.assertLess(abs(2*np.pi*np.gradient(f)[i]/np.gradient(k[m])[i]/1e3/v['group'][m][q]-1), .02)

    def test_echoes_get_weaker_and_the_direct_wave_does_not(self):
        a, b = (torch.tensor([v], dtype=torch.float32) for v in ([250., 40.], [250., 460.])); f, c = self.w.ways(a, b, None, [.3]*4); at = lambda v, L: float(v[0, int(L/D.STEP)]); self.assertAlmostEqual(at(f, 420), 1, delta=.02); self.assertAlmostEqual(at(f, 500), .7, delta=.02); self.assertAlmostEqual(at(f, 200), 1, delta=.02); self.assertAlmostEqual(at(c, 420)/420, -1, delta=.02)          # straight along y; first echo from the edge behind a PZT after 500 mm
        f, _ = self.w.ways(a, b, None, [0, 0, .3, 0]); self.assertAlmostEqual(at(f, 500), .85, delta=.02)          # only the edge y = 0: one of the two first echoes
        f, c = self.w.ways(a, b, [[250., 250.]], [.3]*4); self.assertAlmostEqual(at(f, 420), 1, delta=.03); self.assertAlmostEqual(at(f, 500), .7, delta=.04); f, c = self.w.ways(a, b, [[400., 250.]], [.3]*4); L = 2*np.hypot(150, 210); self.assertAlmostEqual(at(c, L)/L, (150**2-210**2)/(150**2+210**2), delta=.05)

    def test_reflections_are_counted_right(self):
        def crossings(p, q):
            n = [0]*4
            for ax in (0, 1): lo, hi = sorted((p[ax], q[ax])); [n.__setitem__(2*ax+k % 2, n[2*ax+k % 2]+1) for k in range(-7, 8) if lo < k*500 < hi]
            return n
        r = np.random.default_rng(0)
        for i, (sx, a, sy, b) in enumerate(self.w.images): p, q = r.uniform(1, 499, (2, 2)); self.assertEqual(crossings(p, (sx*q[0]+a, sy*q[1]+b)), self.w.hits[i].int().tolist())

    def test_numbers_of_a_plate(self):
        a, b, c = (D.own_numbers('x', r, dict(thickness=t, edges=.3)) for r, t in (('tested', .1), ('healthy', .1), ('tested', .03))); self.assertNotEqual(a['thickness'], b['thickness']); self.assertAlmostEqual(c['thickness']/a['thickness'], .3); self.assertTrue(.05 <= abs(a['thickness']) <= .1); self.assertTrue((a['edges'] >= .15).all() and (a['edges'] <= .3).all()); self.assertEqual((a['direction'], a['crosstalk'].sum()), (0, 0)); self.assertEqual(len(D.CONDITIONS), 11)

    def test_when_an_effect_matters(self):
        rows = [dict(condition=c, plate=f'p{p}', count=n, draw=0, defects=[[1, 1, 20, .75]], each=[[2., 1., .1] if not (c == 'all large' and p < 1) else None], facts=[0, 0, int(c == 'edges, large' and p < 2)], score=.5, left_over=.1) for c in D.CONDITIONS for p in range(20) for n in D.COUNTS]; s = D.summary(rows, None); self.assertEqual({k for k, v in s['all'].items() if v[35]['matters']}, {'all large', 'edges, large'}); self.assertAlmostEqual(s['all']['all large'][35]['found_change'][0], -5); self.assertEqual(s['20x0.75']['no extra difference'][10]['holes'], 20)


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls): again.Whole.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def test_size_zero_is_the_old_signal_and_every_effect_changes_it(self):
        P = self.P; d = D.Different(P, D.Waves()); fx = adaptive_effects(self.link.settings, P.unit); x = fx.draw(P, torch.tensor([0], device='cuda'), torch.Generator('cuda').manual_seed(1), torch.tensor([True], device='cuda')); o = torch.arange(280, device='cuda'); old = d.plain(torch.tensor([0], device='cuda'), 0*o, o, x); size = lambda a, b: float((a-b).norm()/b.norm())
        def go(**k): d.sizes = k; return d(torch.tensor([0], device='cuda'), 0*o, o, x)
        for a, b in zip(go(thickness=0.), old): self.assertLess(size(a, b), 2e-3)
        for k, (small, large) in D.SIZES.items():
            a, b = go(**{k: small}), go(**{k: large}); [self.assertGreater(size(b[i], old[i]), size(a[i], old[i])) for i in (0, 2)]; self.assertGreater(size(b[0], old[0]), .02)
            if k == 'crosstalk': self.assertTrue(torch.equal(b[1], go(thickness=0.)[1])); self.assertLess(float((b[0]-old[0])[:, 400:].abs().max()), .02*float(d.usual.max())); self.assertAlmostEqual(float((b[0]-go(thickness=0.)[0]).abs().amax(1).div(d.usual[P.glue.freq]).max()), .3, delta=.03)

    def test_whole_run(self):
        with unittest.mock.patch('reconstruction_ai.large.core.Guard', lambda *a: contextlib.nullcontext(Free())), unittest.mock.patch.object(store.Store, 'part', lambda s, p, final=False: {'reconstruction_checking': [8, 9]}[p]), unittest.mock.patch.object(D, 'COUNTS', (10, 35)):
            rows, out = D.main(self.f/'ai', self.f/'work', self.model, self.f, settings=json.loads(json.dumps(self.link.settings)))
        from reconstruction_ai.large import score
        S = store.Store(self.f/'ai'); P = store.Pool(S, [8, 9], 2); from_judge = score.judge(self.link.models, self.link.prep, P, self.link.settings, ('real life',), (10, 35), ('all',), D.DRAWS); mine = [r for r in rows if r['condition'] == 'no extra difference']; self.assertEqual([round(r['score'], 4) for r in mine], [round(r['score'], 4) for r in from_judge]); self.assertEqual(len(rows), 11*len(mine)); self.assertEqual(set(out['all']), set(D.CONDITIONS))


def adaptive_effects(settings, unit):
    from reconstruction_ai.large.examples import Effects
    return Effects(settings, unit)


if __name__ == '__main__': unittest.main()
