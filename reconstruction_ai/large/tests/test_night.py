"""Rules, eight views and the extra penalty of the night of 2026-12-30."""
import unittest

import numpy as np
import torch

from reconstruction_ai.large import measure, night as N, views as V
from reconstruction_ai.large.core import OPT, PLATE


def table(position=4.4, strict=23., found=94.6, false=4.3, width=3.): return dict(average=dict(position=position, strict=strict, found=found, false_per_100=false, width=width, depth=.06, map_score=.85))


class Rules(unittest.TestCase):
    good = dict(a=0., b=.4, c=1.)

    def j(self, h=good, **k): return N.judged(table(), table(**k), h)

    def test_limits(self):
        self.assertTrue(self.j(position=4.0)['all_held']); self.assertFalse(self.j(position=4.01)['all_held']); self.assertTrue(self.j(strict=28.)['all_held']); self.assertFalse(self.j(position=3., found=93.5)['all_held']); self.assertFalse(self.j(position=3., false=5.4)['all_held'])
        self.assertFalse(self.j(dict(a=1.2), position=3.)['all_held']); self.assertTrue(self.j(position=3., found=84.)['something_is_wrong']); self.assertTrue(self.j(position=float('nan'))['something_is_wrong']); self.assertFalse(self.j(position=3., found=85.)['something_is_wrong'])

    def test_choice(self):
        good, miss = self.j(position=3.9), self.j(position=4.05); T = {N.NOW: table(), N.TUNED: table(position=3.9), N.VIEWS: table(position=4.), N.BOTH: table(position=3.8)}; c = lambda a, b, both, t=T: N.choose(a, b, both, t)
        r = c({N.TUNED: good}, {N.TUNED: good}, {N.TUNED: good}); self.assertEqual((r['chosen'], r['final_test_may_use_it']), (N.TUNED, True))
        r = c({N.TUNED: good}, {N.TUNED: miss}, {N.TUNED: good}); self.assertEqual((r['chosen'], r['final_test_may_use_it']), (N.TUNED, False))
        r = c({N.TUNED: miss}, {N.TUNED: miss}, {N.TUNED: miss}); self.assertEqual((r['chosen'], r['final_test_may_use_it']), (N.NOW, True))
        all_ = {k: good for k in N.SIMPLE[1:]}; self.assertEqual(c(all_, all_, all_)['chosen'], N.TUNED); self.assertEqual(c(all_, all_, all_, dict(T, **{N.BOTH: table(position=3.6)}))['chosen'], N.BOTH)
        r = c({N.TUNED: self.j(dict(a=2.4), position=3.)}, {N.TUNED: good}, {N.TUNED: good}); self.assertEqual(r['chosen'], N.NOW)
        self.assertEqual(c({N.TUNED: good, N.VIEWS: miss}, {N.TUNED: good, N.VIEWS: good}, {N.TUNED: good, N.VIEWS: good})['chosen'], N.TUNED)          # a version that met everything goes before one by judgement

    def test_share(self):
        a, b = map(str, N.SHARES); self.assertEqual(N.pick_share({N.NOW: table(), a: table(4.2), b: table(4.)}), N.SHARES[1]); self.assertEqual(N.pick_share({N.NOW: table(), a: table(4.2), b: table(4., found=90.)}), N.SHARES[0]); self.assertEqual(N.pick_share({N.NOW: table(), a: table(4.2, found=90.), b: table(4., found=90.)}), N.SHARES[0])


class Views(unittest.TestCase):
    def test_same_ways_as_the_symmetries(self):
        from adaptive_ai.setup import symmetries
        s = torch.tensor(np.asarray(OPT.sensors)/PLATE, dtype=torch.float64)
        for (k, f, p), way in zip(symmetries(OPT), V.WAYS):
            self.assertEqual((k, f), way); self.assertLess(float((V.turned_places(s, k, f)[torch.tensor(np.asarray(OPT.tx))]-s[torch.tensor(np.asarray(OPT.tx)[p])]).abs().max()), 1e-9); m = torch.rand(2, 1, 8, 8); self.assertTrue(torch.equal(V.turned_back(V.turned_map(m, k, f), k, f), m))

    def test_a_place_turns_like_the_map(self):
        for k, f in V.WAYS: m = torch.zeros(16, 16); m[3, 10] = 1; y, x = V.turned_map(m, k, f).nonzero()[0].tolist(); q = V.turned_places(torch.tensor([10.5/16, 3.5/16]), k, f)*16; self.assertEqual([x+.5, y+.5], q.tolist())


class Penalty(unittest.TestCase):
    def draw(self, holes, size=128):
        from adaptive_ai.world import coverage
        return coverage(np.asarray([[*h, 1.] for h in holes], float), size).sum(0).clamp(max=1).float()[None]

    def test_right_wrong_and_missing(self):
        H = torch.tensor([[[200., 240., 30.], [330., 250., 20.]]]); p, w, ok = measure.errors(self.draw(H[0].tolist()), H); self.assertTrue(bool(ok.all())); self.assertLess(float(p.max()), .4); self.assertLess(float(w.abs().max()), 1.)
        p, w, ok = measure.errors(self.draw([[206., 240., 30.], [330., 250., 30.]]), H); self.assertAlmostEqual(float(p[0, 0]), 6., delta=.6); self.assertAlmostEqual(float(w[0, 1]), 10., delta=1.)
        p, w, ok = measure.errors(self.draw([[200., 240., 30.]]), H); self.assertEqual(ok[0].tolist(), [True, False]); H[0, 1] = float('nan'); self.assertEqual(measure.errors(self.draw([[200., 240., 30.]]), H)[2][0].tolist(), [True, False])

    def test_it_pulls_the_hole_to_its_place(self):
        H = torch.tensor([[[200., 240., 30.], [float('nan')]*3]]); z = torch.logit(self.draw([[208., 240., 24.]]).clamp(.02, .98)).requires_grad_(); start = float(measure.penalty(z.sigmoid(), H)); o = torch.optim.Adam([z], .1)
        for _ in range(150): L = measure.penalty(z.sigmoid(), H); o.zero_grad(); L.backward(); self.assertTrue(bool(torch.isfinite(z.grad).all())); o.step()
        self.assertGreater(start, 1.); self.assertLess(float(L), .05*start); e = torch.zeros(1, 128, 128, requires_grad=True); q = measure.penalty(e, H); q.backward(); self.assertEqual(float(q), 0.)

    def test_hidden_pairs(self):
        from reconstruction_ai.large.fit import one_hides
        self.assertTrue(one_hides([[0, 0, 20, 1.], [0, 0, 30, 1.]])); self.assertFalse(one_hides([[0, 0, 30, 1.], [0, 0, 30, 1.5]])); self.assertFalse(one_hides([[0, 0, 30, 1.]]))


if __name__ == '__main__': unittest.main()
