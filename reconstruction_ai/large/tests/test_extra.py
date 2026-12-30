"""The planned pattern, DAS, finer measuring, all 280 recordings.  python -B -m unittest reconstruction_ai.large.tests.test_extra"""
import unittest

import numpy as np
import torch

from reconstruction_ai.large import das, pattern as Q
from reconstruction_ai.large.core import OPT, T


class Pattern(unittest.TestCase):
    def test_every_variant(self):
        V = Q.variants(); self.assertEqual(len(V), 68); self.assertEqual(len(Q.REST), 24)
        for v in V: L = Q.pattern(**v); self.assertEqual(sorted(int(OPT.und[o]) for o in L), list(range(140))); self.assertTrue(all(OPT.tx[o] < OPT.rx[o] for o in L)); self.assertEqual([(int(OPT.tx[o]), int(OPT.rx[o])) for o in dict.fromkeys((int(OPT.tx[o])*8+int(OPT.rx[o])) for o in L) for o in [next(q for q in L if int(OPT.tx[q])*8+int(OPT.rx[q]) == o)]][:4], [(0, 4), (2, 6), (1, 5), (3, 7)])

    def test_pairs_are_what_the_user_means(self):
        s = np.asarray(OPT.sensors, float); far = lambda p: np.hypot(*(s[p[0]]-s[p[1]])); self.assertTrue(all(abs(far(p)-420*2**.5) < 1e-6 for p in Q.DIAGONAL)); self.assertTrue(all(abs(far(p)-420) < 1e-6 and (s[p[0]] == 250).any() for p in Q.EDGES))


class Das(unittest.TestCase):
    def setUp(self): self.c = dict(gain=1., off=0, after=100, before=200, gap=20, beta=1., clip=0, flat=0., spread=0., direct=0, smooth=8, edge=35., gap_pzt=30., share=0., explained=20., late=0., apart=60., facts_mean=[0.]*5, width=[30.]+[0.]*5, depth=[1.]+[0.]*5, height_1=.1, contrast_1=2., height_2=.1, contrast_2=2.)

    def scan(self, holes, seed=0):
        """Made-up curves: noise that jumps up by 1 when the A0 echo (2 mm per sample) of a hole arrives, and falls slowly."""
        rng = np.random.default_rng(seed); rec = np.flatnonzero(np.asarray(OPT.tx) < np.asarray(OPT.rx)); t = ((das.FAR[das.SENT[rec]]+das.FAR[das.HEARD[rec]])/.6).astype(np.float32); at = (np.arange(das.TIMES)+.5)*das.BIN; l = .1*rng.normal(size=(len(rec), das.TIMES))
        for x, y in holes: k = int(np.argmin(np.hypot(das.XY[:, 0]-x, das.XY[:, 1]-y))); d = at-t[:, k:k+1]; l = l+np.where(d > 0, np.exp(-d/250.), 0.)
        return l.astype(np.float32), t, rec

    def test_finds_made_up_holes(self):
        T = dict(usual=np.zeros((5, das.TIMES)), flat=np.zeros((280, 4096)))
        for H in ([(180., 300.)], [(150., 150.), (340., 330.)]):
            l, t, rec = self.scan(H); P = das.candidates(l, t, rec, self.c, T); self.assertLess(min(np.hypot(P[0]['at'][0]-x, P[0]['at'][1]-y) for x, y in H), 12)
        self.assertEqual(das.candidates(l[:0], t[:0], rec[:0], self.c, T), []); self.assertEqual(das.holes([], self.c), []); self.assertEqual(len(das.holes(P[:1], dict(self.c, height_1=99.))), 0)

    def test_tables(self):
        Z = [dict(zip(('l', 't', 'rec'), self.scan([h], i)), D=np.array([[*h, 30., 1.]])) for i, h in enumerate(((180., 300.), (320., 200.), (250., 360.)))]; T = das.make_tables(Z, self.c); self.assertEqual({k: v.shape for k, v in T.items()}, dict(usual=(5, 200), flat=(280, 4096), typical=(5, 100, 200), scatter=(5, 200)))
        l, t, rec = self.scan([(200., 280.)], 9); self.assertTrue(np.isfinite(das.fit(l, t, rec, T)).all()); self.assertTrue((T['scatter'] > 0).any())

    def test_curves(self):
        """A burst at a known time is seen in the step of that time, and nothing where no echo can be."""
        t = torch.arange(T).float(); y = torch.exp(-((t-700)/40)**2)*torch.cos(.25*(t-700)); u = torch.full((1, 1, 2, 4096), 100.); u[0, 0, 1, 9] = 3000; l, at = das.curves(dict(signals=torch.stack([y, y])[None, None], echo_samples=u)); self.assertEqual(l.shape, (1, das.TIMES)); self.assertEqual(int(np.nanargmax(l)), 70); self.assertTrue(np.isnan(l[0, :9]).all()); self.assertEqual(at[0, 9], 3000)

    def test_discs_and_file(self):
        import tempfile
        from pathlib import Path
        m = das.maps([[[250., 250., 30., 1.5]], []]); self.assertAlmostEqual(float(m['probability'][0].sum())*(500/128)**2, np.pi*225, delta=15); self.assertEqual(float(m['probability'][1].sum()), 0.); self.assertAlmostEqual(float(m['depth'][0, 64, 64]), 1.5, places=5)
        with tempfile.TemporaryDirectory() as d:
            l, t, rec = self.scan([(180., 300.)]); f = Path(d)/'a.pt'; self.assertEqual(das.save(f, [('p', 0, [[180., 300., 30., 1.]], len(rec), l, t, rec)]), 1); z = torch.load(f, weights_only=False)[0]; self.assertLess(np.abs(z['l']-l).max(), .01); self.assertLess(np.abs(z['t']/8.-t).max(), .07)


class Finer(unittest.TestCase):
    def test_perfect_disc(self):
        """On a perfect map the outline is closer than whole cells, and which holes there are doesn't change."""
        from adaptive_ai.score import Truth
        from reconstruction_ai.large.core import CFG
        from reconstruction_ai.large.finer import CHOSEN, judged
        W = {k: [] for k in ('cells', 'finer')}
        for i, w in enumerate((20., 22.5, 25., 30., 35., 40.)):
            D = np.array([[201.3+i, 304.1-i, w, 1.]]); m = das.maps([D.tolist()])
            for k, way in (('cells', None), ('finer', dict(how='outline', level=.5))): e, false, _ = judged(m['probability'][0].numpy(), m['depth'][0].numpy(), Truth(CFG, D.tolist()), way); self.assertEqual(false, 0); W[k].append(e[0])
        self.assertLess(np.mean(W['finer'], 0)[0], np.mean(W['cells'], 0)[0]); self.assertLess(np.max(W['finer']), .6); self.assertEqual(CHOSEN, dict(how='outline', level=.6))

    def test_rule(self):
        from reconstruction_ai.large.extra import LEVELS, finer_verdict
        a = {c: {'35 and 70': dict(width=3.5, position=4., depth=.07, found=90., false_per_100=5.)} for c in LEVELS}; b = lambda **k: {c: {'35 and 70': dict(a[c]['35 and 70'], **k)} for c in LEVELS}
        self.assertTrue(finer_verdict(a, b(width=3.), .5)['used'])
        for k in (dict(width=3.01), dict(width=2., position=4.1), dict(width=2., depth=.08), dict(width=2., found=89.), dict(width=2., false_per_100=6.)): self.assertFalse(finer_verdict(a, b(**k), .5)['used'])

    def test_ten_percent(self):
        from reconstruction_ai.large.extra import within
        q = within({10: dict(a=5.), 20: dict(a=2.), 30: dict(a=2.3), 40: dict(a=2.1), 50: dict(a=2.)}); self.assertEqual((q['enough']['a'], q['smallest_at']['a']), (40, 20))


if __name__ == '__main__': unittest.main()
