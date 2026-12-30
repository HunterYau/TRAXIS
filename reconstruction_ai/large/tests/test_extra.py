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


class Strengths(unittest.TestCase):
    def test_read_at_the_arrival_times(self):
        """A burst at a known time gives its strength to the cells whose echo comes then, and nothing outside the recording."""
        t = torch.arange(T).float(); y = torch.exp(-((t-700)/40)**2)*torch.cos(.25*(t-700)); u = torch.full((1, 1, 2, 4096), 100.); u[0, 0, 0, 5] = 700; u[0, 0, 1, 9] = 3000; E, _ = das.strengths(dict(signals=torch.stack([y, y])[None, None], echo_samples=u)); self.assertAlmostEqual(float(E[0, 0, 5]), 1., places=2); self.assertLess(float(E[0, 0, 6]), .01); self.assertEqual(float(E[0, 1, 9]), 0.)


if __name__ == '__main__': unittest.main()
