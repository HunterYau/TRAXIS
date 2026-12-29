"""The rule for rounded corners.  python -B -m unittest reconstruction_ai.large.tests.test_corners"""
import unittest

import numpy as np

from reconstruction_ai.large import real_corners as C
from reconstruction_ai.large.real_plates import tell


def row(found=.9, false=4., place=5., width=5., depth=.1, plate='P02', n=35): return dict(plate=plate, recordings=n, scans=500, holes=[dict(x=1., y=2., width_mm=30., depth_mm=1.5, found=found, position_error_mm=place, width_error_mm=width, depth_error_mm=depth)], false_holes_per_100_scans=false)


class Rule(unittest.TestCase):
    def test_limits(self):
        go = lambda **k: C.corners([row(), row(plate='P03b')], [row(**k)])['P02']; self.assertFalse(go()['matter']); self.assertTrue(go(found=.85)['matter']); self.assertFalse(go(found=.852)['matter']); self.assertTrue(go(false=9.)['matter']); self.assertFalse(go(false=8.9)['matter']); self.assertFalse(go(found=1., false=0.)['matter'])
        r = go(place=6., width=5.9, depth=.2); self.assertFalse(r['matter']); self.assertEqual(r['holes'][0]['mention'], ['position', 'depth']); self.assertEqual(go(found=0., place=None, width=None, depth=None)['holes'][0]['mention'], [])
        self.assertEqual(C.corners([row(), row(found=.9, n=70)], [row(), row(found=.1, n=70)])['P02']['matter'], False)          # only 35 recordings decide

    def test_two_parts_are_one_test(self):
        g = np.random.default_rng(0); R = []
        for _ in range(50): e = g.uniform(0, 5, 3).tolist() if g.random() < .7 else None; R.append(dict(plate='P02', count=35, defects=[[1., 2., 30., 1.5]], each=[e], found=[e is not None], facts=[0, 0, int(g.integers(3))], score=g.random(), warned=bool(g.integers(2))))
        a, b, both = tell(R[:20]), tell(R[20:]), tell(R); x = C.together(a, b)[0]
        for k, v in both[0].items():
            if k not in ('holes', 'plate'): self.assertAlmostEqual(x[k], v, places=9, msg=k)
        for k, v in both[0]['holes'][0].items(): self.assertAlmostEqual(x['holes'][0][k], v, places=9, msg=k)


if __name__ == '__main__': unittest.main()
