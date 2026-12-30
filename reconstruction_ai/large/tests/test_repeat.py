"""Every scan has real-world differences of its own; strict targets; safeguard; the limit of the repeated test.  python -B -m unittest reconstruction_ai.large.tests.test_repeat"""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from reconstruction_ai.large import adaptive as ad, adaptive_final as F, core, examples, final_run, honest, repeat as Q, retrain as R, safeguard as G, score
from reconstruction_ai.large.varied import ROLES

KEYS = ('thickness', 'direction', 'strength', 'delay', 'crosstalk', 'edges', 'pulse')


class Sets(unittest.TestCase):
    """All tests take their differences from one function, and it uses plate AND number of the scan."""
    def setUp(self): self.seen = []; keep = R.numbers, R.fixed; self.s = core.load_settings()['differences']; R.numbers = lambda *a: self.seen.append(a[0]) or keep[0](*a); R.fixed = lambda v: v; self.addCleanup(lambda: [setattr(R, k, v) for k, v in zip(('numbers', 'fixed'), keep)])

    def test_every_scan_has_its_own_values(self):
        for level in ('all small', 'all medium', 'all strong', 'thickness 0.03 mm', 'noise and mains hum'):
            go = R.condition(level, self.s); a = [go(1, None, ('p', k)) for k in range(30)]; b = go(1, None, ('p', 0)); c = go(1, None, ('q', 0)); flat = lambda v: np.concatenate([np.ravel(np.asarray(v[r][k], float)) for r in ROLES for k in KEYS if k in v[r]]+[np.ravel(v.get(k, 0.)) for k in ('noise', 'hum')]); V = np.stack([flat(v) for v in a]); self.assertEqual(len(np.unique(V, axis=0)), 30); self.assertTrue(np.array_equal(V[0], flat(b))); self.assertFalse(np.array_equal(V[0], flat(c)))

    def test_every_kind_of_value_changes(self):
        go = R.condition('all medium', self.s); a, b = (go(1, None, ('p', k)) for k in (0, 1))
        for r in ROLES:
            for k in KEYS: self.assertFalse(np.array_equal(a[r][k], b[r][k]), k)
        self.assertNotEqual(a['noise'], b['noise']); self.assertFalse(np.array_equal(a['hum'], b['hum']))

    def test_one_function_for_all(self): self.assertIs(F.condition, R.condition); self.assertIs(final_run.condition, R.condition); self.assertIs(Q.condition, R.condition)


class Reading(unittest.TestCase):
    def test_strict_targets(self):
        D = [[0, 0, 20, 1.], [100, 0, 40, 2.]]; good = [[3., 2., .2], [1., 4., .1]]; t = lambda e=good, f=0, d=.8: G.targets(D, e, f, d); self.assertTrue(all(t().values()))
        for k, v in {'no false hole': t(f=1), 'position': t([[3.1, 0, 0], good[1]]), 'width': t([[0, 2.1, 0], good[1]]), 'depth': t([[0, 0, .21], good[1]]), 'Dice': t(d=.79)}.items(): self.assertEqual([q for q in G.NAMES if not v[q]], [k]); self.assertFalse(v[G.ALL])
        v = t([None, good[1]]); self.assertEqual((v['all holes found'], v['position'], v['width'], v['depth'], v[G.ALL]), (False, None, None, None, False))

    def test_shares_and_two_holes(self):
        one = dict(plate='a', defects=[[0, 0, 30, 1.]], errors=[0, .1], facts=[0, 0, 0]); two = dict(one, plate='b', defects=[[0, 0, 30, 1.], [90, 0, 30, 1.]]); ok = [1., 1., .1]; g = G.groups([dict(one, each=[ok]), dict(one, each=[None]), dict(two, each=[ok, ok]), dict(two, each=[ok, None]), dict(two, each=[ok, [9., 1., .1]]), dict(two, each=[None, None])])
        self.assertEqual((g['two-hole plates']['both found'], g['two-hole plates']['only one found'], g['two-hole plates']['none found']), (50., 25., 25.)); self.assertEqual((g['two-hole plates']['position'], g['two-hole plates']['fails most'], g['one-hole plates']['all holes found'], g['all plates']['scans']), (50., 'all holes found', 50., 6)); self.assertEqual(g['two-hole plates'][G.ALL], 25.)

    def test_the_same_as_the_program_calls_met(self):
        """On the saved results of the 105 checking plates."""
        f = sorted((core.places(core.load_settings())['work']/'varied_4/work/fine_tuned').glob('*small*.json')); self.assertTrue(f); rows = [r for q in f for r in core.read_json(q)]; self.assertEqual(len(rows), 630); self.assertEqual([r for r in rows if G.of_row(r)[G.ALL] != r['met'] and min(abs(1-r['errors'][1]-.8), *(min(abs(e[0]-3), abs(e[1]-.1*d[2]), abs(e[2]-.2)) for e, d in zip(r['each'], r['defects']) if e)) > 1e-5], [])

    def test_safeguard(self):
        self.assertEqual((G.FEWEST, G.answer('maps', 24)['maps'], G.answer('maps', 25)['maps']), (25, None, 'maps')); a = G.answer('maps', 6, 7); self.assertEqual((a['status'], a['maps']), ('not enough recordings', None)); self.assertEqual(G.answer('maps', 7, 7)['maps'], 'maps'); v = lambda f, w=0: dict(found=f, false_per_100=w); self.assertEqual(G.smallest(dict(a={3: v(70), 5: v(85), 7: v(79), 10: v(80, 10), 12: v(90)})), 10); self.assertEqual(G.smallest(dict(a={3: v(90), 5: v(90)}, b={3: v(90, 11), 5: v(90)})), 5); self.assertIsNone(G.smallest(dict(a={3: v(90), 5: v(79)})))

    def test_only_good_recordings_count(self): u = torch.tensor([True, False, True, True]); self.assertEqual((score.used(u, [0, 1, 2]), score.used(None, [0, 1, 2]), score.used(u, [])), (2, 3, 0))

    def test_limit(self):
        rows = lambda n: [dict(false_defects=int(k < n)) for k in range(500)]; go = lambda new, old=(20, 20, 20, 20): Q.verdict({Q.OLD: dict(zip(Q.LEVELS, map(rows, old))), Q.NEW: dict(zip(Q.LEVELS, map(rows, new)))})['stays']; self.assertTrue(go((10, 10, 10, 99))); self.assertFalse(go((11, 0, 0, 0)) or go((0, 0, 11, 0)) or go((6, 0, 0, 0), (0, 0, 0, 0)) or go((0, 0, 9, 0), (0, 0, 3, 0))); self.assertTrue(go((5, 5, 5, 99), (0, 0, 0, 0))); self.assertTrue(go((10, 0, 0, 0), (5, 0, 0, 0)))          # of 500 scans: 10 are 2 per 100, 5 are 1 per 100


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.t = tempfile.TemporaryDirectory(); t = Path(cls.t.name); cls.q = Q.Repeat(home=t/'h', logs=t/'l'); cls.S = cls.q.store(); from reconstruction_ai.large.store import Pool; n = cls.S.part('adaptive_training')[:2]; cls.P = Pool(cls.S, n, 2)

    @classmethod
    def tearDownClass(cls): cls.t.cleanup()

    def scan(self, ai, k, level='all medium'): s = self.q.ai(ai)[2]; fx = examples.Effects(s, self.P.unit); fx.varied = R.condition(level, self.q.s['differences']); return examples.fixed_scan(self.P, 0, fx, 'real life', k)

    def test_all_ais_and_methods_get_the_same_recordings(self):
        far = lambda a, b: float((a-b).norm()/b.norm()); a, b, c = self.scan(Q.OLD, 0), self.scan(Q.NEW, 0), self.scan(Q.NEW, 1); [self.assertLess(far(a[j], b[j]), .002) for j in (0, 1)]; [self.assertGreater(far(c[j], b[j]), .1) for j in (0, 1)]; [self.assertTrue(torch.equal(a[3]['differences'][r][k], b[3]['differences'][r][k])) for r in ROLES for k in KEYS]
        f = F.Final(home=Path(self.t.name)/'f', logs=Path(self.t.name)/'g'); u = f.setup(None); x = ad.Bench(u.link, self.P, [0], case='real life', draw=0, differences=F.condition('all medium', f.s['differences'])); self.assertLess(far(x.raw[0], b[0]), .002)          # the adaptive comparison takes them from the same place

    def test_healthy_scans(self):
        P = self.P; old = P.fixed; P.fixed = dict(old, healthy_scans=dict(old['healthy_scans'], **{f'repeat {k}': Q.own_places('repeat', k, self.q.s) for k in range(3)})); s = self.q.ai(Q.NEW)[2]; fx = examples.Effects(s, P.unit); fx.varied = R.condition('all small', self.q.s['differences'])
        try: x = [examples.healthy_scan(P, 'repeat', k, fx, 'real life') for k in (0, 1, 2)]
        finally: P.fixed = old
        for a, b in ((0, 1), (1, 2)):
            for r in ROLES: [self.assertFalse(torch.equal(x[a][5]['differences'][r][k], x[b][5]['differences'][r][k])) for k in KEYS]
            self.assertFalse(torch.equal(x[a][5]['glue'][0], x[b][5]['glue'][0])); self.assertFalse(torch.equal(x[a][5]['new']['position'], x[b][5]['new']['position'])); self.assertGreater(float((x[a][0]-x[b][0]).norm()/x[b][0].norm()), .1)

    def test_glue_and_positions_of_checking_plates_stay_and_of_training_plates_change(self):
        from reconstruction_ai.large.store import Pool
        a, b = self.scan(Q.NEW, 0)[3], self.scan(Q.NEW, 1)[3]; self.assertFalse(torch.equal(a['glue'][0], b['glue'][0])); P = Pool(self.S, self.S.part('adaptive_checking')[:1], 1); fx = examples.Effects(self.q.ai(Q.NEW)[2], P.unit); a, b = (examples.fixed_scan(P, 0, fx, 'real life', k)[3] for k in (0, 1)); self.assertTrue(torch.equal(a['glue'][0], b['glue'][0]) and torch.equal(a['new']['position'], b['new']['position']))


if __name__ == '__main__': unittest.main()
