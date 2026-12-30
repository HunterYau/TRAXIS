"""The adaptive AI with the final reconstruction AI: rules, conditions, random draws, final test.  python -B -m unittest reconstruction_ai.large.tests.test_adaptive_final"""
from pathlib import Path
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import adaptive as ad, adaptive_final as F, benchmarks, core, final_run as L, retrain as R


def rows(name, score, plates=52, draws=5, steps=30, **k):
    step = dict(each=[[1., 1., .1]], false=0, met=True); return [dict(plate=f'p{p}', repeat=d, method=name, score=[score]*steps, steps=[step]*steps, defects=[[100, 100, 30, 1.5]], condition=F.MAIN, senders='all', damaged=True, **k) for p in range(plates) for d in range(draws)]


class Rules(unittest.TestCase):
    def test_what_is_fixed(self):
        self.assertEqual((F.ALL, R.ALL, core.load_settings()['limits']['gpu_hours']), (26., 26., 26)); self.assertEqual((F.MAIN, F.CONDITIONS, F.DRAWS, F.LIST_DRAWS, F.SEEDS, F.CHECKING, F.PASSES), ('all small', ('all small', R.NONE, 'all medium'), 5, 3, (0, 1, 2), 52, (4, 8)))
        self.assertEqual(__import__('hashlib').sha256(F.Final().model.read_bytes()).hexdigest(), F.MODEL_SHA)

    def test_main_opponent_and_version(self):
        self.assertEqual(F.main_opponent({F.OLD: .7, F.NEW: .71, F.RULE: .9}), F.NEW); self.assertEqual(F.main_opponent({F.OLD: .71, F.NEW: .7}), F.OLD); self.assertEqual(F.choose_version(.7, .7001), F.TRAINED); self.assertEqual(F.choose_version(.7, .7), F.EXISTING); self.assertEqual(F.choose_version(.7, .6), F.EXISTING)

    def test_passes(self):
        self.assertEqual(F.passes_that_fit(18., .5, 2.), 8); self.assertEqual(F.passes_that_fit(18., 1., 2.), 6); self.assertEqual(F.passes_that_fit(18., 2., 2.), 3); self.assertLess(F.passes_that_fit(25., 1., 2.), 4)

    def test_only_complete_comparisons_count(self):
        r = rows('random', .5); self.assertIs(F.complete(r), r); [self.assertRaises(F.End, F.complete, bad) for bad in (r[:-1], r[:-1]+r[:1], rows('random', .5, plates=51), rows('random', .5, steps=29), rows('random', float('nan')))]; self.assertAlmostEqual(F.average([dict(plate='a', score=[0.]*30+[1.]*40), dict(plate='a', score=[1.]*30), dict(plate='b', score=[1.]*30)]), .75)

    def test_benchmarks_get_the_main_opponent(self):
        r = [q for n, v in (('random', .3), (F.RULE, .5), (F.OLD, .6), (F.NEW, .55), (F.EXISTING, .7), (F.TRAINED, .8)) for q in rows(n, v)]
        for opponent, less in ((F.OLD, .6), (F.NEW, .55)):
            for chosen, more in ((F.EXISTING, .7), (F.TRAINED, .8)): v = benchmarks.report(F.renamed(r, opponent, chosen)); self.assertAlmostEqual(v['groups']['all plates']['adaptive_AI_minus_fixed_list']['difference'], more-less, places=6)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
    def test_draws_of_a_plate_have_their_own_differences(self):
        s = core.load_settings()['differences']; go = lambda c, *n: F.condition(c, s)(1, None, n); a, b, c = go(F.MAIN, 'x', 0), go(F.MAIN, 'x', 1), go(F.MAIN, 'x', 0); flat = lambda v: torch.cat([torch.as_tensor(np.asarray(q.cpu() if hasattr(q, 'cpu') else q, float)).flatten() for k in sorted(v) for q in (v[k].values() if isinstance(v[k], dict) else [v[k]])]); self.assertTrue(torch.equal(flat(a), flat(c))); self.assertFalse(torch.equal(flat(a), flat(b))); self.assertIsNone(F.condition(F.NONE, s))
        small, medium = flat(a).abs().sum(), flat(go(F.MEDIUM, 'x', 0)).abs().sum(); self.assertGreater(float(medium), float(small))


class FinalTest(unittest.TestCase):
    def test_saved_rows_can_be_read_again(self):
        with tempfile.TemporaryDirectory() as d:
            core.save_json(Path(d)/'x.json', [dict(facts=[1, 0, 0, float('nan')], each=[None])]); r = L.measurable(core.read_json(Path(d)/'x.json')); self.assertTrue(np.isnan(r[0]['facts'][3])); self.assertEqual((r[0]['facts'][:3], r[0]['each']), ([1, 0, 0], [None]))

    def test_it_never_starts_by_itself(self):
        import inspect
        self.assertNotIn('final_run', inspect.getsource(F).split('"""', 2)[2]); self.assertNotIn("'final_test'", inspect.getsource(F).split('"""', 2)[2]); self.assertIn("'--the-user-said-yes'", inspect.getsource(L))

    def test_only_the_hours_may_change(self):
        s = core.load_settings()
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'s.json'; one = lambda **k: (core.save_json(f, dict(s, **k)), L.fingerprint('settings', f))[1]; a = one(); self.assertEqual(a, one(limits=dict(s['limits'], gpu_hours=99))); self.assertNotEqual(a, one(limits=dict(s['limits'], threads=9))); self.assertNotEqual(a, one(healthy_scans={}))

    def test_files_must_be_the_chosen_ones(self):
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(L, 'MODEL_SHA', None):
            t = Path(d); q = L.Test(part='adaptive_training', out=t/'out', home=t/'home', logs=t/'logs'); [f.parent.mkdir(parents=True, exist_ok=True) for f in (q.A/'x', q.R/'x')]; q.model = t/'model.pt'; q.model.write_text('a'); q.das, q.pattern = t/'das.npz', t/'pattern.json'; q.das.write_text('d'); q.pattern.write_text('[]'); (q.A/'selector.pt').write_text('b'); core.save_json(q.A/'tables.json', dict(fixed_list=[1, 2, 3])); core.save_json(q.R/'choice.json', dict(chosen=F.TRAINED, main_opponent=F.OLD))
            self.assertRaisesRegex(F.End, 'not frozen', q.check); z = q.freeze()
            with unittest.mock.patch.object(L, 'MODEL_SHA', z['files']['reconstruction_ai']['sha256']):
                self.assertEqual(q.check()['main_opponent'], F.OLD); (q.A/'selector.pt').write_text('c'); self.assertRaisesRegex(F.End, 'adaptive_ai', q.check); (q.A/'selector.pt').write_text('b'); q.check(); q.das.write_text('e'); self.assertRaisesRegex(F.End, 'das', q.check); q.das.write_text('d'); q.check(); core.save_json(q.done, {}); self.assertRaisesRegex(F.End, 'already done', q.check)


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Recordings(unittest.TestCase):
    """With the final AI and adaptive training plates."""
    @classmethod
    def setUpClass(cls): cls.t = tempfile.TemporaryDirectory(); t = Path(cls.t.name); cls.f = F.Final(home=t/'home', logs=t/'logs'); cls.u = cls.f.setup(None); from reconstruction_ai.large.store import Pool; n = cls.u.S.part('adaptive_training')[:2]; cls.P = Pool(cls.u.S, n, 2)

    @classmethod
    def tearDownClass(cls): cls.t.cleanup()

    def bench(self, plates, draw, differences): return ad.Bench(self.u.link, self.P, plates, case='real life', draw=draw, differences=differences)

    def test_several_draws_in_one_bench(self):
        d = self.u.differences; a = self.bench([0, 1, 0], ['a', 'a', 'b'], d); b, c = self.bench([0, 1], 'a', d), self.bench([0], 'b', d); far = lambda p, q: float((p-q).norm()/q.norm()); [self.assertLess(far(p, q), .002) for p, q in ((a.raw[:2], b.raw), (a.base[:2], b.base), (a.raw[2], c.raw[0]))]          # the same bench twice already differs by 0.0002: rounding on the graphics card
        self.assertGreater(far(a.raw[2], a.raw[0]), .1); self.assertRaises(ValueError, self.bench, [0, 1], ['a'], d)

    def test_conditions_and_mix(self):
        s = self.f.s['differences']; x = {c: self.bench([0], 0, F.condition(c, s)) for c in F.CONDITIONS}; z = x[F.NONE]; far = lambda c: float(((x[c].raw-x[c].base)-(z.raw-z.base)).norm()/z.raw.norm());          # between the two plates: what both share is equally large with small and medium
        self.assertGreater(far(F.MEDIUM), far(F.MAIN)); self.assertGreater(far(F.MAIN), .05); a, b = (self.bench([0], f'labels, noise version {k}', 'settings') for k in (0, 1)); self.assertGreater(float((a.raw-b.raw).norm()/a.raw.norm()), .1)

    def test_nothing_hidden(self):
        """The speeds the AI is told are the same for every draw and condition: those of the nominal plate."""
        s = self.f.s['differences']; x = [self.bench([0], d, F.condition(c, s)) for d, c in ((0, F.NONE), (0, F.MEDIUM), (1, F.MAIN))]; self.assertEqual(self.u.link.prep.version, 3); [self.assertTrue(torch.equal(v.group, x[0].group) and torch.equal(v.phase, x[0].phase)) for v in x[1:]]; self.assertTrue(torch.equal(x[0].group[0], self.P.group[0]))


if __name__ == '__main__': unittest.main()
