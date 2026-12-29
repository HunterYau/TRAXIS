"""Preparation 2: nothing hidden, and training takes the same steps as the tests.  python -B -m unittest reconstruction_ai.large.tests.test_honest"""
import contextlib
import copy
import os
import unittest
import unittest.mock

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')          # lets the graphics card calculate exactly the same twice
import numpy as np
import torch

from reconstruction_ai.large import adaptive, core, examples, fit, honest as H, prepare, retrain as R, score, unequal
from reconstruction_ai.large.bad import Check
from reconstruction_ai.large.store import wave_speeds
from reconstruction_ai.large.tests import test_adaptive_again as again, test_unequal
from reconstruction_ai.large.tests.test_large import Free


class Rules(unittest.TestCase):
    def test_old_ais_keep_their_steps(self):
        s = core.load_settings(); self.assertEqual(prepare.steps_version(s), 1); self.assertEqual(prepare.steps_version({}), 1); q = H.nothing_hidden(R.mix(s, s, True)); self.assertEqual(prepare.steps_version(q), 2); self.assertNotIn('one_start_from', q['training']); a, b = copy.deepcopy(q), R.mix(s, s, True); a.pop('preparation'); b['training'].pop('one_start_from'); self.assertEqual(a, b)          # everything else stays the same

    def test_decision(self):
        def go(f=(95, 95), w=(4, 4), h=(1, 1), c='all medium'):
            t = {k: {q: {'35': dict(found=95., false_per_100=4.)} for q in H.TOGETHER} for k in ('hint', 'no hidden values')}; g = {k: {q: 1. for q in H.TOGETHER} for k in t}
            for i, k in enumerate(t): t[k][c] = {'35': dict(found=f[i], false_per_100=w[i])}; g[k][c] = h[i]
            return H.decide(dict(all=t), g)['use_it']
        self.assertTrue(go() and go(f=(95, 90.1)) and go(w=(4, 8.9)) and go(h=(1, 5.9)) and go(f=(95, 50), c='all strong')); self.assertFalse(go(f=(95, 90)) or go(w=(4, 9)) or go(h=(1, 6)) or go(f=(95, 90), c=R.NONE))

    def test_hint_limits(self):
        t = lambda s, f: dict(x={R.NONE: {'10': dict(percent_of_hole_signal=dict(median=s)), '35': dict(found_with=f, found_without=90.)}}); go = lambda *v: H.hint_matters(t(*v))['x']['matters']; self.assertFalse(go(5., 91.9)); self.assertTrue(go(5.1, 90.) and go(0., 92.) and go(0., 88.))


@contextlib.contextmanager
def exact():
    """The graphics card adds numbers in the same order every time. Without it the same program gives slightly different recordings twice, which hides what a comparison looks for."""
    before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(); torch.use_deterministic_algorithms(True, warn_only=True)
    try: yield
    finally: torch.use_deterministic_algorithms(before[0], warn_only=before[1])


def poison(x, change=None):
    """Every true value of the two plates becomes "not a number", or gets `change` added."""
    for k, v in x.items():
        if isinstance(v, dict): poison(v, change)
        elif isinstance(v, tuple): [q.fill_(float('nan')) if change is None else q.add_(change) for q in v if torch.is_tensor(q) and q.is_floating_point()]
        elif torch.is_tensor(v) and v.is_floating_point() and k not in ('group', 'phase'): x[k] = torch.full_like(v, float('nan')) if change is None else v+change


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Same(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_unequal.Correction.setUpClass.__func__(cls)
        cls.two = H.nothing_hidden(R.mix(cls.link.settings, core.load_settings(), True)); cls.two['training'].update(batch=6, recordings_per_step=90)

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def prep(self, s=None): return prepare.Prepare(self.link.prep.scale, s or self.two)

    def batches(self, s=None, n=6, erase=False):
        s = s or self.two; keep = examples.Effects.record; out = []
        def record(fx, H_, D, before, o, own, x, g): y = keep(fx, H_, D, before, o, own, x, g); poison(x, None if erase is True else erase); return y
        with exact(), unittest.mock.patch.object(examples.Effects, 'record', record if erase else keep):          # exact from the start: the tables of the preparation are made in here too
            prep = self.prep(s); B = examples.Batches(self.P, prep, s); rng = np.random.default_rng(5); gen = torch.Generator('cuda').manual_seed(5)
            for _ in range(n): out.append((B(rng, gen)[0], B.last))
        return out, prep

    def test_training_and_tests_give_the_same_corrected_signals(self):
        """The recordings of training examples go through maps_of, as every test and every real plate does."""
        P = self.P; check = Check(self.two['bad_readings'], P.usual_rms); every = torch.arange(280, device='cuda'); nominal = [torch.tensor(wave_speeds()[k], device='cuda', dtype=torch.float32) for k in ('group', 'phase')]; compared = without = 0
        got, prep = self.batches(n=8)
        for obs, last in got:
            for j in range(len(last['who'])):
                raw, base = (torch.zeros(280, core.T, device='cuda') for _ in range(2)); c = last['chosen'][j]; o = last['pick'][j][c]; raw[o], base[o] = last['raw'][j][c], last['base'][j][c]; there = base if bool(last['has'][j]) else None; seen = []
                def spy(*a, **k): r = prep(*a, **k); seen.append((a, r[0])); return r
                spy.left_over = prep.left_over; use = check(raw, there, every) == 0
                with unittest.mock.patch.object(prepare, 'draw_maps', lambda m, q: {k: torch.zeros(len(q['observed']), 2, 2, device='cuda') for k in prepare.KEYS}): prepare.maps_of([None], spy, raw, there, *nominal, [o.tolist()], use)
                a, q = seen[0]; m = last['mask'][j]; self.assertEqual(last['pick'][j][m].tolist(), a[2][0][a[3][0]].tolist())
                if not bool(m.any()): continue
                for k in ('signals', 'echo_samples', 'context'): x, y = obs[k][j][m], q[k][0][q['observed'][0]]; self.assertLess(float((x-y).norm()/y.norm().clamp_min(1e-20)), 2e-3, k)
                compared += 1; without += there is None
        self.assertGreater(compared, 20); self.assertGreater(without, 0)

    def test_true_values_can_be_erased_in_training(self):
        a, _ = self.batches(); b, _ = self.batches(erase=True)
        for (x, _), (y, _) in zip(a, b): [torch.testing.assert_close(x[k], y[k], rtol=1e-3, atol=1e-4) for k in ('signals', 'echo_samples')]
        one = R.mix(self.link.settings, core.load_settings(), True); one['training'].update(batch=6, recordings_per_step=90); good, _ = self.batches(one, 2); bad, _ = self.batches(one, 2, .002); self.assertGreater(max(float((x['echo_samples']-y['echo_samples']).abs().max()) for (x, _), (y, _) in zip(good, bad)), .1)          # the old steps do use them (a change of 0.002 moves the arrival times): this test can see a leak

    def test_true_values_can_be_erased_in_tests_and_for_the_adaptive_ai(self):
        keep = examples.Effects.record
        def record(fx, H_, D, before, o, own, x, g): y = keep(fx, H_, D, before, o, own, x, g); poison(x); return y
        prep = self.prep(); link = copy.copy(self.link); link.settings, link.prep = self.two, prep; got = []
        for r in (keep, record):
            with exact(), unittest.mock.patch.object(examples.Effects, 'record', r):
                rows = score.judge(self.link.models, prep, self.P, self.two, ('real life',), (3, 20), ('all',), 1); healthy = score.judge_healthy(self.link.models, prep, self.P, dict(self.two, healthy_scans=dict(checking=2)), 'checking', (3, 20)); b = adaptive.Bench(link, self.P, [0, 1], case='real life'); self.assertTrue(torch.equal(b.group[0], self.P.group[0]) and torch.equal(b.phase[1], self.P.phase[1])); s = adaptive.Scans(b, [0, 1]); [s.acquire([k, k+1]) for k in (3, 50, 120)]; got.append((rows, healthy, {k: v.clone() for k, v in s.maps().items()}, s.seen.clone()))
        (a, h, m, e), (b, i, n, f) = got; self.assertEqual([r['score'] for r in a], [r['score'] for r in b]); self.assertEqual(h, i); [torch.testing.assert_close(m[k], n[k]) for k in m]; torch.testing.assert_close(e, f)

    def test_only_nominal_speeds_are_told(self):
        fx = examples.Effects(self.two, self.P.unit); raw, base, have, x, *_ = examples.fixed_scan(self.P, 0, fx, 'real life', 0); g, ph = fx.assumed(self.prep(), self.P.group[:1], self.P.phase[:1], x); np.testing.assert_allclose(g[0].cpu(), wave_speeds()['group'], rtol=1e-6); np.testing.assert_allclose(ph[0].cpu(), wave_speeds()['phase'], rtol=1e-6)
        o = have.nonzero()[:12, 0][None]; m = torch.ones_like(o, dtype=torch.bool); self.assertRaises(ValueError, self.prep(), raw[o], base[o], o, m, g, ph, None, (x['slower'], x['late'])); self.assertRaises(ValueError, self.prep(), raw[o], base[o], o, m, g, ph, trust=m)

    def test_speeds_from_the_healthy_scan(self):
        rows = H.speeds(self.prep(), self.P, self.two, core.load_settings()['differences'], ('all medium',), (35, 280), 2); t = H.speeds_table(rows)['all medium']; self.assertGreater(t['280']['all_ten_below_1_percent'], 90); self.assertGreater(t['280']['all_ten_below_1_percent'], t['280']['without_estimating']['all_ten_below_1_percent'])

    def test_the_number_of_starts_does_not_depend_on_the_other_scans(self):
        fx = examples.Effects(self.two, self.P.unit); raw, base, have, x, *_ = examples.fixed_scan(self.P, 1, fx, 'real life', 0); g, ph = self.P.group[:1], self.P.phase[:1]; o = have.nonzero()[:20, 0]; O = torch.stack([o, o]); M = torch.ones_like(O, dtype=torch.bool); M[1, 4:] = False; prep = self.prep(); both, _ = prep(raw[O], base[O], O, M, g.expand(2, -1, -1), ph.expand(2, -1, -1))
        for i, n in ((0, 20), (1, 4)): q = o[:n][None]; one, _ = prep(raw[q], base[q], q, torch.ones_like(q, dtype=torch.bool), g, ph); x, y = both['signals'][i, :n], one['signals'][0]; self.assertLess(float((x-y).norm()/y.norm()), 2e-3)

    def test_results_used_again_change_nothing(self):
        """The waves that are remembered to save time give exactly the numbers of the slow way."""
        a, _ = self.batches(n=4); again = unequal.Unequal.__call__; slow = lambda fx, *v, at=None: again(fx, *v)
        with unittest.mock.patch.object(unequal, 'same', lambda *v: False), unittest.mock.patch.object(unequal.Unequal, '__call__', slow): b, _ = self.batches(n=4)
        for (x, _), (y, _) in zip(a, b): [torch.testing.assert_close(x[k], y[k], rtol=1e-4, atol=1e-5) for k in ('signals', 'echo_samples')]

    def test_an_old_training_is_not_continued(self):
        f = self.f; q = H.nothing_hidden(R.mix(self.link.settings, core.load_settings(), False)); q['training'].update(steps=4, batch=4, recordings_per_step=40); one = H.nothing_hidden(q, 1); fit.train(f/'ai', one, 'mixed', f/'versions', Free(), ([0, 1, 2, 3], [8]), 2, results=f); self.assertTrue((f/'versions/mixed.live.pt').exists())
        with self.assertRaisesRegex(SystemExit, 'preparation 1, now it is 2'): fit.train(f/'ai', q, 'mixed', f/'versions', Free(), ([0, 1, 2, 3], [8]), results=f)
        self.assertEqual(core.read_json(f/'train_mixed.json')['preparation'], 1)


if __name__ == '__main__': unittest.main()
