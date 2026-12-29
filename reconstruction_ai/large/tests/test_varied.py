"""Random differences between two plates, and the rules of the second training.  python -B -m unittest reconstruction_ai.large.tests.test_varied"""
import contextlib
import copy
import json
from pathlib import Path
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import core, differences as D, fit, retrain as R, unequal, unequal_check as C, varied as V
from reconstruction_ai.large.examples import Batches, Effects, fixed_scan
from reconstruction_ai.large.tests import test_adaptive_again as again
from reconstruction_ai.large.tests.test_large import Free

ranges = core.load_settings()['differences']


class Values(unittest.TestCase):
    def test_ranges_and_mix(self):
        x = V.Draw(core.load_settings(), 'cpu')(20000, torch.Generator().manual_seed(0)); l = x['level']; np.testing.assert_allclose(torch.bincount(l).numpy()/20000, [.4, .4, .2], atol=.015); a, b = x['tested'], x['healthy']; top = lambda v: float(v.abs().max())
        for i in range(3):
            m = l == i; self.assertTrue(.97*ranges['thickness_mm'][i] <= top((a['thickness']-b['thickness'])[m]) <= ranges['thickness_mm'][i]+1e-6); self.assertTrue(.97*ranges['direction'][i] <= top((a['direction']-b['direction'])[m]) <= ranges['direction'][i]+1e-6)
            for k, n in (('strength', 'pzt_strength'), ('delay', 'pzt_delay_us'), ('crosstalk', 'crosstalk'), ('edges', 'edges'), ('pulse', 'pulse')): [self.assertTrue(.97*ranges[n][i] <= top(q[k][m]) <= ranges[n][i]+1e-6) for q in (a, b)]
            self.assertTrue(1 <= float(x['noise'][m].min()) and float(x['noise'][m].max()) <= ranges['noise'][i]+1e-6)
        self.assertGreaterEqual(float(a['crosstalk'].min()), 0); self.assertGreaterEqual(float(a['edges'].min()), 0); self.assertLessEqual(top((a['direction']+b['direction'])/2), .015+1e-6); self.assertLessEqual(top((a['thickness']+b['thickness'])/2), .05+1e-6); self.assertFalse(torch.equal(a['strength'], b['strength'])); self.assertLess(abs(float(np.corrcoef(a['strength'][:, 0, 0], a['strength'][:, 0, 1])[0, 1])), .03)          # S0 and A0 separately

    def test_the_users_ranges(self): self.assertEqual((ranges['mix'], ranges['thickness_mm'][1:], ranges['shared_direction'], ranges['direction'][2], ranges['pzt_strength'][2], ranges['crosstalk'][2], ranges['edges'][2], ranges['on']), ([.4, .4, .2], [.05, .10], .015, .005, .05, .30, .30, False))

    def test_new_values_every_time_and_the_same_for_a_name(self):
        d = V.Draw(core.load_settings(), 'cpu'); g = torch.Generator().manual_seed(0); a, b = d(1, g), d(1, g); self.assertFalse(torch.equal(a['tested']['strength'], b['tested']['strength'])); state = g.get_state(); a, b, c = d(1, g, ('p', 0)), d(1, g, ('p', 0)), d(1, g, ('p', 1)); self.assertTrue(torch.equal(g.get_state(), state) and torch.equal(a['hum'], b['hum'])); self.assertFalse(torch.equal(a['hum'], c['hum']))

    def test_conditions_of_the_tests(self):
        for c in R.CONDITIONS[1:]:
            n = R.numbers('x', c, ranges); m = R.numbers('x', c, ranges); V.fixed(n, 'cpu'); [np.testing.assert_array_equal(n[r][k], m[r][k]) for r in V.ROLES for k in n[r]]
        self.assertIsNone(R.condition(R.NONE, ranges)); self.assertEqual(R.numbers('x', 'thickness 0.10 mm', ranges)['tested']['thickness'], D.own_numbers('x', 'tested', dict(thickness=.1))['thickness']); a, b = (R.numbers('x', f'all {l}', ranges) for l in ('small', 'strong'))
        for l, i in (('small', 0), ('medium', 1), ('strong', 2)):
            for p in range(40): n = R.numbers(f'p{p}', f'all {l}', ranges); e = abs(n['tested']['thickness']-n['healthy']['thickness']); self.assertTrue(ranges['thickness_mm'][i]/2-1e-9 <= e <= ranges['thickness_mm'][i]+1e-9); e = abs(n['tested']['direction']-n['healthy']['direction']); self.assertTrue(ranges['direction'][i]/2-1e-9 <= e <= ranges['direction'][i]+1e-9)
        np.testing.assert_allclose(b['tested']['crosstalk']/a['tested']['crosstalk'], 6); n = R.numbers('x', 'pulse shape', ranges); self.assertEqual((float(np.abs(n['tested']['strength']).max()), n['noise'], float(np.abs(n['hum']).max())), (0, 1., 0)); self.assertNotIn('thickness', n['tested'])


class Rules(unittest.TestCase):
    def test_a_problem_with_the_signs_stops_everything(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(R, 'SIGNS', Path(d)/'SIGN_PROBLEM.txt'), unittest.mock.patch.object(core.Guard, 'check', lambda g, force=False: 'fine'):
            g = R.Guard.__new__(R.Guard); self.assertEqual(g.check(), 'fine'); self.assertEqual(g.check(force=True), 'fine'); R.SIGNS.write_text('x'); self.assertRaisesRegex(core.Stop, 'SIGN_PROBLEM', g.check)

    cell = staticmethod(lambda f, w=0.: {'35': dict(found=f, false_per_100=w)})

    def test_short(self):
        t = lambda om, nm, on, nn: dict(all={'old mix': {'all medium': self.cell(om), R.NONE: self.cell(on)}, 'new mix': {'all medium': self.cell(nm), R.NONE: self.cell(nn)}}); go = lambda *v: R.go_on_after_short(t(*v))['go_on']; self.assertTrue(go(60, 70, 95, 92)); self.assertFalse(go(60, 69.9, 95, 95)); self.assertFalse(go(60, 80, 95, 91.9))

    def test_adaptive(self): t = lambda f, w: dict(all={'new AI': {'all small': self.cell(f, w)}}); self.assertTrue(R.go_on_to_adaptive(t(90, 8))['go_on']); self.assertFalse(R.go_on_to_adaptive(t(89.9, 0))['go_on']); self.assertFalse(R.go_on_to_adaptive(t(99, 8.1))['go_on'])

    def test_steps(self): self.assertEqual(R.steps_that_fit(.28, 15., 2.), 60000); self.assertEqual(R.steps_that_fit(.01, 15., 2.), 60000); n = R.steps_that_fit(.5, 15., 2.); self.assertEqual(n, 60000 if R.TEST_HOURS < .6 else int((9-R.TEST_HOURS)*7.2)*1000); self.assertLessEqual(15+2+R.TEST_HOURS+n*.5/3600, 26)

    def test_mixes(self):
        s = core.load_settings(); a, b = R.mix(s, s, False), R.mix(s, s, True); self.assertTrue(unequal.on(a) and unequal.on(b) and V.on(b)); self.assertFalse(V.on(a)); self.assertNotIn('more_often', a['training']); self.assertEqual(a['C'], b['C']); self.assertEqual(s['limits']['gpu_hours'], 26)

    def test_plates_shown_more_often(self):
        class S: plates = [dict(defects=d) for d in [[[1, 1, 30, 1.5]]]*6+[[[1, 1, 20, .75]]]*2+[[[1, 1, 30, 1.5], [9, 9, 30, 1.5]]]*3+[[[1, 1, 20, .75], [9, 9, 30, 1.5]]]]
        w = fit.more_often(S, list(range(12)), R.mix(core.load_settings(), core.load_settings(), True)); v = np.array([w[i] for i in range(12)]); self.assertAlmostEqual(v.mean(), 1); self.assertTrue((v >= .5).all()); self.assertAlmostEqual((v[6]-.5)/(v[0]-.5), 3); self.assertAlmostEqual((v[11]-.5)/(v[0]-.5), 9); self.assertEqual(fit.more_often(S, [0, 1], core.load_settings()), {})


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Made(unittest.TestCase):
    @classmethod
    def setUpClass(cls): again.Whole.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def scan(self, numbers, who=0):
        """Signals of one scan with given numbers: from varied.py, and from differences.py."""
        P = self.P; o = torch.arange(280, device='cuda'); fx = Effects(self.link.settings, P.unit); x = fx.draw(P, o[:1]*0+who, torch.Generator('cuda').manual_seed(1), torch.tensor([True], device='cuda')); return V.Signals(P)(o[:1]*0+who, 0*o, o, dict(x, differences=V.fixed(numbers))), x

    def test_the_same_as_in_the_first_check(self):
        P = self.P; o = torch.arange(280, device='cuda'); keep = P.signals; w = D.Waves(); size = lambda a, b: float((a-b)[:, :core.T].norm()/b[:, :core.T].norm())
        for sizes in ({}, dict(thickness=.1), dict(direction=.015), dict(edges=.3), dict(crosstalk=.3), {k: v[1] for k, v in D.SIZES.items()}):
            for who in (0, 1): mine, x = self.scan({r: D.own_numbers(P.ids[who], r, sizes) for r in V.ROLES}, who); d = D.Different(P, w); d.sizes = sizes or dict(edges=0.); want = d(o[:1]*0+who, 0*o, o, x); [self.assertLess(size(a, b), .03, (sizes, i)) for i, (a, b) in enumerate(zip(mine, want))]

    def test_many_scans_at_once_are_the_single_scans(self):
        P = self.P; s = R.mix(self.link.settings, core.load_settings(), True); fx = Effects(s, P.unit); who = torch.tensor([0, 1, 2], device='cuda'); x = fx.draw(P, who, torch.Generator('cuda').manual_seed(3), torch.ones(3, dtype=torch.bool, device='cuda')); own = torch.arange(3, device='cuda').repeat_interleave(20); o = torch.randint(280, (60,), device='cuda'); H, H2, B = P.signals(who, own, o, x); cut = lambda v, i: {k: cut(q, i) for k, q in v.items()} if isinstance(v, dict) else v[i:i+1] if torch.is_tensor(v) else tuple(q[i:i+1] for q in v) if isinstance(v, tuple) else v
        for i in range(3): m = own == i; one = P.signals(who[i:i+1], 0*own[m], o[m], cut(x, i)); [torch.testing.assert_close(a[m], b, rtol=1e-3, atol=2e-3) for a, b in zip((H, H2, B), one)]

    def test_every_effect_alone_changes_the_signal(self):
        zero, _ = self.scan(dict(tested={}, healthy={})); size = lambda a, b: float((a-b).norm()/b.norm())
        for k, v in (('strength', .05), ('delay', .05), ('pulse', .06), ('crosstalk', .3), ('edges', .3), ('thickness', .05), ('direction', .005)):
            y, _ = self.scan(dict(tested={k: v}, healthy={})); self.assertGreater(size(y[0], zero[0]), .01, k); self.assertLess(size(y[2], zero[2]), 1e-5, k); (self.assertEqual if k == 'crosstalk' else self.assertGreater)(round(size(y[1], zero[1]), 4), 0 if k == 'crosstalk' else .005, k)
        y, _ = self.scan(dict(tested=dict(strength=np.stack([np.full(8, .05), np.zeros(8)], 1)), healthy={})); z, _ = self.scan(dict(tested=dict(strength=np.stack([np.zeros(8), np.full(8, .05)], 1)), healthy={})); self.assertGreater(size(y[0], z[0]), .02)          # S0 alone is not A0 alone

    def test_off_means_exactly_as_before(self):
        s = copy.deepcopy(self.link.settings); s.pop('differences', None); t = dict(s, differences=dict(ranges, on=False)); a, b = (fixed_scan(self.P, 0, Effects(q, self.P.unit), 'real life', 0) for q in (s, t)); self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])); self.assertNotIn('differences', b[3]); c = fixed_scan(self.P, 0, Effects(R.mix(s, core.load_settings(), True), self.P.unit), 'real life', 0); self.assertIn('differences', c[3]); [torch.testing.assert_close(c[3][k], a[3][k]) for k in ('warmer', 'level', 'late')]          # the older random numbers stay the same
        self.assertNotIn('differences', fixed_scan(self.P, 0, Effects(R.mix(s, core.load_settings(), True), self.P.unit), 'noise only', 0)[3])

    def test_training_batches(self):
        s = R.mix(self.link.settings, core.load_settings(), True); s['training'].update(batch=6, recordings_per_step=60); from reconstruction_ai.large.prepare import Prepare
        prep = Prepare(self.link.prep.scale, s); B = Batches(self.P, prep, s); gen = torch.Generator('cuda').manual_seed(0); rng = np.random.default_rng(0)
        for _ in range(4): obs, maps = B(rng, gen); self.assertTrue(bool(torch.isfinite(obs['signals']).all()) and bool(torch.isfinite(obs['echo_samples']).all())); self.assertIn('base_thickness', B.last['line'])

    def test_whole_plan(self):
        """Every step on made-up plates, with tiny sizes; stops where the rules say so, continues without repeating."""
        f = self.f; s = core.load_settings(); s['training'].update(self.link.settings['training']); old = f/'old'; (old/'adaptive').mkdir(parents=True, exist_ok=True); frozen = copy.deepcopy(self.link.settings); core.save_json(old/'frozen_settings.json', dict(settings=frozen)); import shutil; shutil.copy(self.model, old/'reconstruction.pt'); s['adaptive'] = dict(self.link.settings['adaptive'], measurements=4, tested_random=3, tested_promising=2, noise_versions=6); core.save_json(old/'adaptive/tables.json', dict(fixed_list=list(range(0, 60, 5)))); parts = dict(reconstruction_training=[0, 1, 2, 3], reconstruction_checking=[8], adaptive_training=[4, 5, 6], adaptive_checking=[7, 9]); led = f/'ledger.jsonl'
        from reconstruction_ai.large import adaptive, store, trial
        @contextlib.contextmanager
        def guard(_, task, ledger):
            yield Free()
            with led.open('a') as h: h.write(json.dumps(dict(task=task, seconds=1.))+'\n')
        with unittest.mock.patch.object(R, 'Guard', guard), unittest.mock.patch.object(store.Store, 'part', lambda s_, p, final=False: parts[p]), unittest.mock.patch.object(trial, 'divide', lambda *a: ([0, 1, 2], [3, 8])), unittest.mock.patch.multiple(R, SHORT=2, ROUND=1, FEWEST=1, MOST=4, COUNTS=(10, 35), ADAPTIVE=dict(R.ADAPTIVE, passes=2, draws=1)), unittest.mock.patch.object(R, 'go_on_after_short', lambda t: dict(go_on=True, more_with_medium=10., fewer_without=0.)), unittest.mock.patch.object(R, 'go_on_to_adaptive', lambda t: dict(go_on=True, found=90., false_per_100=0.)), unittest.mock.patch.dict(adaptive.NETWORK_TRAINING, epochs=1), unittest.mock.patch('subprocess.run', side_effect=AssertionError):
            make = lambda: R.Plan(s, f/'varied', f/'ai', old, None, f/'logs', led, .5); make().run(); before = led.read_text(); make().run(); self.assertEqual(led.read_text(), before); r = core.read_json(f/'varied/results/reconstruction_105.json'); self.assertEqual(set(r['table']['all']), set(R.WAYS)); self.assertEqual(set(r['table']['all']['new AI']), set(R.CONDITIONS)); z = core.read_json(f/'varied/results/adaptive_varied/adaptive_checking.json'); self.assertEqual(set(z['senders']['all']['benchmarks']['groups']['all plates']['methods']), {'random', 'fixed list', 'second fixed list', 'uncertainty rule', 'adaptive AI'}); q = json.loads(torch.load(f/'varied/work/reconstruction.pt', weights_only=True)['settings']); self.assertTrue(q['differences']['on'] and unequal.on(q))
        with unittest.mock.patch.object(R, 'Guard', guard): p = R.Plan(s, f/'varied', f/'ai', old, None, f/'logs', led, .5); (f/'varied/work/steps.json').unlink(); self.assertRaisesRegex(R.End, 'at least', p.long, 1e6)


if __name__ == '__main__': unittest.main()
