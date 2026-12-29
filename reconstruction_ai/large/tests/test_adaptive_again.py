"""The second round of the adaptive AI: conditions, mix of the practice scans, plan.  python -B -m unittest reconstruction_ai.large.tests.test_adaptive_again
The whole script on made-up plates: TRAXIS-ai/logs/adaptive_real_life/tiny.py."""
import inspect
import json
from pathlib import Path
import re
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import adaptive, adaptive_again as A, adaptive_night as N, fit, store
from reconstruction_ai.large.core import load_settings
from reconstruction_ai.large.tests.test_glue_and_linux import GLUE, world
from reconstruction_ai.large.tests.test_large import Free


class Plan(unittest.TestCase):
    def setUp(self): p = unittest.mock.patch.multiple(N, **A.OWN); p.start(); self.addCleanup(p.stop)

    def test_limits_and_steps(self):
        self.assertEqual((N.LIMIT, N.ALL), (2.5, 14.)); self.assertLessEqual(A.left('prepare'), 2.5); self.assertEqual(set(re.findall(r"go\((?:f?'[^']+'), '([a-z-]+)'", inspect.getsource(A.main))), {'prepare', 'labels', 'train', 'compare'}); s = load_settings()['adaptive']; self.assertEqual((s['folder'], s['passes'], s['draws'], s['real_life_share'], s['hidden_healthy_scan'], tuple(s['seeds'])), (A.FOLDER, A.PASSES, A.DRAWS, A.SHARE, A.HIDDEN, A.SEEDS))
        self.assertEqual({f"{A.FOLDER.replace('_', ' ')} {q}" for q in ('prepare', 'labels', 'train', 'compare')}, {f'adaptive {q}' for q in N.STEPS})          # the names in the list of GPU hours

    def test_only_the_hours_of_this_round_count(self):
        rows = [dict(task=t, seconds=3600.*h) for t, h in (('adaptive prepare', 1.), ('adaptive labels', 2.), ('adaptive real life prepare', .1), ('adaptive real life train', .2), ('adaptive real life train', .2), ('trial', 3.))]
        with unittest.mock.patch.object(N, 'rows', lambda: rows): self.assertAlmostEqual(N.used(), .5); self.assertAlmostEqual(N.ledger(), 6.5); self.assertAlmostEqual(N.used(('labels',)), 2.)

    def test_stops_before_a_step_if_the_rest_does_not_fit(self):
        with unittest.mock.patch.object(N, 'used', lambda: 2.5-A.left('labels')+.01), unittest.mock.patch.object(N, 'run', side_effect=AssertionError('started')): self.assertRaisesRegex(N.End, 'GPU hours are left', A.go, 'labels', 'labels')
        with unittest.mock.patch.object(N, 'used', lambda: 2.5-A.left('labels')-.01), unittest.mock.patch.object(N, 'run') as run: A.go('labels', 'labels'); run.assert_called_once()


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory(); t = cls.f = Path(cls.t.name); cls.quiet = unittest.mock.patch('builtins.print'); cls.quiet.start()
        plates = [(f't{i}', 'train', [[120+22*i, 330-9*i, 30, 1.5]]) for i in range(8)]+[('v0', 'validation', [[250, 60, 30, 1.5]]), ('v1', 'validation', [[440, 200, 40, 2.]])]; h = world(t, plates); cls.s = load_settings(**{**GLUE, 'split.real_test_plates.holes_mm': [], 'adaptive.measurements': 5, 'adaptive.tested_random': 3, 'adaptive.tested_promising': 2, 'adaptive.passes': 2, 'adaptive.draws': 2}); store.convert_plates(t/'ai', t/'TRAXIS-dataset', [h], 'main', t/'TRAXIS-extras/glue_parts'); store.check(t/'ai', cls.s); store.split(t/'ai', cls.s)
        cls.model = fit.train(t/'ai', cls.s, 'x', t/'work', Free(), ([0, 1, 2, 3], [8]), results=t); S = store.Store(t/'ai'); cls.P = store.Pool(S, range(4, 10), 6); cls.link = adaptive.Link([cls.model])

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def bench(self, case, draw=0, plates=(0, 1)): return adaptive.Bench(self.link, self.P, plates, case=case, draw=draw)

    def test_one_condition_per_plate(self):
        real, normal, mixed = self.bench('real life'), self.bench('normal'), self.bench(['real life', 'normal']); self.assertTrue(torch.equal(mixed.raw[0], real.raw[0]) and torch.equal(mixed.raw[1], normal.raw[1]) and torch.equal(mixed.base[0], real.base[0])); self.assertFalse(torch.equal(real.raw[1], normal.raw[1])); self.assertRaises(ValueError, self.bench, ['real life'])
        with self.assertRaises(TypeError): adaptive.Bench(self.link, self.P, [0])

    def test_real_life_is_full_size_and_normal_a_quarter(self):
        fx = adaptive.Effects(self.link.settings, self.P.unit); x = {c: adaptive.fixed_scan(self.P, 0, fx, c)[3] for c in ('real life', 'normal')}
        for who in ('new', 'old'):
            for k in ('fade', 'delay', 'curve'): r, n = x['real life'][who][k], x['normal'][who][k]; self.assertEqual(float(r.abs().max()) > 0, (who, k) != ('old', 'delay')); torch.testing.assert_close(n, .25*r)
            torch.testing.assert_close(x['real life'][who]['position'], x['normal'][who]['position'])          # position errors, glue, temperature and trigger were always at full size
        torch.testing.assert_close(x['normal']['speed_error'], .25*x['real life']['speed_error']); self.assertTrue(all(torch.equal(a, b) for a, b in zip(x['real life']['glue'], x['normal']['glue']))); self.assertTrue(torch.equal(x['real life']['warmer'], x['normal']['warmer']))

    def test_every_version_of_a_training_plate_is_new(self):
        """Noise, glue, position errors and real-life effects: 24 different ones. A checking plate keeps its glue and position errors, everything else is new."""
        fx = adaptive.Effects(self.link.settings, self.P.unit); X = [adaptive.fixed_scan(self.P, 0, fx, 'real life', f'labels, noise version {k}') for k in range(24)]
        for name, get in dict(recordings=lambda q: q[0][0], glue=lambda q: q[3]['glue'][0], healthy_glue=lambda q: q[3]['glue'][1], position=lambda q: q[3]['new']['position'], healthy_position=lambda q: q[3]['old']['position'], strength=lambda q: q[3]['new']['gain'], delay=lambda q: q[3]['new']['delay'], curve=lambda q: q[3]['new']['curve'], stretch=lambda q: q[3]['new']['stretch'], temperature=lambda q: q[3]['warmer']).items(): self.assertEqual(len({tuple(get(q).flatten().tolist()[:200]) for q in X}), 24, name)
        i = self.P.ids.index('main:v0'); a, b = (adaptive.fixed_scan(self.P, i, fx, 'real life', k)[3] for k in (0, 1)); self.assertTrue(torch.equal(a['glue'][0], b['glue'][0]) and torch.equal(a['new']['position'], b['new']['position'])); self.assertFalse(torch.equal(a['new']['delay'], b['new']['delay']))

    def test_all_steps_use_the_conditions_of_the_plan(self):
        """prepare, labels, train and compare with a tiny AI: which conditions, draws and mix does every step ask for?"""
        seen = []; real_bench = adaptive.Bench
        def bench(link, pool, plates, **k): seen.append((k['case'], k.get('draw', 0), k.get('healthy', True), len(list(plates)))); return real_bench(link, pool, plates, **k)
        train_part, check_part = [4, 5, 6, 7], [8, 9]; S = store.Store(self.f/'ai')
        def pool(u, part, final=False): n = dict(adaptive_training=train_part, adaptive_checking=check_part, final_test=check_part)[part]; return store.Pool(S, n, len(n))
        s = json.loads(json.dumps(self.link.settings)); s['adaptive'] = self.s['adaptive']; u = adaptive.Setup(self.f/'ai', [self.model], s, self.f/'work/adaptive_real_life', Free(), self.f/'out'); (self.f/'out').mkdir(exist_ok=True)
        with unittest.mock.patch.object(adaptive, 'Bench', bench), unittest.mock.patch.object(adaptive.Setup, 'pool', pool):
            adaptive.prepare(u, tries=2, plates=4); self.assertEqual({q[0] for q in seen}, {'real life'}); seen.clear()
            adaptive.labels(u); F = [torch.load(f, weights_only=True) for f in sorted((u.folder/'labels').glob('*.pt'))]; cases = [c for q in seen for c in q[0]]; self.assertEqual(len(cases), 4*2*3); self.assertEqual(sum(c == 'real life' for c in cases), sum(int(z['real_life'][:len(set(z['plate']))].sum()) for z in F)); self.assertEqual(sorted({q[1] for q in seen}), sorted({f'labels, noise version {k}' for k in range(6)})); seen.clear()
            for k in (0, 1): adaptive.train(u, adaptive.name_of(k), k, 1)
            self.assertEqual({q[:2] for q in seen}, {('real life', 'choosing the best version')}); meta = json.loads((self.f/'out/adaptive_real_life_selector_seed_1.json').read_text()); self.assertEqual((meta['seed'], meta['chosen_with_conditions']), (1, 'real life')); seen.clear()
            self.assertRaisesRegex(SystemExit, 'main opponent is missing', adaptive.methods, u); mine = json.loads(u.tables.read_text()); first = u.folder.parent/'adaptive/tables.json'; first.parent.mkdir(exist_ok=True); first.write_text(json.dumps(dict(mine, conditions='normal', fixed_list=mine['fixed_list'][::-1])))
            M = adaptive.methods(u); lists = [[q[0] for q in M[k].slots] for k in ('fixed list', 'second fixed list')]; self.assertEqual(lists, [mine['fixed_list'][::-1], mine['fixed_list']]); self.assertEqual(set(M), {'random', 'fixed list', 'second fixed list', 'uncertainty rule', 'adaptive AI'})          # the list of the first round decides the verdict
            one, two = (adaptive.policies(u, adaptive.name_of(k))['adaptive AI'] for k in (0, 1)); [n.scorer[-1].bias.data.add_(v) or n.scorer[-1].weight.data.normal_() for p, v in ((one, 1.), (two, 3.)) for n in p.nets]; both = adaptive.Sel.Selector(one.geo, [*one.nets, *two.nets], one.scale, one.limits); s_ = adaptive.Scans(real_bench(self.link, pool(u, 'adaptive_checking'), [0, 1], case='real life'), [0, 1]); s_.acquire([5, 9]); v = s_.view(); self.assertTrue(torch.allclose(both.scores(v)[1], (one.scores(v)[1]+two.scores(v)[1])/2, atol=1e-5)); self.assertEqual(len(adaptive.combined(u, (0, 1)).nets), 2); self.assertRaises(SystemExit, adaptive.combined, u, (0, 7))
            from reconstruction_ai.large.investigate import Combined
            self.assertEqual(adaptive.combined(u, (0, 1))(v), Combined([adaptive.policies(u, adaptive.name_of(k))['adaptive AI'] for k in (0, 1)])(v))
            with unittest.mock.patch('reconstruction_ai.large.graphs.make'):
                for part, final, seeds in (('adaptive_checking', False, (1,)), ('final_test', True, ())):          # the final test: the same conditions and draws (made-up plates)
                    r = adaptive.compare(u, part, final=final, seeds=seeds); b = r['senders']['all']['benchmarks']['groups']['all plates']; self.assertEqual((r['main_opponent'], r['version']), ('adaptive', 'seed 0')); self.assertIn('adaptive_AI_minus_second_fixed_list', b); self.assertEqual(set(b['methods']), set(M)); got = {q[:2] for q in seen}; self.assertLessEqual({(c, d) for c in ('real life', 'normal') for d in (0, 1)}, got); self.assertNotIn('choosing the best version', {d for _, d in got}); self.assertEqual(r['conditions'], 'real life'); seen.clear()
            self.assertRaisesRegex(SystemExit, 'not trained', adaptive.compare, u, 'adaptive_checking', seeds=(7,))
            old = json.loads(u.tables.read_text()); old.pop('conditions'); u.tables.write_text(json.dumps(old)); self.assertRaisesRegex(ValueError, 'other conditions', u.load)          # tables of the first round can't slip in

    def test_mix_of_the_practice_scans(self):
        """The real numbers of all label files of the plan: 60% real life, 15% without a healthy scan."""
        real = np.concatenate([np.random.default_rng(adaptive.seed_of('labels, real-life effects', r, h, j)).random(10) < .6 for r in range(8) for h in range(3) for j in range(49)]); hidden = [np.random.default_rng(adaptive.seed_of('labels', r, h, j)).random() < .15 for r in range(8) for h in range(3) for j in range(49)]; self.assertAlmostEqual(real.mean(), .6, delta=.015); self.assertAlmostEqual(np.mean(hidden), .15, delta=.035)


if __name__ == '__main__': unittest.main()
