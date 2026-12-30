"""The comparison of other_plate.position off and signals, with tiny made-up plates.  python -B -m unittest reconstruction_ai.large.tests.test_compare_position      (class Rule needs no GPU)"""
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import compare_position as cp, core, speed, store
from reconstruction_ai.large.core import load_settings
from reconstruction_ai.large.tests import test_large
from reconstruction_ai.large.tests.test_glue_and_linux import GLUE, world
from reconstruction_ai.large.tests.test_large import Free


def planned(folder):
    """Only the list of made-up plates and their parts, no signals."""
    D = test_large.Dataset(); D.f = Path(folder); D.splitted(D.plan(180, pairs=5)); store.save_json(D.f/'dataset.json', dict(label='MADE UP FOR TESTS')); return store.Store(folder)


class Rule(unittest.TestCase):
    def ask(self, off, signals, found=((.6, .6), (.6, .6)), false=((.1, .1), (.1, .1))):
        c = load_settings()['position_comparison']; return cp.decide({w: {str(s): dict(score=x, holes_found=f, false_holes_per_healthy_scan=h) for s, x, f, h in zip(c['seeds'], *v)} for w, v in dict(off=(off, found[0], false[0]), signals=(signals, found[1], false[1])).items()}, c)

    def test_the_better_one_or_signals_when_it_is_chance(self):
        self.assertEqual(self.ask((.50, .51), (.55, .56))['choice'], 'signals'); self.assertEqual(self.ask((.55, .56), (.50, .51))['choice'], 'off'); r = self.ask((.55, .51), (.52, .51)); self.assertEqual(r['choice'], 'signals'); self.assertIn('no difference beyond chance', r['reason']); self.assertAlmostEqual(r['chance'], .04)
        self.assertEqual(self.ask((.55, .56), (.52, .55))['choice'], 'signals')          # .02 worse, but the seeds of "signals" differ by .03: the larger one counts

    def test_the_exception(self):
        more = lambda *a, **k: self.ask((.50, .51), (.55, .56), *a, **k); r = more(((.60, .62), (.56, .59))); self.assertEqual((r['choice'], r['choice_without_the_exception']), ('ASK', 'signals')); self.assertIn('fewer holes', r['reason']); self.assertEqual(more(((.60, .62), (.58, .60)))['choice'], 'signals'); self.assertEqual(more(((.60, .62), (.50, .63)))['choice'], 'signals')          # 2 of 100; worse with one seed only
        r = more(false=((.10, .20), (.16, .24))); self.assertEqual(r['choice'], 'ASK'); self.assertIn('false holes', r['reason']); self.assertEqual(more(false=((.10, .20), (.13, .22)))['choice'], 'signals'); self.assertEqual(more(((.5, .5), (.7, .7)), ((.3, .3), (.1, .1)))['choice'], 'signals'); self.assertEqual(self.ask((.55, .56), (.50, .51), ((.6, .6), (.5, .5)))['choice'], 'ASK')

    def test_only_position_and_seed_differ(self):
        s = load_settings(); before = json.dumps(s); a, b, c = (cp.with_position(s, *k) for k in (('off', 0), ('signals', 0), ('signals', 1))); self.assertEqual(json.dumps(s), before); self.assertEqual((a['other_plate']['position'], b['other_plate']['position'], b['training']['seed'], c['training']['seed']), ('off', 'signals', 0, 1)); self.assertEqual((a['training']['steps'], a['training']['batch']), (6000, 96)); self.assertEqual([g for g, on in a['switches'].items() if on], ['C'])
        b['other_plate']['position'] = 'off'; self.assertEqual(a, b); c['other_plate']['position'] = 'off'; c['training']['seed'] = 0; self.assertEqual(a, c); self.assertEqual((s['position_errors']['method'], s['glue']['on'], s['healthy_scan']['mode'], s['other_plate']['position']), ('exact', True, 'other plate', 'signals'))          # signals: the user's choice after the comparison

    def test_plan_without_training(self):
        from reconstruction_ai.large import __main__ as M
        def never(*a, **k): raise AssertionError('trained without approval')
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(cp, 'train', never), unittest.mock.patch.object(M, 'Guard', never), unittest.mock.patch('builtins.print') as say:
            S = planned(t); s = load_settings(**{'other_plate.position': 'off'}); M.go(M.options().parse_args(['compare-position', t, '--folder', t+'/w', '--results', t+'/r'])); self.assertIn('PLAN ONLY', say.call_args[0][0]); self.assertFalse((Path(t)/'w/position_comparison.json').exists())
            p = cp.proposal(S, s, t+'/w', t+'/r/none'); a, b = cp.divide(S, s); self.assertEqual((p['training_plates'], p['checking_plates']), (len(a), len(b))); self.assertEqual(len(p['trainings']), 4); self.assertTrue(p['fits']); self.assertIn('guess', p['measured']); self.assertEqual(p['seconds_per_step'], dict(off=.165, signals=.198)); self.assertTrue(1.2 < p['gpu_hours_together'] < 1.6); self.assertFalse({S.plates[i]['split'] for i in a+b} & {'test'}); self.assertTrue(p['rule'][0].strip().startswith('score')); self.assertEqual(len(p['rule']), 5)
            store.save_json(Path(t)/'w/speed.json', dict(gpu='a slow one', seconds_per_step=1.2, seconds_per_step_by_position=dict(off=1.2, signals=1.8), seconds_per_checked_plate=.5)); self.assertAlmostEqual(speed.seconds_per_step(s, t+'/w', 'signals')[0], 1.8); self.assertEqual(speed.seconds_per_step(s, t+'/w')[0], 1.2); q = cp.proposal(S, s, t+'/w', t+'/r/none'); self.assertFalse(q['fits']); M.go(M.options().parse_args(['compare-position', t, '--folder', t+'/w', '--results', t+'/r'])); self.assertTrue(any('DOES NOT FIT' in str(c) for c in say.call_args_list)); self.assertRaisesRegex(SystemExit, 'not started', cp.compare, t, s, t+'/w', Free(), t+'/r')
            store.save_json(core.frozen_file(t+'/w'), {}); self.assertRaisesRegex(SystemExit, 'before the trial', cp.compare, t, s, t+'/w', Free(), t+'/r'); self.assertRaisesRegex(SystemExit, 'exact position', cp.possible, load_settings(**{'glue.on': False}), t)


class Run(unittest.TestCase):
    def test_whole_comparison(self):
        """Two steps per training, only to see that everything fits together, also when it continues. Both settings see exactly the same examples; the final test stays closed; the settings file stays as it is."""
        plates = [(f't{i}', 'train', [[120+30*i, 330-20*i, 20, .75]]+([[380-20*i, 100+8*i, 30, 1.5]] if i % 2 else [])) for i in range(8)]+[('v0', 'validation', [[250, 60, 20, .75], [110, 210, 30, 1.5]]), ('v1', 'validation', [[210, 440, 30, 1.5]]), ('e0', 'test', [[310, 420, 30, 1.5]])]; file = (core.HERE/'settings.json').read_bytes(); seen = []; opened = set(); real = cp.train; loss = cp.train.__globals__['loss_of']; pool = store.Pool.__init__
        s = load_settings(**{**GLUE, 'other_plate.position': 'off', 'position_comparison.steps': 2, 'training.recordings_per_step': 60, 'left_over.scans': 2}); s['split']['real_test_plates']['holes_mm'] = []

        def spy(net, obs, maps): seen[-1].append((float(maps.double().sum()), sorted(k for k in obs), obs['context'].shape, float(torch.cuda.initial_seed()))); return loss(net, obs, maps)
        def train(*a, **k): seen.append([]); return real(*a, **k)
        def look(self_, S, n, *a, **k): opened.update(S.plates[i]['split'] for i in n); return pool(self_, S, n, *a, **k)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t, unittest.mock.patch('builtins.print') as say:
            t = Path(t); h = world(t, plates); store.convert_plates(t/'d', t/'TRAXIS-dataset', [h], 'main', t/'TRAXIS-extras/glue_parts'); store.check(t/'d', s); store.split(t/'d', s); S = store.Store(t/'d'); at = {p['id'].split(':')[1]: i for i, p in enumerate(S.plates)}; parts = ([at[f't{i}'] for i in range(8)], [at['v0'], at['v1']])
            with unittest.mock.patch.object(cp, 'divide', lambda S, s: parts), unittest.mock.patch.dict(real.__globals__, loss_of=spy), unittest.mock.patch.object(cp, 'train', train), unittest.mock.patch.object(store.Pool, '__init__', look): f = cp.compare(t/'d', s, t/'w', Free(), t/'r')
            r = json.loads(f.read_text())
            with unittest.mock.patch.object(cp, 'divide', lambda S, s: parts), unittest.mock.patch.object(cp, 'train', side_effect=AssertionError('trained twice')): cp.compare(t/'d', s, t/'w', Free(), t/'r')
            used = {(w, k): json.loads(torch.load(v['model'], weights_only=True)['settings']) for w, q in r['trainings'].items() for k, v in q.items()}
        self.assertEqual(set(used), {(w, k) for w in cp.WAYS for k in '01'}); [self.assertEqual((u['other_plate']['position'], str(u['training']['seed'])), k) for k, u in used.items()]; self.assertEqual(opened, {'train', 'validation'}); self.assertEqual((core.HERE/'settings.json').read_bytes(), file); self.assertEqual(s['other_plate']['position'], 'off')
        self.assertEqual(len(seen), 4); self.assertEqual(seen[0], seen[1]); self.assertEqual(seen[2], seen[3]); self.assertNotEqual(seen[0], seen[2]); self.assertIn(r['result']['choice'], ('off', 'signals', 'ASK'))
        for w in cp.WAYS: self.assertEqual({q['holes'] for q in r['report'][w]['holes']}, set(cp.GROUPS)); self.assertEqual({q['case'] for q in r['report'][w]['healthy_scans']}, {'noise only', 'normal', 'real life'})
        said = '\n'.join(str(c.args[0]) for c in say.call_args_list if c.args); [self.assertIn(k, said) for k in ('POSITION OFF', 'POSITION SIGNALS', '20x0.75', 'both holes found', 'RESULT:', 'No setting was changed')]

    def test_speed_measures_both_settings(self):
        size = dict(width=8, embedding=32, batch=6, recordings_per_step=60); s = load_settings(**{**GLUE, 'other_plate.position': 'off', 'speed.sizes': {'tiny': size}, 'speed.chosen': 'tiny'}); s['split']['real_test_plates']['holes_mm'] = []; real = speed.one
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t, unittest.mock.patch('builtins.print'), unittest.mock.patch.object(speed, 'one', lambda P, q, g: real(P, q, g, 1, 2)), unittest.mock.patch.object(speed, 'divide', lambda S, s: ([0, 1], [2, 3])):
            t = Path(t); h = world(t, [(f't{i}', 'train', [[120+30*i, 330-20*i, 20, .75]]) for i in range(6)]+[('v0', 'validation', [[250, 60, 20, .75]]), ('v1', 'validation', [[210, 440, 30, 1.5]]), ('e0', 'test', [[310, 420, 30, 1.5]])]); store.convert_plates(t/'d', t/'TRAXIS-dataset', [h], 'main', t/'TRAXIS-extras/glue_parts'); store.check(t/'d', s); store.split(t/'d', s); z = speed.speed(t/'d', s, t/'w', Free()); self.assertEqual(set(z['seconds_per_step_by_position']), set(cp.WAYS)); self.assertAlmostEqual(speed.seconds_per_step(s, t/'w', 'signals')[0], core.read_json(t/'w/speed.json')['seconds_per_step_by_position']['signals']); self.assertEqual(s['other_plate']['position'], 'off')

    def test_same_recordings_in_both_settings(self):
        """The recordings that go into the correction and the random numbers afterwards are the same; only the corrected signals differ."""
        from reconstruction_ai.large import examples, fit
        from reconstruction_ai.large.prepare import Prepare
        s = load_settings(**GLUE); s['split']['real_test_plates']['holes_mm'] = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t, unittest.mock.patch('builtins.print'):
            t = Path(t); h = world(t, [(f't{i}', 'train', [[120+30*i, 330-20*i, 20, .75]]) for i in range(6)]+[('v0', 'validation', [[250, 60, 20, .75]]), ('v1', 'validation', [[210, 440, 30, 1.5]]), ('e0', 'test', [[310, 420, 30, 1.5]])]); store.convert_plates(t/'d', t/'TRAXIS-dataset', [h], 'main', t/'TRAXIS-extras/glue_parts'); store.check(t/'d', s); store.split(t/'d', s); P = store.Pool(store.Store(t/'d'), range(4), 4); out = {}
            for w in cp.WAYS:
                q = cp.with_position(s, w); prep = Prepare(fit.fit_scale(P, q), q); B = examples.Batches(P, prep, q); gen = torch.Generator('cuda').manual_seed(0); rng = np.random.default_rng(0); given = []; real = Prepare.__call__

                def spy(self_, raw, base, *a, **k): given.append((raw.clone(), base.clone())); return real(self_, raw, base, *a, **k)
                with unittest.mock.patch.object(Prepare, '__call__', spy): obs, maps = B(rng, gen)
                out[w] = dict(given=given[0], obs=obs['signals'], maps=maps, gen=gen.get_state(), rng=rng.bit_generator.state)
            a, b = out['off'], out['signals']; [self.assertTrue(torch.equal(x, y)) for x, y in zip(a['given'], b['given'])]; self.assertTrue(torch.equal(a['maps'], b['maps'])); self.assertTrue(torch.equal(a['gen'], b['gen'])); self.assertEqual(a['rng'], b['rng']); self.assertFalse(torch.equal(a['obs'], b['obs']))


if __name__ == '__main__': unittest.main()
