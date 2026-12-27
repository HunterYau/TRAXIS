"""The test of group C after the trial.  python -B -m unittest reconstruction_ai.large.tests.test_group_c"""
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

from reconstruction_ai.large import __main__ as M, group_c as gc, trial
from reconstruction_ai.large.core import load_settings, save_json, switched
from reconstruction_ai.large.store import Store
from reconstruction_ai.large.tests.test_large import Free, tiny


class Rule(unittest.TestCase):
    def ask(self, real_x, real_c, normal_x=(.6, .6), normal_c=(.6, .6)):
        v = lambda r, n: {str(k): {gc.REAL: r[k], gc.NORMAL: n[k]} for k in (0, 1)}; return gc.decide(v(real_x, normal_x), v(real_c, normal_c))

    def test_the_fixed_rule(self):
        self.assertTrue(self.ask((.55, .56), (.55, .56))['keep_C']); self.assertTrue(self.ask((.55, .56), (.60, .61))['keep_C'])
        self.assertFalse(self.ask((.55, .56), (.52, .53))['keep_C']); self.assertTrue(self.ask((.55, .56), (.51, .55))['keep_C'])          # .03 lower; .025 lower, but C's seeds differ by .04
        self.assertTrue(self.ask((.55, .57), (.53, .55))['keep_C'])                                                                          # exactly the seed difference is not more than it
        n = lambda a, b: self.ask((.5, .5), (.5, .5), a, b)['keep_C']; self.assertFalse(n((.60, .62), (.59, .59))); self.assertTrue(n((.60, .62), (.59, .60))); self.assertTrue(n((.60, .62), (.601, .55))); self.assertFalse(n((.60, .62), (.58, .60)))          # exactly .02 with both seeds; .015; one seed only
        self.assertFalse(self.ask((.5, .5), (.6, .6), (.6, .6), (.5, .5))['keep_C']); self.assertRaises(ArithmeticError, self.ask, (.5, float('nan')), (.5, .5)); self.assertEqual((gc.SEEDS, gc.NORMAL_LOSS), ((0, 1), .02))

    def play(self, t, gain, x='BE', reuse=True):
        t = Path(t); w = t/'w'; w.mkdir(); S = tiny(t/'d', 5); ids = [p['id'] for p in S.plates]; s = switched(load_settings(), x); why = dict(C=dict(keep=False)); save_json(w/'frozen_settings.json', dict(settings=s, chosen=x or 'nothing', why=why, chance=.018)); made = []; first = json.loads((w/'frozen_settings.json').read_text())
        score = lambda on, seed: ({k: {p: .5+.002*seed+gain.get((on, k), 0.) for p in ids[3:]} for k in trial.CHECKS}, dict(maps=[], holes=[]), []); (w/'old.pt').write_bytes(b''); save_json(w/'trial.json', dict(training_plates=ids[:3], checking_plates=ids[3:], trainings={x: dict(on=x, seed=0, model=str(w/'old.pt'), scores=score(x, 0)[0], table={}, healthy_scans=[])}))
        def fake(dataset, q, name, folder, guard, parts, results): self.assertEqual((q['training']['steps'], q['training']['check_every'], parts), (6000, 1500, ([0, 1, 2], [3, 4]))); made.append((''.join(g for g in 'ABCDE' if q['switches'][g]), q['training']['seed'])); return Path(name)
        def same(done, stamp): self.seen = getattr(self, 'seen', [])+[stamp]; return next(iter(done.values())) if reuse and stamp == self.first else None
        self.first = gc.digest(gc.one(first, x, 0), ids[:3], ids[3:], Store(t/'d').info)
        with unittest.mock.patch.object(gc, 'train', fake), unittest.mock.patch.object(gc, 'results', lambda m, S, b, q, g: score(made[-1][0], q['training']['seed'])), unittest.mock.patch.object(gc, 'same_training', same), unittest.mock.patch('builtins.print'):
            gc.compare(t/'d', w, None, t/'r', approved=False); self.assertEqual(made, []); gc.compare(t/'d', w, Free(), t/'r'); n = len(made); gc.compare(t/'d', w, Free(), t/'r'); self.assertEqual(len(made), n)
        z = json.loads((w/'frozen_settings.json').read_text()); self.assertEqual(json.loads((w/'frozen_settings_by_the_trial.json').read_text()), first); self.assertEqual({k: v for k, v in z['settings'].items() if k != 'switches'}, {k: v for k, v in first['settings'].items() if k != 'switches'}); self.assertEqual(z['verdict_of_the_trial_on_C'], 'not kept'); self.assertIn('decided by the user after seeing the trial', z['reason']); self.assertEqual(z['why'], why); self.assertEqual(''.join(g for g in 'ABCDE' if z['settings']['switches'][g]) or 'nothing', z['chosen']); return made, z['chosen']

    def test_both_answers_are_frozen(self):
        for gain, x, reuse, want, chosen in (({}, 'BE', True, [('BCE', 0), ('BE', 1), ('BCE', 1)], 'BCE'), ({('BCE', gc.REAL): -.1}, 'BE', True, [('BCE', 0), ('BE', 1), ('BCE', 1)], 'BE'), ({('BC', gc.NORMAL): -.03}, 'B', False, [('B', 0), ('BC', 0), ('B', 1), ('BC', 1)], 'B'), ({}, '', True, [('C', 0), ('', 1), ('C', 1)], 'C')):
            with self.subTest(x=x, chosen=chosen), tempfile.TemporaryDirectory() as t: self.assertEqual(self.play(t, gain, x, reuse), (want, chosen))

    def test_only_after_the_trial_and_with_approval(self):
        with tempfile.TemporaryDirectory() as t: self.assertRaisesRegex(SystemExit, 'after the trial', gc.compare, t, t, None, t)
        a = M.options().parse_args(['compare-c', 'x', '--folder', 'y']); self.assertFalse(a.approved)
        with unittest.mock.patch.object(gc, 'compare') as c, unittest.mock.patch.object(M, 'Guard', side_effect=AssertionError('no approval')): M.go(a); self.assertFalse(c.call_args.kwargs['approved'])


if __name__ == '__main__': unittest.main()
