"""The choice of the fixed list and the rule, the plan of the night, and the real plates.  python -B -m unittest reconstruction_ai.large.tests.test_adaptive_night
The first two classes need no graphics card. The whole script on made-up plates: TRAXIS-ai/logs/adaptive_night/tiny.py."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import adaptive, adaptive_night as N, fit, labels, real_plates, store
from reconstruction_ai.large.core import OPT, load_settings
from reconstruction_ai.large.tests.test_glue_and_linux import GLUE, world
from reconstruction_ai.large.tests.test_large import Free

SIZES = [(20, .75), (20, 1.1), (20, 1.5), (20, 2.), (22.5, 1.75), (25, 1.4), (30, .75), (30, 1.1), (30, 1.5), (30, 1.75), (30, 2.), (35, 1.4), (37.5, 1.75), (40, .75), (40, 1.1), (40, 1.5), (40, 2.)]


def many(n=500, seed=0):
    """One third with two holes, sizes in turn, places all over the plate; some places are used again, turned or not."""
    rng = np.random.default_rng(seed); at = [rng.uniform(65, 435, 2).round(1) for _ in range(330)]; out = []; k = 0
    for i in range(n):
        D = []
        for _ in range(1+(i % 3 == 0)): x, y = at[k % 330]; x, y = [(x, y), (500-x, y), (y, x)][k % 3]; D.append([x, y, *SIZES[k*5 % 17]]); k += 1
        out.append(np.array(D))
    return out


class Choice(unittest.TestCase):
    def test_balanced_over_holes_sizes_and_places(self):
        D = many(); c = adaptive.balanced(D, adaptive.TUNED_ON); self.assertEqual((len(c), len(set(c))), (102, 102)); self.assertEqual(Counter(len(D[i]) for i in c), {1: 68, 2: 34})
        for k in (1, 2): n = Counter(tuple(q[2:]) for i in c if len(D[i]) == k for q in D[i]); self.assertEqual(len(n), 17); self.assertLessEqual(max(n.values())-min(n.values()), 1, k)
        xy = np.array([q[:2] for i in c for q in D[i]]); quarter = Counter(map(tuple, (xy > 250).tolist())); self.assertEqual(len(quarter), 4); self.assertGreater(min(quarter.values()), .15*len(xy)); one = np.array([labels.fold(q[:2])[0] for i in c for q in D[i]]); d = np.linalg.norm(one[:, None]-one[None], axis=2)+1e3*np.eye(len(one)); self.assertLess((d.min(1) < .5).mean(), .1)          # hardly any place twice, turned copies included
        self.assertEqual(c, adaptive.balanced(D, 102)); self.assertEqual(adaptive.balanced(D[:7], 102), list(range(7))); self.assertEqual(adaptive.balanced([np.zeros((0, 4)), D[1]], 5), [1])          # always the same; few plates: all; healthy plates never

    def test_checking_plates_are_never_opened_by_prepare_and_speed(self):
        import inspect
        for f in (adaptive.prepare, adaptive.speed, adaptive.labels): self.assertNotIn('adaptive_checking', inspect.getsource(f))
        u = SimpleNamespace(tables=Path('/does/not/exist'), pool=lambda part, final=False: (_ for _ in ()).throw(AssertionError(part))); self.assertRaisesRegex(AssertionError, '^adaptive_training$', adaptive.prepare, u)


SPEED = dict(labels=dict(each={b: dict(files=8, seconds=80.) for b in ('random', 'rule', 'fixed')}, files_per_pass=dict(random=50, rule=50, fixed=50)), sample_points_per_file=40., seconds_per_scan=dict(all=.5, P1P2=.5), seconds_per_training_step=.01, training=dict(epochs=60, batch=64, evaluate_every=4), strengths=4)


class Plan(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); t = Path(self.t.name); p = unittest.mock.patch.multiple(N, HERE=t, R=t, WORK=t, WAIT=.1, MOST=.3, POLL=.05, others=lambda mine=None: []); p.start(); self.addCleanup(p.stop); self.addCleanup(self.t.cleanup); q = unittest.mock.patch('builtins.print'); q.start(); self.addCleanup(q.stop); self.f = t

    def spend(self, **tasks): (self.f/'gpu_ledger.jsonl').write_text(''.join(json.dumps(dict(task=k.replace('_', ' '), seconds=3600*v))+'\n' for k, v in tasks.items()))

    def test_largest_number_of_passes_that_fits(self):
        """One pass here: 150 files of 10 s = 0.42 h."""
        self.assertAlmostEqual((N.seconds(SPEED, 8)['labels']-N.seconds(SPEED, 6)['labels'])/3600, 2*150*10/3600)
        for before, want in ((.2, 8), (2., 6), (2.8, 4), (3.5, 3)): self.spend(adaptive_prepare=before); k, _ = N.choose_passes(SPEED); self.assertEqual(k, want); self.assertLessEqual(before+N.hours(SPEED, k), 5.5); bigger = [q for q in N.PASSES if q > k]; self.assertTrue(all(before+N.hours(SPEED, q) > 5.5 for q in bigger[:1]))
        self.spend(adaptive_prepare=4.2); self.assertRaisesRegex(N.End, 'even 3 passes do not fit', N.choose_passes, SPEED); self.spend(adaptive_prepare=.2, train=12.5); self.assertRaisesRegex(N.End, 'do not fit', N.choose_passes, SPEED)          # the 14 hours count too

    def test_waits_and_stops(self):
        py = lambda c: [sys.executable, '-c', c]; self.spend(adaptive_prepare=1.); N.run('fine', py('1')); f = self.f/'n'
        N.run('again', py(f"import pathlib,sys; f=pathlib.Path({str(f)!r}); n=int(f.read_text()) if f.exists() else 0; f.write_text(str(n+1)); print('PAUSED: GPU is busy'); sys.exit(0 if n >= 2 else 75)")); self.assertEqual(f.read_text(), '3')
        for words, cmd, more in (('after 2 hours', "import sys; print('PAUSED: no RAM'); sys.exit(75)", {}), ('budget', "import sys; print('PAUSED: GPU-time budget reached'); sys.exit(75)", {}), ('error 1', 'raise ValueError', {}), ('error 75', 'import sys; sys.exit(75)', {}), ('5.5 GPU hours', '1', dict(hours=5., counted=True)), ('14 GPU hours', '1', dict(hours=14.))):
            with self.subTest(words): self.assertRaisesRegex(N.End, words, N.run, 'x', py(cmd), **more)
        with unittest.mock.patch.object(N, 'LIMIT', 1.00001): self.assertRaisesRegex(N.End, 'used up', N.run, 'long', py('import time; time.sleep(20)'), 0., True)
        with unittest.mock.patch.object(N, 'others', lambda mine=None: ['9, x, 1']): self.assertRaisesRegex(N.End, 'someone else', N.run, 'busy', py('1'))

    def test_split_must_not_move_anything(self):
        old = dict(a='reconstruction_training', b='final_test'); good = dict(old, n='adaptive_training'); N.compare_parts(old, good, {'n'})
        for parts, words in ((dict(good, a='adaptive_training'), 'old plates'), (dict(good, n='reconstruction_training'), 'new plates'), (dict(good, z='final_test'), 'other plates'), (old, 'new plates')): self.assertRaisesRegex(N.End, words, N.compare_parts, old, parts, {'n'})
        a = dict(um=[10, 60], position_mm=.1, plates=dict(v=1), healthy_scans=dict(h=2)); self.assertTrue(N.same_fixed(a, dict(a))); self.assertFalse(N.same_fixed(a, dict(a, plates=dict(v=3))))

    def test_commands_never_start_what_is_not_approved(self):
        import inspect
        s = inspect.getsource(N.main)+inspect.getsource(N.add_plates); used = set(__import__('re').findall(r"(?:large|adaptive)\('([a-z-]+)'", s)); self.assertEqual(used, {'convert', 'check', 'split', 'real-plates', 'prepare', 'speed', 'labels', 'train', 'compare'})
        with unittest.mock.patch.multiple(N, DATA=['D', '--folder', 'F'], SETS={}): self.assertEqual(N.adaptive('labels', **{'adaptive.passes': 6})[5:], ['adaptive', 'D', 'labels', '--folder', 'F', '--set', 'adaptive.passes=6'])
        self.assertEqual(N.adaptive('train')[4:], ['reconstruction_ai.large', 'adaptive', 'train'])


class RealPlates(unittest.TestCase):
    def test_rule_for_p03(self):
        row = lambda found, false: [dict(plate='P03', recordings=70, holes=[dict(found=found)], false_holes_per_100_scans=false), dict(plate='P03b', recordings=70, holes=[dict(found=0.)], false_holes_per_100_scans=99.)]
        for found, false, cut in ((.8, 10., .75), (.798, 0., 1.5), (1., 10.2, 1.5), (.95, 3., .75)): self.assertEqual(real_plates.p03(row(found, false))['cut_depth_mm'], cut)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
    def test_whole_test_and_never_a_part(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch('builtins.print'):
            t = Path(t); h = world(t, [(f't{i}', 'train', [[120+22*i, 330-9*i, 25, 1.5]]) for i in range(4)]+[('v0', 'validation', [[250, 60, 30, 1.5]]), ('P03', real_plates.ONLY, [[160, 180, 20, .75]]), ('P05', real_plates.ONLY, [[180, 172.5, 30, 1.5], [307.5, 190, 40, 2.]])]); s = load_settings(**{**GLUE, 'split.real_test_plates.holes_mm': []}); src, G = t/'TRAXIS-dataset', t/'TRAXIS-extras/glue_parts'; only = src/real_plates.ONLY; only.rename(t/'real'); self.assertRaisesRegex(SystemExit, 'no valid split label', store.convert_plates, t/'ai', t/'real', [h], 'main', G)          # they can't get into the main dataset
            store.convert_plates(t/'ai', src, [h], 'main', G); store.check(t/'ai', s); store.split(t/'ai', s); f = fit.train(t/'ai', s, 'x', t/'work', Free(), ([0, 1, 2, 3], [4]), results=t)
            with unittest.mock.patch.object(real_plates, 'COUNTS', (3, 70)): r = real_plates.test(t/'ai', t/'real', [h], G/real_plates.ONLY, f, t, Free(), 200)
            self.assertEqual([(q['plate'], q['recordings'], q['scans'], len(q['holes'])) for q in r['table']], [('P03', 3, 200, 1), ('P03', 70, 200, 1), ('P05', 3, 200, 2), ('P05', 70, 200, 2), ('healthy plate', 3, 200, 0), ('healthy plate', 70, 200, 0)]); self.assertIn(r['P03']['cut_depth_mm'], (.75, 1.5)); self.assertEqual(len(store.Store(t/'ai')), 5); self.assertRaisesRegex(SystemExit, 'never get a part', store.split, t/'ai-real', s); self.assertRaisesRegex(SystemExit, 'another purpose', store.convert_plates, t/'ai-real', src, [h], 'main', G)
            P = store.Pool(store.Store(t/'ai-real'), [0, 1], 2); from reconstruction_ai.large.examples import Effects, fixed_scan; fx = Effects(fit.load_model(f)[2]['settings'], P.unit); x, y = (fixed_scan(P, 0, fx, 'real life', k)[3] for k in (0, 1)); [self.assertFalse(torch.equal(a, b)) for a, b in ((x['glue'][0], y['glue'][0]), (x['new']['position'], y['new']['position']), (x['old']['position'], y['old']['position']))]          # new glue and positions in every scan



@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class HiddenHealthyScan(unittest.TestCase):
    def test_what_if_works_without_a_healthy_scan(self):
        """A part of the label scans has no healthy scan. With positions from the signals this stopped with KeyError 'sim_slower' (found by the tiny run, 2026-12-27). The predicted change must be the real one, with few and with many recordings, and the healthy scan must have no influence."""
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch('builtins.print'):
            t = Path(t); h = world(t, [(f't{i}', 'train', [[120+22*i, 330-9*i, 30, 1.5]]) for i in range(4)]+[('v0', 'validation', [[250, 60, 30, 1.5]])]); s = load_settings(**{**GLUE, 'split.real_test_plates.holes_mm': []}); self.assertEqual(s['other_plate']['position'], 'signals'); store.convert_plates(t/'ai', t/'TRAXIS-dataset', [h], 'main', t/'TRAXIS-extras/glue_parts'); store.check(t/'ai', s); store.split(t/'ai', s); f = fit.train(t/'ai', s, 'x', t/'work', Free(), ([0, 1, 2, 3], [4]), results=t); link = adaptive.Link([f]); P = store.Pool(store.Store(t/'ai'), range(4), 4)
            for healthy in (False, True):
                bench = adaptive.Bench(link, P, [0, 1], case='real life', healthy=healthy); bench.base = bench.base if healthy else bench.base*torch.nan; S = adaptive.Scans(bench, [0, 1]); truth = adaptive.SmoothTruth(adaptive.CFG, bench.defects[0], 'cuda'); score = lambda: float(truth.score(truth.sums_of_maps(*(S.maps()[k][:1] for k in ('probability', 'loss'))))[0])
                for k in range(11):
                    if k in (0, 3, 10): options = [200, 211, 250]; d, now_ = S.what_if(0, options, truth); self.assertTrue(bool(torch.isfinite(d).all())); want = float(d[1]); before = score(); T = adaptive.Scans(bench, [0, 1]); [T.acquire([o, o]) for o in S.history[0]+[211]]; after = float(truth.score(truth.sums_of_maps(*(T.maps()[q][:1] for q in ('probability', 'loss'))))[0]); self.assertAlmostEqual(want, after-before, delta=2e-4)
                    S.acquire([7*k, 7*k])

if __name__ == '__main__': unittest.main()
