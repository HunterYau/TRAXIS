"""The benchmarks and graphs of the adaptive AI, with made-up plates only; no graphics card.  python -B -m unittest reconstruction_ai.large.tests.test_benchmarks"""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock

import numpy as np
import torch

from adaptive_ai.world import coverage
from reconstruction_ai.large import adaptive, benchmarks as bm, graphs
from reconstruction_ai.large.core import OPT

FINE = [1., 1., .05]; ROUGH = [9., 1., .05]


def row(plate, method, holds, repeat=0, defects=((250., 250., 30., 1.5),), score=None, each=None):
    """A scan of one plate: holds = goal 1 after every recording; finds everything well, or nothing."""
    return dict(plate=plate, method=method, repeat=repeat, damaged=True, defects=[list(d) for d in defects], score=list(score if score is not None else np.where(holds, .8, .1)), steps=[dict(each=[each or FINE]*len(defects) if h else [None]*len(defects), false=0, met=bool(h)) for h in holds])


def from_(k, n=30): return [j+1 >= k for j in range(n)]


class FakeScans:
    """Stands in for adaptive.Scans: maps in which each hole appears after a number of recordings that depends on the policy. Judged by the program's real scoring."""

    def __init__(self, bench, at, allowed=None): self.b = bench; self.at = list(at); self.count = 0; self.history = [[] for _ in self.at]; self.good = self.history; self.warnings = [[] for _ in self.at]

    def view(self, with_maps=True): return SimpleNamespace(count=self.count)

    def acquire(self, options): self.count += 1; [h.append(int(o)) for h, o in zip(self.history, options)]

    def maps(self):
        P, L, D = [], [], []
        for i, h in zip(self.at, self.history):
            d = np.array(self.b.defects[i], float); wait = h[0] % 40; p = torch.zeros(128, 128)
            for j, q in enumerate(d):
                late = wait+4*j+i % 3
                if self.count > late: e = q.copy(); e[0] += 12*np.exp(-(self.count-late)/6); p = torch.maximum(p, coverage(e[None], 128)[0])
            if self.count == 3 and i == 0: p = torch.maximum(p, coverage(np.array([[80., 420., 30., 1.]]), 128)[0])                    # one false hole, once
            z = float(d[:, 3].mean()); P.append(p); D.append(torch.full((128, 128), z)); L.append(p*z)
        return dict(probability=torch.stack(P), loss=torch.stack(L), depth=torch.stack(D), variance=torch.zeros(len(P), 128, 128))


class Policy:
    needs_maps = False

    def __init__(self, first): self.first = first; self.repeats = None

    def __call__(self, view): r = self.repeats or [0]*self.n; return [40+self.first+3*k if view.count == 0 else view.count for k in r]


def made_up_compare(folder, first=dict(zip(bm.METHODS, (14, 9, 7, 3))), n=12, seeds=(), seen=None):
    """The program's own compare(), with fake maps instead of the AI."""
    rng = np.random.default_rng(0); sizes = [(20., .75), (30., .75), (40., 2.), (30., 1.5)]; D = [np.array([[*xy, *sizes[(i+j) % 4]] for j, xy in enumerate(((150.+5*i, 180.), (330., 320.-4*i))[:1+i % 3 // 2])]) for i in range(n)]; pool = SimpleNamespace(defects=D, ids=[f'made-up {i}' for i in range(n)])
    def bench(link, P, idx, **k):
        if seen is not None: seen.append((k['case'], k['draw']))
        return SimpleNamespace(have=torch.ones(len(idx), 280, dtype=torch.bool), ids=[P.ids[i] for i in idx], defects=[P.defects[i] for i in idx])
    def policies(u, name): out = {m: Policy(k+(5 if m == 'adaptive AI' and name != 'selector' else 0)) for m, k in first.items()}; [setattr(p, 'n', 10) for p in out.values()]; return out
    u = SimpleNamespace(pool=lambda part, final=False: pool, link=SimpleNamespace(settings=dict(trial=dict(small_mm=22, shallow_mm=1.))), c=dict(measurements=30, conditions='real life', draws=3), main='real life', g=None, results=Path(folder), S=SimpleNamespace(new_shapes=lambda: ([], [1., .1]), info=dict(label='not simulated')))
    with unittest.mock.patch.object(adaptive, 'Bench', bench), unittest.mock.patch.object(adaptive, 'Scans', FakeScans), unittest.mock.patch.object(adaptive, 'policies', policies), unittest.mock.patch.object(adaptive, 'position_checks', lambda s: ()): return adaptive.compare(u, 'made-up', seeds=seeds)


class Rules(unittest.TestCase):
    def test_the_rules_are_the_agreed_ones(self): self.assertEqual(bm.RULES, dict(recordings=30, in_a_row=3, goal2_mm=dict(position=5., width=5., depth=.2), share_goal1=.8, share_goal2=.5, fewer=.2))

    def test_goals(self):
        for each, false, want in (([FINE], 0, (True, True)), ([FINE], 1, (False, False)), ([FINE, None], 0, (False, False)), ([FINE, ROUGH], 0, (True, False)), ([[5., 5., .2]], 0, (True, True)), ([[5.01, 0, 0]], 0, (True, False)), ([[0, 5.01, 0]], 0, (True, False)), ([[0, 0, .201]], 0, (True, False))): self.assertEqual(bm.goals(each, false), want, (each, false))

    def test_reached_needs_three_in_a_row(self):
        for holds, want in (([0, 1, 1, 0, 1, 1, 1, 0], 5), ([1, 1, 1], 1), ([1, 1], None), ([0]*28+[1, 1], None), ([0]*27+[1]*3, 28), ([1, 0]*15, None)): self.assertEqual(bm.reached(holds), want)

    def test_recordings_needed(self):
        """10 plates, reached at 1 to 10: 80% at 8. The last ones never: more than 30. Exactly 80% counts."""
        rows = [row(f'p{i}', 'fixed list', from_(i+1)) for i in range(10)]; m = bm.report(rows)['groups']['all plates']['methods']['fixed list']; self.assertEqual(m['recordings_until_80_percent_reached_goal_1'], 8); self.assertEqual(m['recordings_until_50_percent_reached_goal_2'], 5)
        rows = [row(f'p{i}', 'fixed list', from_(i+1 if i < 7 else 99)) for i in range(10)]; m = bm.report(rows)['groups']['all plates']['methods']['fixed list']; self.assertEqual(m['recordings_until_80_percent_reached_goal_1'], 'more than 30'); self.assertAlmostEqual(m['reached_after_30']['goal_1'], .7)

    def test_random_repeats_count_inside_their_plate(self):
        """Plate a: 1 repeat of 4 good; plate b: 1 of 1 good. The average is over plates, not over scans."""
        X, T = bm.tidy([row('a', 'random', from_(1 if k == 0 else 99), k) for k in range(4)]+[row('b', 'random', from_(1))]); self.assertAlmostEqual(bm.share_curve(X['random'], ['a', 'b'], 'goal1')[0], (.25+1)/2)

    def test_verdict(self):
        up, no = dict(low=.001), dict(low=0.); V = bm.verdict; M = bm.MORE
        for i, new, old, want in ((up, 8, 10, 'clear success'), (up, 9, 10, 'small gain'), (no, 5, 10, 'no proven benefit'), (up, 12, 10, 'small gain'), (up, 23, M, 'clear success'), (up, 24, M, 'small gain'), (up, M, 20, 'small gain'), (up, M, M, 'small gain'), (dict(low=-.1), 1, M, 'no proven benefit')): self.assertEqual(V(i, new, old), want, (new, old))

    def test_main_number_and_groups(self):
        two = ((150., 150., 20., .75), (300., 300., 40., 2.)); rows = []
        for i in range(12): D = two if i % 3 == 0 else ((250., 250., 30., .75 if i == 1 else 1.5),); rows += [row(f'p{i}', 'adaptive AI', from_(4), defects=D, score=[.6]*30), row(f'p{i}', 'fixed list', from_(10), defects=D, score=[.5-.001*i]*30)]
        r = bm.report(rows); g = r['groups']; self.assertEqual({k: (v['plates'], v['holes']) for k, v in g.items()}, {'all plates': (12, 16), 'one-hole plates': (8, 8), 'two-hole plates': (4, 8), '20x0.75': (4, 4+4), '0.75 mm deep': (5, 5+4)}); self.assertAlmostEqual(g['all plates']['adaptive_AI_minus_fixed_list']['difference'], .1055, places=4); self.assertEqual(r['verdict'], 'clear success'); self.assertAlmostEqual(g['all plates']['fewer_recordings_for_goal_1_at_least'], .6)
        X, T = bm.tidy(rows); self.assertEqual(graphs.curves(X, T, 'found', '20x0.75', 50)[:2], (4, 4)); self.assertEqual(graphs.curves(X, T, 'found', '0.75 mm deep', 50)[:2], (5, 5))

    def test_wrong_input_is_refused(self):
        with self.assertRaises(ValueError): bm.tidy([row('a', 'random', from_(1)), row('b', 'fixed list', from_(1))])
        r = row('a', 'random', from_(1)); r['steps'].pop(); self.assertRaises(ValueError, bm.tidy, [r])

    def test_a_short_scan_keeps_its_last_map(self): X, _ = bm.tidy([row('a', 'random', from_(3, 10))]); self.assertEqual(X['random']['a']['found'][0, :, 0].tolist(), [0, 0]+[1]*28); self.assertEqual(bm.report([row('a', 'random', from_(3, 10))])['scans_that_ended_early'], 1)


class Curves(unittest.TestCase):
    def test_bands_resample_whole_plates(self):
        """Against a slow, separate calculation; a plate with two holes weighs twice in 'holes found'."""
        rng = np.random.default_rng(1); D2 = ((100., 100., 30., 1.5), (300., 300., 30., 1.5)); rows = [row(f'p{i}', 'random', from_(int(rng.integers(1, 40))), k, defects=D2 if i % 2 else D2[:1]) for i in range(8) for k in range(3)]; X, T = bm.tidy(rows); n, holes, C = graphs.curves(X, T, 'found', 'all plates', 4000); self.assertEqual((n, holes), (8, 12)); ids = list(T); f = np.array([X['random'][p]['found'].mean(0).sum(1) for p in ids]); h = np.array([len(T[p]) for p in ids])
        np.testing.assert_allclose(C['random'][0], 100*f.sum(0)/12); r = np.random.default_rng(7); B = np.array([100*f[q].sum(0)/h[q].sum() for q in r.integers(0, 8, (4000, 8))]); np.testing.assert_allclose(C['random'][1], np.quantile(B, .025, 0), atol=6); np.testing.assert_allclose(C['random'][2], np.quantile(B, .975, 0), atol=6)


class Whole(unittest.TestCase):
    def test_compare_saves_scans_benchmarks_and_graphs(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch('builtins.print'):
            with unittest.mock.patch.object(graphs, 'draw') as draw: r = made_up_compare(t)
            z = json.loads((Path(t)/'made-up_scans.json').read_text()); self.assertEqual(set(z['senders']), {'all', 'P1P2'}); self.assertEqual(len(z['senders']['all']), 12*4*3); b = r['senders']['all']['benchmarks']; self.assertEqual(b['verdict'], 'clear success'); again = bm.report(z['senders']['all']); self.assertEqual(again['verdict'], b['verdict']); [np.testing.assert_allclose([again['groups'][g]['methods'][m][k] for k in ('average_score',)], [b['groups'][g]['methods'][m][k] for k in ('average_score',)], atol=2e-6) for g in b['groups'] for m in bm.METHODS]; [self.assertEqual(again['groups'][g]['methods'][m]['recordings_until_80_percent_reached_goal_1'], b['groups'][g]['methods'][m]['recordings_until_80_percent_reached_goal_1']) for g in b['groups'] for m in bm.METHODS]; self.assertAlmostEqual(b['groups']['all plates']['adaptive_AI_minus_fixed_list']['difference'], r['senders']['all']['adaptive AI minus fixed list']['difference']); self.assertAlmostEqual(b['groups']['all plates']['methods']['random']['average_score'], r['senders']['all']['random']['average'], places=6)
            self.assertEqual(draw.call_count, 40); C = list(csv.DictReader((Path(t)/'made-up_graphs/all_numbers.csv').read_text().splitlines())); self.assertEqual(len(C), 2*10*4*30); self.assertTrue(all(c['plates_are'] == 'made-up plates, not simulated, real-life effects' for c in C)); self.assertTrue(all(float(c['low_95'])-1e-4 <= float(c['value']) <= float(c['high_95'])+1e-4 for c in C)); self.assertGreater(max(float(c['value']) for c in C if c['graph'] == 'false_holes'), 0)

    def test_broken_graphs_do_not_lose_the_results(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch('builtins.print'), unittest.mock.patch.object(graphs, 'make', side_effect=RuntimeError('x')): self.assertIn('benchmarks', made_up_compare(t)['senders']['all']); self.assertTrue((Path(t)/'made-up_scans.json').exists())


class Conditions(unittest.TestCase):
    def test_the_second_list_never_touches_the_verdict(self):
        """Later work 20: the verdict uses the main opponent; the second list only gets a line of its own."""
        rows = [row(f'p{i}', m, from_(k)) for i in range(12) for m, k in zip(bm.METHODS, (14, 9, 7, 6))]; a = bm.report(rows)
        for k in (2, 20): b = bm.report(rows+[row(f'p{i}', bm.SECOND, from_(k)) for i in range(12)]); g = b['groups']['all plates']; self.assertEqual(b['verdict'], a['verdict']); self.assertEqual(g['adaptive_AI_minus_fixed_list'], a['groups']['all plates']['adaptive_AI_minus_fixed_list']); self.assertEqual(g['adaptive_AI_minus_second_fixed_list']['difference'] > 0, k == 20)

    def test_same_draws_for_all_methods_and_real_life_first(self):
        """Every draw is one bench that all methods share, in both conditions; the main result is with real-life effects and seed 0; the draws count inside their plate."""
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch('builtins.print'), unittest.mock.patch.object(graphs, 'draw'):
            seen = []; r = made_up_compare(t, seeds=(1, 2), seen=seen); self.assertEqual(sorted(seen), sorted((c, d) for c in ('normal', 'real life') for d in range(3))); self.assertEqual((r['conditions'], r['draws'], set(r['other_conditions'])), ('real life', 3, {'normal'}))
            for tag, case, got in (('made-up', 'real life', r['senders']), ('made-up_normal', 'normal', r['other_conditions']['normal'])):
                z = json.loads((Path(t)/f'{tag}_scans.json').read_text()); self.assertEqual(z['conditions'], case)
                for mode, rows in z['senders'].items():
                    self.assertEqual({(q['plate'], q['method'], q['repeat']) for q in rows}, {(f'made-up {i}', m, d) for i in range(12) for m in bm.METHODS for d in range(3)}); mine = {p: np.mean([np.mean(q['score']) for q in rows if q['plate'] == p and q['method'] == 'adaptive AI']) for p in {q['plate'] for q in rows}}; self.assertAlmostEqual(got[mode]['benchmarks']['groups']['all plates']['methods']['adaptive AI']['average_score'], np.mean(list(mine.values())), places=6)
                    other = {k: v['groups']['all plates']['methods'] for k, v in got[mode]['seeds'].items()}; self.assertEqual(set(other), {'1', '2'}); main = got[mode]['benchmarks']['groups']['all plates']['methods']; self.assertLess(other['1']['adaptive AI']['average_score'], main['adaptive AI']['average_score']); self.assertEqual(other['1']['fixed list'], main['fixed list'])          # the made-up other seeds are worse, so they were not mixed up

    def test_no_default_conditions_anywhere(self):
        import inspect
        from reconstruction_ai.large import core, examples, score
        P = inspect.Parameter; p = inspect.signature(adaptive.Bench.__init__).parameters['case']; self.assertEqual((p.kind, p.default), (P.KEYWORD_ONLY, P.empty)); self.assertIs(inspect.signature(examples.fixed_scan).parameters['case'].default, P.empty); self.assertIs(inspect.signature(score.judge).parameters['cases'].default, P.empty); self.assertRaises(ValueError, examples.fixed_scan, None, 0, None, 'nrmal')
        self.assertFalse({'case', 'cases', 'conditions'} & set(inspect.signature(adaptive.compare).parameters))          # so the final test can't differ from the checking comparison: both take the settings
        s = core.load_settings(); a = s['adaptive']; self.assertEqual((a['conditions'], a['folder'], a['draws'], a['seeds']), ('real life', 'adaptive_real_life', 5, [0, 1, 2])); self.assertEqual((a['real_life_share'], a['hidden_healthy_scan']), (s['C']['share_of_examples'], s['every_example']['hidden_healthy_scan'])); self.assertGreaterEqual(a['noise_versions'], 3*a['passes']); self.assertEqual(len({(r*3+h) % a['noise_versions'] for r in range(a['passes']) for h in range(3)}), 24)


if __name__ == '__main__': unittest.main()
