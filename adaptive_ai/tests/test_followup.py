import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from adaptive_ai import compare as C, train as T
from adaptive_ai.engine import run
from adaptive_ai.methods import Random, load_design
from adaptive_ai.rule import Geometry
from adaptive_ai.score import Truth
from adaptive_ai.selector import Net, Scale, Selector, save
from adaptive_ai.setup import load_config
from adaptive_ai.tests.common import small
from adaptive_ai.world import Bank, make_plate, make_split


def loose(): return dict(low=[-1e9]*19, high=[1e9]*19)


class Reverses(unittest.TestCase):
    def test_blocked_and_untrained_never_pick_a_reverse(self):
        cfg, opt, bank = small(); geo = Geometry(cfg, opt); torch.manual_seed(0); net = Net(geo); torch.nn.init.normal_(net.scorer[-1].weight, std=.5); p = [make_plate(cfg, opt, 'train', 900+i, 1+i) for i in range(2)]; truths = [Truth(cfg, q.defects) for q in p]; share = {}
        with torch.no_grad(): net.option[0].weight[:, 4] += 3                                        # a selector that reacts strongly to "reverse already done"
        for mode in ('allowed', 'blocked', 'untrained'):
            o = run(cfg, bank, p, truths, [0, 0], Selector(geo, [net], Scale([[0, 0, 1e-3, .01], [4, 0, 1e-3, .01]]), loose(), reverses=mode), 40, [40])['options']; share[mode] = np.mean([opt.reverse[x] in set(v[:i].tolist()) for v in o for i, x in enumerate(v)])
        self.assertEqual((share['blocked'], share['untrained']), (0, 0)); self.assertGreater(share['allowed'], 0)

    def test_blocking_changes_nothing_until_a_reverse_wins(self):
        cfg, opt, bank = small(); geo = Geometry(cfg, opt); torch.manual_seed(1); net = Net(geo); torch.nn.init.normal_(net.scorer[-1].weight, std=.05); p = [make_plate(cfg, opt, 'train', 910, 2)]; t = [Truth(cfg, p[0].defects)]; sc = Scale([[0, 0, 1e-3, .01], [4, 0, 1e-3, .01]])
        a, b = (run(cfg, bank, p, t, [0], Selector(geo, [net], sc, loose(), reverses=m), 30, [30])['options'][0].tolist() for m in ('allowed', 'blocked')); k = next((i for i, x in enumerate(a) if opt.reverse[x] in a[:i]), 30); self.assertEqual(a[:k], b[:k])

    def test_training_ignores_reverses_when_asked(self):
        cfg, opt, _ = small(); geo = Geometry(cfg, opt); f = torch.zeros(1, 280, 12); f[0, 7, 4] = 1; part = dict(image=torch.zeros(1, 8, 64, 64).half(), facts=f, globals=torch.zeros(1, 7), ok=torch.ones(1, 280, dtype=torch.bool), gain=torch.zeros(1, 280), summary=torch.zeros(1, 19), count=torch.tensor([3]), plate=['train_b-0001'])
        with tempfile.TemporaryDirectory() as d, mock.patch('adaptive_ai.train.RUNS', Path(d)):
            (Path(d)/'states/x').mkdir(parents=True); torch.save(part, Path(d)/'states/x/a.pt'); self.assertTrue(T.load_states(['x'], geo)['ok'].all()); ok = T.load_states(['x'], geo, True)['ok']; self.assertEqual(torch.nonzero(~ok).tolist(), [[0, 7]])
            torch.save(dict(part, plate=['test_b-0001']), Path(d)/'states/x/b.pt')
            with self.assertRaises(ValueError): T.load_states(['x'], geo)


class Models(unittest.TestCase):
    def test_saved_selector_keeps_its_start_and_reverse_rule(self):
        cfg, opt, _ = small(); geo = Geometry(cfg, opt); self.assertIsNone(load_design(opt, T.DESIGN, 0))
        with tempfile.TemporaryDirectory() as d, mock.patch('adaptive_ai.train.RUNS', Path(d)):
            (Path(d)/'models').mkdir()
            for name, start, rev in (('a', 0, True), ('b', 2, False)): save(Path(d)/f'models/{name}.pt', [Net(geo)], Scale([[0, 0, 1e-3, .01], [4, 0, 1e-3, .01]]), loose(), dict(start_length=start, no_reverses=rev))
            a, b, c = (T.load_spec(s, opt, geo)[0] for s in ('a', 'b', 'b+blocked')); self.assertIsNone(a.start); self.assertEqual(b.start.length, 2); self.assertEqual((a.reverses, b.reverses, c.reverses), ('untrained', 'allowed', 'blocked'))
            m = C.make_methods(opt, geo, 2, {'selector': 'a', 'original selector': 'b'}); self.assertEqual(m['original selector'].start.length, 2)


class Plates(unittest.TestCase):
    def test_new_test_plates_are_new_and_enough(self):
        cfg = load_config(); opt = small()[1]; ids = {s: {p.id for p in make_split(cfg, opt, s)} for s in cfg['splits'] if s != 'seed'}; t = make_split(cfg, opt, 'test_b'); self.assertGreaterEqual(sum(len(p.defects) > 0 for p in t), 100); self.assertTrue(any(not len(p.defects) for p in t)); new = ids.pop('test_b')
        self.assertFalse(new & set().union(*ids.values())); every = [p.defects.tobytes() for s in cfg['splits'] if s != 'seed' for p in make_split(cfg, opt, s) if len(p.defects)]; self.assertEqual(len(every), len(set(every)))

    def test_collect_refuses_other_plates(self):
        with self.assertRaises(ValueError): T.collect('x', splits=('validation_b',))


class Diagnosis(unittest.TestCase):
    def test_added_true_layout_wins_without_noise(self):
        from adaptive_ai.targets import plain, world_of
        cfg, opt, _ = small(); p = plain(cfg, opt, make_plate(cfg, opt, 'train', 920, 3), noise=False, differences=False); bank = Bank(cfg, 'cpu', opt, [p.defects]); self.assertEqual(bank.count, small()[2].count+1); np.testing.assert_array_equal(bank.idx[:-1, 0][bank.idx[:-1, 0] < 1500], small()[2].idx[:, 0][small()[2].idx[:, 0] < 1500])
        r = run(cfg, bank, [p], [Truth(cfg, p.defects)], [0], Random(opt), 60, [60]); self.assertTrue(r['met'][0, 0])

    def test_best_fit_finds_the_truth_without_noise(self):
        from adaptive_ai.targets import best_fit, plain
        from adaptive_ai.world import recordings
        cfg, opt, _ = small(); ps = [plain(cfg, opt, make_plate(cfg, opt, 'train', 930+i, 2), noise=False, differences=False) for i in range(3)]; y = torch.tensor(np.stack([recordings(cfg, opt, p, 0) for p in ps])); o = torch.tensor(np.stack([np.random.default_rng(i).permutation(280)[:60] for i in range(3)]))
        d = torch.tensor(np.stack([p.defects for p in ps]), dtype=torch.float32); start = d+torch.tensor([4., -4, 2, .1]); f = best_fit(cfg, opt, start, y, o); self.assertLess(float((f-d).abs().amax((0, 1))[:2].max()), .3); self.assertLess(float((f-d).abs()[..., 3].max()), .05)

    def test_checks_agree_with_the_strict_targets(self):
        from adaptive_ai.score import strict
        from adaptive_ai.targets import CHECKS, checks, picture
        cfg, opt, _ = small()
        for i, move in enumerate(([0, 0, 0, 0], [7, 0, 0, 0], [0, 0, 8, 0], [0, 0, 0, .4])):
            d = np.array([[150., 150, 25, 1.], [340, 330, 30, 1.2]]); t = Truth(cfg, d); e = d.copy(); e[0] += move; m = picture(cfg, e); c = checks(cfg, *m, t); self.assertEqual(all(c.values()), strict(cfg, *m, t)[2]); self.assertEqual(all(c.values()), i == 0); self.assertEqual([k for k in CHECKS if not c[k]], [[], ['location'], ['diameter'], ['depth']][i])


if __name__ == '__main__': unittest.main()
