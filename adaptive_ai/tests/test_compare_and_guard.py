import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from adaptive_ai import compare as C
from adaptive_ai.guard import Guard, Stop, used_seconds
from adaptive_ai.methods import FixedList, Random, Rule
from adaptive_ai.rule import Geometry
from adaptive_ai.setup import load_config
from adaptive_ai.tests.common import small
from adaptive_ai.train import TRAIN, load_states, missing_for, refresh_rule
from adaptive_ai.world import make_plate, make_split


class Comparison(unittest.TestCase):
    def test_interval_and_plate_first_averaging(self):
        r = C.interval([.1]*29+[.2]); self.assertAlmostEqual(r['difference'], .1033, places=3); self.assertGreater(r['low'], .09); self.assertEqual(r['plates'], 30)
        cfg, _, _ = small(); e = lambda v: np.full((31, 7), v); runs = [dict(method='m', view='normal', plate='a', errors=e(0.))]*9+[dict(method='m', view='normal', plate='b', errors=e(1.))]
        self.assertAlmostEqual(np.mean([C.main_number(v) for v in C.table(cfg, runs, {})['m'].values()]), .5)

    def test_jobs_spread_repeats_over_noise_draws(self):
        j = C.jobs_for([], ['random', 'selector'], 20, 2, True, ['selector']); self.assertEqual(sum(x[0] == 'random' for x in j), 20); self.assertEqual(sum(x[0] == 'random' and x[1] == 0 for x in j), 10)
        self.assertEqual([x for x in j if x[0] == 'selector'], [('selector', 0, 0, None), ('selector', 1, 0, None), ('selector', 0, 0, 'overconfident'), ('selector', 1, 0, 'overconfident')]); self.assertEqual(sum(x[0] == 'oracle' for x in j), 2)

    def test_run_save_resume_and_summary(self):
        cfg, opt, bank = small(); geo = Geometry(cfg, opt); plates = [make_plate(cfg, opt, 'train', 700+i, 1+i % 3) for i in range(3)]; start = FixedList(opt, [[3], [99]]); M = {'random without reverses': Random(opt), 'same start, then random': Random(opt, start=start), 'uncertainty rule': Rule(geo, start)}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); jobs = C.jobs_for(plates, M, 2, 1, False); C.execute(cfg, opt, plates, jobs, M, d, None, bank, geo); before = {f: f.stat().st_mtime_ns for f in d.glob('*.npz')}; C.execute(cfg, opt, plates, jobs, M, d, None, bank, geo); self.assertEqual(before, {f: f.stat().st_mtime_ns for f in d.glob('*.npz')})
            runs = C.read(d); self.assertEqual({r['method'] for r in runs}, set(M)); s = C.summarize(cfg, opt, runs, plates); self.assertEqual(s['damaged']['uncertainty rule']['plates'], 3); self.assertIn('random without reverses', s['damaged']['uncertainty rule']['versus']); self.assertEqual(s['choices']['random without reverses']['reverse_share'], 0)
            C.write_runs(cfg, opt, runs, d/'r.jsonl.gz', dict(split='x')); import gzip; rows = [json.loads(x) for x in gzip.open(d/'r.jsonl.gz', 'rt')]; self.assertEqual(len(rows), 1+len(runs)); self.assertEqual(len(rows[1]['options']), 50); self.assertEqual(len(rows[1]['score']), 31)

    def test_freeze_plan_meets_the_request(self):
        cfg = load_config(); t = cfg['splits']['test']; self.assertGreaterEqual(t['one']+t['two']+t['three'], 30); self.assertGreater(t['healthy'], 0); self.assertEqual(C.PLAN['repeats'], 20); self.assertEqual(C.COUNTS, [*range(1, 31), 50]); self.assertAlmostEqual(sum(cfg['score']['weights'].values()), 1)


class TrainingData(unittest.TestCase):
    def test_other_splits_are_refused(self):
        cfg, opt, _ = small(); geo = Geometry(cfg, opt); part = dict(image=torch.zeros(1, 8, 64, 64).half(), facts=torch.zeros(1, 280, 12), globals=torch.zeros(1, 7), ok=torch.ones(1, 280, dtype=torch.bool), gain=torch.zeros(1, 280), summary=torch.zeros(1, 19), count=torch.tensor([3]))
        with tempfile.TemporaryDirectory() as d, mock.patch('adaptive_ai.train.RUNS', Path(d)):
            (Path(d)/'states/0').mkdir(parents=True); torch.save(dict(part, plate=['train-0001']), Path(d)/'states/0/a.pt'); self.assertEqual(len(load_states([0], geo)['count']), 1); torch.save(dict(part, plate=['validation-0001']), Path(d)/'states/0/b.pt')
            with self.assertRaises(ValueError): load_states([0], geo)

    def test_stored_rule_ranking_equals_the_live_one(self):
        from adaptive_ai.tests.test_selector import scans; from adaptive_ai.selector import Inputs
        cfg, opt, bank = small(); geo = Geometry(cfg, opt); x = Inputs(geo)(scans(cfg, opt, bank, 2, 6).view()); d = dict(image=x['image'].half(), facts=x['facts'].clone(), ok=x['ok'], count=torch.tensor([6, 6])); d['facts'][..., 0] = 0; refresh_rule(geo, d); np.testing.assert_allclose(d['facts'][..., 0], x['facts'][..., 0], atol=.02)

    def test_missing_sensor_switch(self):
        _, opt, _ = small(); s, a = missing_for(np.random.default_rng(0), opt, 50, False); self.assertFalse(s.any()); self.assertTrue(a.all()); s, a = missing_for(np.random.default_rng(0), opt, 200); self.assertTrue(s.any())
        for i in np.flatnonzero(s.any(1)): self.assertFalse(a[i][np.isin(opt.tx, np.flatnonzero(s[i]))].any())
        self.assertFalse(TRAIN['miscalibrated_uncertainty'])


class Limits(unittest.TestCase):
    def test_stops_on_ram_and_records_failures(self):
        cfg = copy.deepcopy(load_config())
        with tempfile.TemporaryDirectory() as d:
            led = Path(d)/'l.jsonl'; cfg['limits']['rss_mib'] = 10
            with self.assertRaises(Stop):
                with Guard(cfg, 'x', device='cpu', ledger=led): pass
            cfg['limits'].update(rss_mib=10**6, free_ram_mib=10**7)
            with self.assertRaises(Stop):
                with Guard(cfg, 'x', device='cpu', ledger=led): pass
            led.write_text('{"seconds": 5}\n{"seconds": 7.5}\n'); self.assertEqual(used_seconds(led), 12.5)


if __name__ == '__main__': unittest.main()
