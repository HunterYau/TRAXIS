import unittest

import numpy as np
import torch

from adaptive_ai.adapter import CrossFit, RealReconstructor, check_final_test, check_unseen
from adaptive_ai.rule import Geometry
from adaptive_ai.score import SmoothTruth
from adaptive_ai.selector import Net, Scale, Selector
from adaptive_ai.setup import build_options, load_config
from reconstruction_ai.model import ModelConfig, build_model

SAMPLE = dict(observable='voltage_v', domain_type='simulation'); T = 256
BASE = ModelConfig(output_size=64, width=4, embedding=16, heads=2)
ACC = ModelConfig(architecture='accuracy', accuracy_version=2, output_size=64, heads=2, accuracy_width=8, accuracy_embedding=16, accuracy_ffts=(16, 32, 64), accuracy_checkpoint=False, roi_count=2, roi_size=16, roi_threshold=0.)


def recon(cfg, n=2, passes=1):
    ms = []
    for i in range(n): torch.manual_seed(i); ms.append(build_model(cfg).eval())
    return RealReconstructor(ms, build_options(load_config()), SAMPLE, dt_s=5e-7, passes=passes)


def signals(n, seed=0): return np.random.default_rng(seed).normal(0, 1, (n, 2, T)).astype(np.float32)


class Adapter(unittest.TestCase):
    def test_maps_for_zero_one_and_many(self):
        for c in (BASE, ACC):
            r = recon(c); x = signals(5); m = r.maps([[], [3], [3, 50, 7, 200, 90]], T, [x[:0], x[:1], x])
            for k, v in m.items(): self.assertEqual(v.shape, (3, 64, 64)); self.assertTrue(torch.isfinite(v).all())
            self.assertTrue(((m['probability'] >= 0) & (m['probability'] <= 1)).all()); self.assertGreater(float((m['probability'][0]-m['probability'][2]).abs().max()), 0)

    def test_padding_and_order_do_not_matter(self):
        for c in (BASE, ACC):
            r = recon(c); x = signals(4); a = r.maps([[3, 50, 7, 9]], T, [x]); b = r.maps([[9, 3, 7, 50], [1]], T, [x[[3, 0, 2, 1]], x[:1]])
            for k in a: np.testing.assert_allclose(a[k][0], b[k][0], atol=2e-5)

    def test_reused_encodings_equal_the_normal_method(self):
        for c in (BASE, ACC):
            r = recon(c); x = signals(6); sets = [[3, 50, 7], [], [3, 50, 7, 200], [90]]; rows = [[0, 1, 2], [], [0, 1, 2, 5], [4]]; before = [id(m.encoder) for m in r.models]; a = r.maps(sets, T, [x[i] for i in rows]); b = r.maps(sets, T, encodings=r.encode(x, chunk=4), rows=rows)
            for k in a: np.testing.assert_allclose(a[k], b[k], atol=1e-5, err_msg=f'{c.architecture} {k}')
            self.assertEqual(before, [id(m.encoder) for m in r.models])

    def test_dropout_passes_give_uncertainty(self):
        r = recon(BASE, 1, passes=4); x = signals(3); torch.manual_seed(5); a = r.maps([[1, 2, 3]], T, [x]); torch.manual_seed(5); b = r.maps([[1, 2, 3]], T, encodings=r.encode(x), rows=[[0, 1, 2]])
        for k in a: np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        self.assertGreater(float((a['variance']-recon(BASE, 1).maps([[1, 2, 3]], T, [x])['variance']).abs().max()), 0)

    def test_option_gains_match_one_by_one(self):
        cfg = load_config(); cfg['map_size'] = 64; r = recon(BASE); past = signals(3); new = signals(8, 1).reshape(2, 4, 2, T); cand = [9, 60, 120, 279]; t = SmoothTruth(cfg, [[200., 300., 30., 1.]]); g = r.option_gains([3, 50, 7], past, cand, new, t); score = lambda m: t.score(t.sums_of_maps(m['probability'], m['loss']))
        base = score(r.maps([[3, 50, 7]], T, [past]))[0]
        for d in range(2):
            for j, o in enumerate(cand): self.assertAlmostEqual(float(g[d, j]), float(score(r.maps([[3, 50, 7, o]], T, [np.concatenate([past, new[d, j][None]])]))[0]-base), places=4)

    def test_selector_runs_on_real_model_maps(self):
        cfg = load_config(); cfg['map_size'] = 64; r = recon(BASE); geo = Geometry(cfg, r.opt); s = Selector(geo, [Net(geo)], Scale([[0., 0., 1., 1.], [4., 0., 1., 1.]]), dict(low=[-1e9]*19, high=[1e9]*19)); x = signals(4); pick = s(r.view([[3, 50], [7, 9]], T, [x[:2], x[2:]])); self.assertEqual(len(pick), 2); self.assertFalse({3, 50} & {pick[0]} or {7, 9} & {pick[1]})


def prov(train, val=(), cal=()): return dict(training_groups=list(train), validation_groups=list(val), calibration_groups=list(cal), training_geometry_ids=['g'+t for t in train], validation_geometry_ids=['g'+t for t in val])


class Overlap(unittest.TestCase):
    def test_refuses_known_plates(self):
        check_unseen([('d', 'gd')], [prov('ab', 'c')], 'selector training')
        for bad in (('a', 'x'), ('c', 'x'), ('new', 'ga'), ('k', 'x')):
            with self.assertRaises(ValueError): check_unseen([bad], [prov('ab', 'c', 'k')], 'selector training')
        with self.assertRaises(ValueError): check_unseen([('d', 'gd')], [{}], 'selector training')

    def test_crossfit(self):
        cf = CrossFit([('m1', [prov('ab')]), ('m2', [prov('cd')])]); self.assertEqual(cf.models_for('a', 'ga'), 'm2'); self.assertEqual(cf.models_for('c', 'gc'), 'm1')
        with self.assertRaises(ValueError): CrossFit([('m1', [prov('ab')]), ('m2', [prov('ac')])]).models_for('a', 'ga')

    def test_final_test_plates_are_new(self):
        meta = dict(training_plates=['train-1'], early_stopping_plates=['v-1'], selection_plates=['v-1', 'v-2']); check_final_test(['test-1'], meta, ['c-1'])
        for bad in ('train-1', 'v-2', 'c-1'):
            with self.assertRaises(ValueError): check_final_test(['test-1', bad], meta, ['c-1'])


if __name__ == '__main__': unittest.main()
