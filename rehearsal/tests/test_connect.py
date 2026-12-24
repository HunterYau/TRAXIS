"""Do both AIs mean the same thing? Off-centre defects catch flips and swapped axes; cached and normal predictions must match; no leaks."""
import unittest

import numpy as np
import torch

from adaptive_ai.adapter import RealReconstructor
from adaptive_ai.score import SmoothTruth, find_defects
from adaptive_ai.setup import grid_mm
from reconstruction_ai.model import ModelConfig, build_model
from rehearsal.common import CFG, DT, KHZ, OPT, T, scale_table
from rehearsal.connect import SAMPLE, Judge, Linked, RealScans, encode_plates, start_map
from rehearsal.plates import SYMMETRY, WORLD, Plates, truth_maps, turn
from rehearsal.signals import Maker
from rehearsal.tests.test_signals import FLAT

SCALE = dict(rms=1., per_frequency=[dict(frequency_hz=k*1e3, signal_rms=1.+i, change_rms=.3+i) for i, k in enumerate(KHZ)]); D = [(330., 120., 30., 1.5)]


def small(seed=0, physics='none'): torch.manual_seed(seed); return build_model(ModelConfig(output_size=128, width=8, embedding=16, heads=2, temporal_bins=16)).eval()


def plates(defects=(D, [], [(120., 380., 18., .8), (400., 300., 35., 1.9)]), maker=None):
    M = maker or Maker(FLAT(), 'cpu', order=0); H = M.healthy(); u = H.reshape(28, 5, T).square().mean((0, 2)).sqrt(); n = lambda y: (y.reshape(28, 5, T)/u[None, :, None]).reshape(140, T)
    return Plates('x', 'cpu', dict(ids=[f'p{i}' for i in range(len(defects))], defects=[list(d) for d in defects], pair=['']*len(defects), change=torch.stack([n(M.change(d)) for d in defects]).half(), healthy=n(H).float(), unit=u.float()))


class Agreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.P = plates(); cls.link = Linked([small(0), small(1)], SCALE, start_map([D, [], D])); cls.enc, cls.energy = encode_plates(cls.link, cls.P, range(3)); cls.link.change_level = torch.ones(5)

    def test_map_direction_cell_centres_and_depth(self):
        m = truth_maps(D, 'cpu'); g = grid_mm(128); w = m[0].numpy(); x, y = (g[..., i][w > 0].mean() for i in (0, 1)); self.assertLess(abs(x-330), 2); self.assertLess(abs(y-120), 2); self.assertAlmostEqual(float(m[1].max()), 1.5)
        J = Judge(D); np.testing.assert_array_equal(J.truth.mask, w > 0); f, = find_defects(CFG, m[0].numpy(), m[1].numpy()); self.assertLess(np.hypot(f['x']-330, f['y']-120), 2)
        from plate_recordings.core import maps                       # the physics-simulated plates' own label maps
        a = maps([.5, .5, .003175], [dict(center_m=[.33, .12], diameter_m=.03, depth_m=.0015)], 512); coarse = a['footprint'].reshape(128, 4, 128, 4).mean((1, 3)) >= .5; self.assertLess(np.sum(coarse != (w > 0)), 4)

    def test_perfect_map_scores_perfectly_and_a_flipped_one_does_not(self):
        m = truth_maps(D, 'cpu'); good = dict(probability=m[:1], loss=m[1:2], depth=m[1:2]); self.assertGreater(1-np.dot(np.nan_to_num(Judge(D)(good)['errors']), list(CFG['score']['weights'].values())), .9)
        for bad in (m.flip(-1), m.flip(-2), m.transpose(-1, -2)): self.assertEqual(Judge(D)(dict(probability=bad[:1], loss=bad[1:2], depth=bad[1:2]))['facts'][1], 1)

    def test_model_input_is_what_the_loader_makes(self):
        """Sensors, frequency, units, plate size and flag, in the loader's own order."""
        o = int(np.flatnonzero((OPT.tx == 2) & (OPT.rx == 7) & (OPT.freq == 3))[0]); want = [.92, .08, .08, .5, .25, .2, 0., .5, .5, 3.175]
        for b in (0, 1): np.testing.assert_allclose(self.link.ctx[b, o].numpy(), [*want, b], rtol=1e-6)
        self.assertEqual(OPT.name(o), 'P3>P8@250')

    def test_symmetry_of_signals_and_maps_agrees(self):
        M = Maker(FLAT(), 'cpu', order=1); y = M.change(D)[OPT.und]; g = torch.tensor(grid_mm(128), dtype=torch.float32)
        for k, f, p in SYMMETRY[1::2]:
            m = turn(truth_maps(D, 'cpu')[:1], k, f)[0]; x, z = ((g[..., i]*m).sum()/m.sum() for i in (0, 1)); c = min(((a, b) for a in (330, 170, 120, 380) for b in (330, 170, 120, 380)), key=lambda q: abs(q[0]-x)+abs(q[1]-z)); new = M.change([(*map(float, c), 30., 1.5)])[OPT.und]
            self.assertLess(float((new[p]-y).abs().max()/y.abs().max()), 1e-6)

    def test_cached_and_normal_predictions_match(self):
        sets = [[5, 77, 200], [1, 279, 30, 31], [9]]; x = [self.link.inputs(*self.P.fixed(i))[s] for i, s in enumerate(sets)]; a = self.link.maps_direct(sets, x, [1, 1, 1]); b = self.link.maps_of(sets, self.enc, [[i*280+o for o in s] for i, s in enumerate(sets)], [1, 1, 1])
        for k in a: np.testing.assert_allclose(a[k].numpy(), b[k].numpy(), atol=2e-5)

    def test_same_as_the_adaptive_adapter(self):
        """The unchanged RealReconstructor gives the same maps when a healthy recording exists."""
        o = [5, 77, 200]; x = self.link.inputs(*self.P.fixed(0))[o]; old = RealReconstructor(self.link.models, OPT, SAMPLE, DT).maps([o], T, [x]); new = self.link.maps_of([o], self.enc, [o], [True])
        for k in old: np.testing.assert_allclose(old[k].numpy(), new[k].numpy(), atol=2e-5)

    def test_missing_healthy_recording_is_flagged_not_zero_change(self):
        a, b = self.P.fixed(0); x = self.link.inputs(a, None)[:4]; y = self.link.inputs(a, a)[:4]; m = self.link.maps_direct([[0, 1, 2, 3]], [x], [False]); z = self.link.maps_direct([[0, 1, 2, 3]], [y], [True]); self.assertGreater(float((m['loss']-z['loss']).abs().max()), 0)
        s = RealScans(self.link, self.enc, self.energy, [0], baseline=[False]); s.acquire([3]); self.assertEqual(float(s.view(False).recordings[0, 3, 0]), 1.)

    def test_what_if_changes_only_the_new_recording(self):
        s = RealScans(self.link, self.enc, self.energy, [0]); [s.acquire([o]) for o in (4, 90)]; before = {k: v.clone() for k, v in s.maps().items()}; truth = SmoothTruth(CFG, D); opts = [7, 100, 201]; gain, now = s.what_if(0, opts, truth); x = self.link.inputs(*self.P.fixed(0)); sc = lambda m: float(truth.score(truth.sums_of_maps(m['probability'], m['loss']))[0])
        for g, o in zip(gain, opts): self.assertAlmostEqual(float(g), sc(self.link.maps_direct([[4, 90, o]], [x[[4, 90, o]]], [1]))-sc(self.link.maps_direct([[4, 90]], [x[[4, 90]]], [1])), delta=2e-5)
        for k in before: torch.testing.assert_close(before[k], s.maps()[k], rtol=0, atol=0)
        self.assertEqual(s.history[0], [4, 90])

    def test_view_holds_no_truth_and_no_unmeasured_recording(self):
        """Changing every hidden recording and the truth leaves the view unchanged."""
        s = RealScans(self.link, self.enc, self.energy, [0]); s.acquire([12]); v = s.view(); e2 = [[t.clone() for t in m] for m in self.enc]; hide = torch.ones(3*280, dtype=torch.bool); hide[12] = False; [t.__setitem__(hide, 99.) for m in e2 for t in m]; en = self.energy.clone().flatten(); en[hide] = 99.; w = RealScans(self.link, e2, en.reshape(3, 280), [0]); w.acquire([12]); w = w.view()
        for k in v.maps: torch.testing.assert_close(v.maps[k], w.maps[k], rtol=0, atol=0)
        torch.testing.assert_close(v.recordings, w.recordings); self.assertFalse(any('truth' in k or 'defect' in k for k in vars(v)))

    def test_start_map_agrees_with_itself_and_is_the_same_for_all(self):
        s = start_map([D, [], D]); torch.testing.assert_close(s['probability']*s['depth'], s['loss']); self.assertAlmostEqual(float(s['probability'].max()), 2/3, places=5); self.assertAlmostEqual(float(s['variance'].max()), 1.5**2*2/9, places=5)
        a = RealScans(self.link, self.enc, self.energy, [0, 2]).maps(); torch.testing.assert_close(a['loss'][0], a['loss'][1], rtol=0, atol=0); torch.testing.assert_close(a['loss'][0], s['loss'], rtol=0, atol=0)
        m = self.link.maps_of([[5]], self.enc, [[5]], [1]); torch.testing.assert_close(m['probability']*m['depth'], m['loss'], rtol=1e-4, atol=1e-6)

    def test_repeated_or_unavailable_recordings_are_refused(self):
        s = RealScans(self.link, self.enc, self.energy, [0], available=[OPT.tx == 0])
        with self.assertRaises(ValueError): s.acquire([40])
        s.acquire([3])
        with self.assertRaises(ValueError): s.acquire([3])
        with self.assertRaises(ValueError): self.link.maps_of([[1, 1]], self.enc, [[1, 1]], [1])

    def test_fixed_recordings_never_change(self):
        a, b = self.P.fixed(2), self.P.fixed(2); torch.testing.assert_close(a, b, rtol=0, atol=0); self.assertGreater(float((a[0]-self.P.fixed(2, 1)[0]).abs().max()), 0)


if __name__ == '__main__': unittest.main()
