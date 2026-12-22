import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from adaptive_ai.engine import Scans, overconfident, run
from adaptive_ai.methods import FixedList, Oracle, Random, Rule, unsure
from adaptive_ai.rule import Geometry, choose, rule_score
from adaptive_ai.score import SmoothTruth, Truth
from adaptive_ai.selector import IMAGE, Inputs, Net, Scale, Selector, load, save, summary, training_limits
from adaptive_ai.setup import symmetries
from adaptive_ai.tests.common import small
from adaptive_ai.train import loss_fn
from adaptive_ai.world import make_plate, recordings

WIDE = dict(low=[-1e9]*19, high=[1e9]*19)


def parts():
    cfg, opt, bank = small(); return cfg, opt, bank, Geometry(cfg, opt)


def trained_like(geo, seed=0):
    torch.manual_seed(seed); n = Net(geo); torch.nn.init.normal_(n.scorer[-1].weight, std=.5); return n.eval()


def scans(cfg, opt, bank, n=2, steps=5, change=None, **kw):
    plates = [make_plate(cfg, opt, 'train', 700+i, 1+i % 3) for i in range(n)]; hid = np.stack([recordings(cfg, opt, p, 0) for p in plates]); picks = np.random.default_rng(4).permutation(280)[:steps]
    if change: hid, plates = change(hid, plates, picks)
    s = Scans(bank, plates, hid, **kw)
    for o in picks: s.acquire([o]*n)
    return s


class Leaks(unittest.TestCase):
    def test_hidden_signals_and_truth_never_change_the_choice(self):
        cfg, opt, bank, geo = parts(); sel = Selector(geo, [trained_like(geo)], Scale([[0., 0., 1., 1.], [4., 0., 1., 1.]]), WIDE); a = scans(cfg, opt, bank)
        def tamper(hid, plates, picks):
            other = np.setdiff1d(np.arange(280), picks); hid = hid.copy(); hid[:, other] = np.random.default_rng(9).normal(0, 50, hid[:, other].shape); return hid, [make_plate(cfg, opt, 'train', 800+i, 3) for i in range(len(plates))]
        b = scans(cfg, opt, bank, change=tamper)
        for pol in (sel, Rule(geo)): self.assertEqual(pol(a.view()), pol(b.view()))
        for k in ('image', 'facts', 'globals'): self.assertTrue(torch.equal(sel.inputs(a.view())[k], sel.inputs(b.view())[k]), k)
        def acquired(hid, plates, picks): hid = hid.copy(); hid[:, picks] += .5; return hid, plates
        self.assertFalse(torch.equal(sel.scores(a.view())[1], sel.scores(scans(cfg, opt, bank, change=acquired).view())[1]))

    def test_view_holds_no_hidden_data(self):
        cfg, opt, bank, _ = parts(); v = scans(cfg, opt, bank).view(); self.assertTrue((v.recordings[~v.acquired] == 0).all()); self.assertEqual(set(vars(v)), {'maps', 'recordings', 'acquired', 'remaining', 'missing_sensors', 'history', 'count'})

    def test_cannot_measure_twice_or_missing(self):
        cfg, opt, bank, _ = parts(); s = Scans(bank, [make_plate(cfg, opt, 'train', 1, 1)], np.zeros((1, 280, 6), np.float32), opt.available([0])[None]); s.acquire([200])
        with self.assertRaises(ValueError): s.acquire([200])
        with self.assertRaises(ValueError): s.acquire([0])


class RuleTests(unittest.TestCase):
    def test_choice_does_not_depend_on_list_order(self):
        cfg, opt, bank, geo = parts(); s = scans(cfg, opt, bank); v = s.view(); r = rule_score(geo, unsure(v.maps), v.acquired); p = torch.randperm(280, generator=torch.Generator().manual_seed(1)); a = choose(r, v.remaining, geo.tie); b = choose(r[:, p], v.remaining[:, p], geo.tie[p])
        self.assertTrue(torch.equal(a, p[b]))

    def test_frequency_responds_to_past_measurements(self):
        """On one path: the used frequency falls behind the others, and different pasts lead to different next frequencies."""
        cfg, opt, bank, geo = parts(); u = torch.ones(1, 64, 64)*.05; path = [i for i in range(280) if opt.name(i).startswith('P1>P5')]; free = torch.zeros(1, 280, dtype=torch.bool); start = rule_score(geo, u, free)[0, path]; self.assertGreater(float(start.std()), 1e-3); nxt = []
        for f in range(5):
            acq = free.clone(); acq[0, path[f]] = True; r = rule_score(geo, u, acq)[0, path]; drop = (start-r); self.assertEqual(int(drop.argmax()), f); self.assertGreater(float(drop[f]-drop.min()), .05); rem = torch.zeros(1, 280, dtype=torch.bool); rem[0, path] = True; nxt.append(int(opt.freq[int(choose(rule_score(geo, u, acq), rem & ~acq, geo.tie))]))
        self.assertGreater(len(set(nxt)), 1)

    def test_reverse_is_worth_little(self):
        _, opt, _, geo = parts(); u = torch.ones(1, 64, 64)*.05; acq = torch.zeros(1, 280, dtype=torch.bool); acq[0, 7] = True; d = rule_score(geo, u, torch.zeros_like(acq))-rule_score(geo, u, acq); self.assertAlmostEqual(float(d[0, opt.reverse[7]]), float(d.max()), places=5)

    def test_looks_where_the_map_is_unsure(self):
        cfg, opt, _, geo = parts(); u = torch.full((1, 64, 64), 1e-4); u[0, 5:12, 28:36] = .5; o = int(choose(rule_score(geo, u, torch.zeros(1, 280, dtype=torch.bool)), torch.ones(1, 280, dtype=torch.bool), geo.tie)); self.assertTrue({opt.tx[o], opt.rx[o]} & {0, 1, 2}); self.assertLess(min(opt.sensors[opt.tx[o]][1], opt.sensors[opt.rx[o]][1]), 100)


class SelectorTests(unittest.TestCase):
    def test_untrained_selector_is_the_rule(self):
        cfg, opt, bank, geo = parts(); s = scans(cfg, opt, bank, 3); n = Net(geo); size = sum(p.numel() for p in n.parameters()); self.assertTrue(50_000 <= size <= 300_000, size); sel = Selector(geo, [n], Scale([[0., 0., .5, 2.], [4., 0., .1, 1.]]), WIDE); self.assertEqual(sel(s.view()), Rule(geo)(s.view()))

    def test_small_defects_stay_visible(self):
        """A 10 mm defect changes the 64x64 input clearly wherever it sits, and reaches the features of the paths near it."""
        cfg, opt, bank, geo = parts(); from adaptive_ai.world import coverage
        inp = Inputs(geo); net = trained_like(geo); s = scans(cfg, opt, bank, 1, 2); v = s.view(); base = {k: torch.zeros_like(t) for k, t in v.maps.items()}
        for x, y in ((250., 250.), (252.6, 131.3), (377.9, 403.1)):
            c = coverage([[x, y, 10., 1.]], 128); m = {'probability': c*.6, 'loss': c*.6, 'depth': (c > 0).float(), 'variance': c*.24}; v.maps = base; a = inp(v); v.maps = m; b = inp(v)
            self.assertGreater(float((b['image']-a['image'])[0, IMAGE.index('probability_max')].max()), .5); self.assertGreater(float((b['image']-a['image'])[0, IMAGE.index('probability')].max()), .15)
            with torch.no_grad(): d = (net(b['image'], a['facts'], a['globals'], inp.fixed)-net(a['image'], a['facts'], a['globals'], inp.fixed)).abs()[0]
            self.assertGreater(float(d.max()), 1e-3); self.assertGreater(float((b['facts']-a['facts'])[0, :, 7].max()), .1)

    def test_turned_plate_gives_turned_inputs(self):
        """The rotation/flip used in training equals really turning the plate."""
        cfg, opt, bank, geo = parts(); inp = Inputs(geo); s = scans(cfg, opt, bank, 1, 4); v = s.view(); a = inp(v)
        for k, flip, perm in symmetries(opt):
            t = lambda m: (torch.rot90(m, k, (-2, -1)).flip(-1) if flip else torch.rot90(m, k, (-2, -1))); inv = np.argsort(perm); w = type(v)({q: t(m) for q, m in v.maps.items()}, v.recordings[:, inv], v.acquired[:, inv], v.remaining[:, inv], v.missing_sensors, v.history, v.count); b = inp(w)
            np.testing.assert_allclose(b['image'], t(a['image']), atol=1e-4); np.testing.assert_allclose(b['facts'], a['facts'][:, inv], atol=2e-3)

    def test_strange_inputs_fall_back_to_the_rule_and_are_recorded(self):
        cfg, opt, bank, geo = parts(); s = scans(cfg, opt, bank, 2); net = trained_like(geo); sc = Scale([[0., 0., 1., 1.], [4., 0., 1., 1.]]); inp = Inputs(geo); lim = training_limits(summary(inp(s.view()))); sel = Selector(geo, [net], sc, lim); sel.reset([0, 1], None); sel(s.view()); self.assertEqual(sel.log, [[], []])
        sel.limits = dict(low=[5.]*19, high=[6.]*19); self.assertEqual(sel(s.view()), Rule(geo)(s.view())); self.assertEqual(sel.log, [[5], [5]])

    def test_save_and_load(self):
        cfg, opt, bank, geo = parts(); s = scans(cfg, opt, bank); sc = Scale([[0., 0., 1., 1.], [4., 0., 1., 1.]]); a = Selector(geo, [trained_like(geo)], sc, WIDE)
        with tempfile.TemporaryDirectory() as d: save(Path(d)/'m.pt', a.nets, sc, WIDE, dict(x=1)); b, meta = load(Path(d)/'m.pt', geo)
        self.assertTrue(torch.equal(a.scores(s.view())[1], b.scores(s.view())[1])); self.assertEqual(meta, dict(x=1))

    def test_overconfident_view_does_not_change_scoring(self):
        cfg, opt, bank, _ = parts(); s = scans(cfg, opt, bank); m = {k: v.clone() for k, v in s.maps().items()}; v = s.view(change=overconfident); self.assertLess(float(v.maps['variance'].sum()), float(m['variance'].sum())); self.assertTrue(all(torch.equal(m[k], s.maps()[k]) for k in m))


class Loss(unittest.TestCase):
    def test_sign_ties_and_equal_weight(self):
        ok = torch.ones(1, 4, dtype=torch.bool); t = torch.tensor([[1., .2, -.5, -1.]]); good = loss_fn(t, t, ok)[0]; self.assertLess(float(good), .02); self.assertGreater(float(loss_fn(-t, t, ok)[0]), float(good)+.5); self.assertGreater(float(loss_fn(t.clamp_min(0), t, ok)[0]), float(good)+.05)
        near = torch.tensor([[1.0, 1.02, 0., 0.]]); swap = torch.tensor([[1.02, 1.0, 0., 0.]]); self.assertAlmostEqual(float(loss_fn(near, near, ok)[2]), float(loss_fn(swap, near, ok)[2]), places=5)
        few = torch.tensor([[True, True, False, False]]); a = loss_fn(t+1, t, ok)[0]; self.assertTrue(torch.isfinite(loss_fn(t, t*float('1'), few)[0])); both = loss_fn(torch.cat([t+1, t]), torch.cat([t, t]), torch.cat([ok, few]))[0]; self.assertAlmostEqual(float(both), float((a+loss_fn(t, t, few)[0])/2), places=5)

    def test_unavailable_options_get_no_gradient(self):
        p = torch.zeros(1, 4, requires_grad=True); ok = torch.tensor([[True, False, True, True]]); loss_fn(p, torch.tensor([[1., 9., 0., -1.]]), ok)[0].backward(); self.assertEqual(float(p.grad[0, 1]), 0.); self.assertTrue(torch.isfinite(p.grad).all())


class Methods(unittest.TestCase):
    def test_random_without_reverses_and_repeats(self):
        cfg, opt, bank, _ = parts(); plates = [make_plate(cfg, opt, 'train', i, 1) for i in (17, 18)]; tr = [Truth(cfg, p.defects) for p in plates]; got = []
        for rep in (0, 0, 1): r = Random(opt); r.repeats = [rep]*2; got.append(run(cfg, bank, plates, tr, [0, 0], r, 60, [60])['options'])
        self.assertTrue((got[0] == got[1]).all()); self.assertFalse((got[0] == got[2]).all())
        for row in got[0]: self.assertEqual(len({opt.und[o] for o in row}), 60)

    def test_start_uses_backups_and_same_start_for_all(self):
        cfg, opt, bank, geo = parts(); o = [i for i in range(280) if opt.name(i) in ('P1>P5@200', 'P3>P7@200', 'P2>P6@200')]; start = FixedList(opt, [[o[0], o[1]], [o[2], o[1]]]); p = [make_plate(cfg, opt, 'train', 20, 1)]*2; miss = np.zeros((2, 8), bool); miss[1, 0] = True; av = np.stack([opt.available(), opt.available([0])]); seqs = []
        for pol in (Rule(geo, start), Random(opt, start=start), Selector(geo, [trained_like(geo)], Scale([[0., 0., 1., 1.], [4., 0., 1., 1.]]), WIDE, start)):
            r = run(cfg, bank, p, [Truth(cfg, p[0].defects)]*2, [0, 0], pol, 4, [4], available=av, missing=miss)['options']; seqs.append(r[:, :2].tolist()); self.assertFalse(np.isin(opt.tx[r[1]], [0]).any() or np.isin(opt.rx[r[1]], [0]).any())
        self.assertEqual(seqs[0], [[o[0], o[2]], [o[1], o[2]]] if opt.tx[o[2]] != 0 else seqs[0]); self.assertEqual(seqs[0], seqs[1]); self.assertEqual(seqs[0], seqs[2])

    def test_fixed_list_continues_when_sensors_are_missing(self):
        cfg, opt, bank, _ = parts(); f = FixedList(opt, [[0], [1]]); p = [make_plate(cfg, opt, 'train', 20, 1)]; r = run(cfg, bank, p, [Truth(cfg, p[0].defects)], [0], f, 60, [60], available=opt.available([0, 1])[None])['options'][0]
        self.assertEqual(len({opt.und[o] for o in r}), 60); self.assertFalse(np.isin(opt.tx[r], [0, 1]).any() or np.isin(opt.rx[r], [0, 1]).any())

    def test_impossible_counts_are_unavailable(self):
        cfg, opt, bank, geo = parts(); p = [make_plate(cfg, opt, 'train', 20, 1)]; av = opt.available([0, 1, 2, 3, 4, 5])[None]; self.assertEqual(av.sum(), 10)
        for pol, most in ((Random(opt), 5), (Random(opt, reverses=True), 10), (Rule(geo), 10)):
            r = run(cfg, bank, p, [Truth(cfg, p[0].defects)], [0], pol, 12, list(range(1, 13)), available=av); self.assertTrue(np.isfinite(r['errors'][0, :most]).all()); self.assertTrue(np.isnan(r['errors'][0, most:]).all()); self.assertEqual((r['options'] >= 0).sum(), most)

    def test_oracle_beats_random_here(self):
        cfg, opt, bank, geo = parts(); plates = [make_plate(cfg, opt, 'train', 900+i, 1) for i in range(4)]; tr = [Truth(cfg, p.defects) for p in plates]; sm = [SmoothTruth(cfg, p.defects) for p in plates]; from adaptive_ai.score import combine
        a = run(cfg, bank, plates, tr, [0]*4, None, 6, [6], offline=Oracle(bank, geo, sm)); b = run(cfg, bank, plates, tr, [0]*4, Random(opt), 6, [6]); self.assertGreater(combine(cfg, a['errors']).mean(), combine(cfg, b['errors']).mean()-.02)


if __name__ == '__main__': unittest.main()
