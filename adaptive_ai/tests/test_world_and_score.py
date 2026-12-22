import unittest

import numpy as np
import torch

from adaptive_ai.options import OptionTester, pick_active, subset_for_real_models
from adaptive_ai.score import SmoothTruth, TERMS, Truth, combine, find_defects, strict
from adaptive_ai.setup import symmetries
from adaptive_ai.tests.common import small
from adaptive_ai.world import allowed, coverage, make_plate, make_split, option_recordings, recordings, response, touching

EMPTY = np.zeros((128, 128))


def scan(cfg, opt, bank, plate, options, draw=0):
    lw = bank.start(1)[0]; y = recordings(cfg, opt, plate, draw)
    for o in options: bank.update(lw, int(o), y[o])
    return lw


class Setup(unittest.TestCase):
    def test_options(self):
        cfg, opt, _ = small(); self.assertEqual((opt.n, opt.und.max()+1, opt.pair.max()+1), (280, 140, 28))
        r = opt.reverse; self.assertTrue((r[r] == np.arange(280)).all() and (opt.und[r] == opt.und).all() and (opt.tx[r] == opt.rx).all() and (r != np.arange(280)).all())
        self.assertEqual(opt.available([0]).sum(), 7*6*5); self.assertEqual(opt.available([], [3]).sum(), 279)
        s = {tuple(v) for v in opt.sensors.tolist()}; self.assertEqual(s, {(40, 40), (250, 40), (460, 40), (460, 250), (460, 460), (250, 460), (40, 460), (40, 250)})

    def test_symmetries_match_the_world(self):
        """Turning the plate and renaming the options gives the same signals and the same turned map."""
        cfg, opt, _ = small(); d = np.array([[120., 210., 30., 1.5]]); base = response(cfg, d, opt)[opt.und, 0]; m = coverage(d, 128)[0]
        for k, flip, perm in symmetries(opt):
            t = torch.rot90(m, k, (-2, -1)); t = t.flip(-1) if flip else t; yy, xx = np.nonzero(t.numpy() > .5); c = np.array([[(xx.mean()+.5)*500/128, (yy.mean()+.5)*500/128, 30., 1.5]])
            p = d[0, :2]-250
            for _ in range(k): p = np.array([p[1], -p[0]])
            if flip: p = p*[-1, 1]
            e = np.array([[*(p+250), 30., 1.5]]); np.testing.assert_allclose(c[0, :2], e[0, :2], atol=1.5)
            np.testing.assert_allclose(response(cfg, e, opt)[opt.und, 0][perm].numpy(), base.numpy(), atol=1e-5)


class World(unittest.TestCase):
    def test_signals_depend_on_path_frequency_and_off_path_defects(self):
        cfg, opt, _ = small(); near, far = response(cfg, [[250., 40+90., 30, 1.5]], opt)[opt.und, 0], response(cfg, [[250., 330., 30, 1.5]], opt)[opt.und, 0]
        o = next(i for i in range(280) if opt.name(i) == 'P1>P3@200'); self.assertGreater(far[o].abs().max(), .02); self.assertGreater((near[o]-far[o]).abs().max(), .02)
        self.assertGreater((near[o]-near[o+2]).abs().max(), .005)

    def test_layouts_never_use_the_plates(self):
        cfg, opt, bank = small(); plates = make_split(cfg, opt, 'test')+make_split(cfg, opt, 'train'); at = bank.atoms[:-1].numpy()
        for p in plates:
            for d in p.defects: self.assertGreater(np.abs(at-d).max(1).min(), 1e-3)
        self.assertEqual(list(bank.kinds[:2]), [1, bank.n]); self.assertTrue(allowed(cfg, at).all())
        idx = bank.idx.numpy(); t = idx[idx[:, 2] < bank.n]; self.assertEqual(len(t), bank.kinds[3])
        for i, j in ((0, 1), (0, 2), (1, 2)): self.assertFalse(touching(at[t[:, i]], at[t[:, j]], cfg['defects']['gap_mm']).any())

    def test_plates_have_no_touching_defects_and_unique_ids(self):
        cfg, opt, _ = small(); ids = []
        for s in ('calibration', 'train', 'validation', 'test', 'mismatch_test'):
            for p in make_split(cfg, opt, s):
                ids.append(p.id); self.assertTrue(allowed(cfg, p.defects).all() if len(p.defects) else True)
                for i in range(len(p.defects)):
                    for j in range(i): self.assertFalse(touching(p.defects[i], p.defects[j], cfg['defects']['gap_mm']))
        self.assertEqual(len(ids), len(set(ids)))

    def test_recording_is_the_same_for_every_method(self):
        cfg, opt, _ = small(); a, b = (make_plate(cfg, opt, 'test', 9, 2) for _ in range(2)); np.testing.assert_array_equal(recordings(cfg, opt, a, 1), recordings(cfg, opt, b, 1))
        self.assertGreater(np.abs(recordings(cfg, opt, a, 1)-recordings(cfg, opt, a, 0)).max(), 0)

    def test_compact_maps_equal_direct_maps(self):
        cfg, opt, bank = small(); p = make_plate(cfg, opt, 'train', 60, 2); lw = scan(cfg, opt, bank, p, [3, 90, 200, 7]); m = bank.maps(lw[None]); w = torch.softmax(lw, 0)
        top = w.topk(400); ref = torch.zeros(128, 128); refl = ref.clone(); tot = top.values.sum(); lw2 = torch.full_like(lw, -1e9); lw2[top.indices] = torch.log(top.values)
        for v, i in zip(top.values/tot, top.indices):
            at = bank.idx[i]; at = at[at < bank.n].long()
            if len(at): c = coverage(bank.atoms[at], 128); ref += v*c.sum(0); refl += v*(c*bank.atoms[at, 3, None, None]).sum(0)
        m = bank.maps(lw2[None]); np.testing.assert_allclose(m['probability'][0], ref.clamp(0, 1), atol=2e-5); np.testing.assert_allclose(m['loss'][0], refl, atol=2e-5)
        self.assertGreaterEqual(float(m['variance'].min()), 0)

    def test_zero_measurements_give_a_finite_general_map(self):
        _, _, bank = small(); m = bank.maps(bank.start(2)); self.assertTrue(all(torch.isfinite(v).all() for v in m.values())); self.assertLess(float(m['probability'].max()), .3); self.assertGreater(float(m['probability'].sum()), 0)

    def test_order_does_not_matter(self):
        cfg, opt, bank = small(); p = make_plate(cfg, opt, 'train', 61, 2); np.testing.assert_allclose(torch.softmax(scan(cfg, opt, bank, p, [1, 50, 99]), 0), torch.softmax(scan(cfg, opt, bank, p, [99, 1, 50]), 0), atol=1e-5)


class FastOptions(unittest.TestCase):
    def test_fast_equals_slow_reference(self):
        cfg, opt, bank = small(); rng = np.random.default_rng(0)
        for k, n in ((0, 0), (20, 2), (70, 6), (130, 15)):
            defects = 0 if k == 0 else 1+(k > 50)+(k > 100); p = make_plate(cfg, opt, 'train', k, defects); lw = scan(cfg, opt, bank, p, rng.permutation(280)[:n]); before = lw.clone()
            t = SmoothTruth(cfg, p.defects); y = torch.tensor(option_recordings(cfg, opt, p, 2, n)); some = rng.permutation(280)[:6]; full = OptionTester(bank, active=10**9)
            fast, base = full.improvements(lw, t.sums_of_atoms(bank), t, y); slow, sbase = full.slow(lw, t, y, some)
            np.testing.assert_allclose(fast[:, some], slow, atol=3e-5); self.assertAlmostEqual(float(base), float(sbase), places=4); self.assertTrue(torch.equal(before, lw))

    def test_active_layouts_keep_averages(self):
        lw = torch.randn(20000, generator=torch.Generator().manual_seed(0))*3; f = torch.randn(20000, generator=torch.Generator().manual_seed(1)); i, w = pick_active(lw, 8000)
        self.assertAlmostEqual(float(w.sum()), 1, places=4); self.assertAlmostEqual(float((w*f[i]).sum()), float((torch.softmax(lw, 0)*f).sum()), delta=.02)

    def test_same_noise_vector_for_every_option(self):
        cfg, opt, _ = small(); p = make_plate(cfg, opt, 'train', 30, 1); y = option_recordings(cfg, opt, p, 2, 'x'); e = (y-p.clean)/(np.asarray(cfg['world']['noise'])[opt.freq]*p.noise)[None, :, None]
        np.testing.assert_allclose(e, np.broadcast_to(e[:, :1], e.shape), atol=1e-4); self.assertGreater(np.abs(e[0]-e[1]).max(), .1)

    def test_real_model_subset(self):
        rng = np.random.default_rng(0); av = np.ones(280, bool); av[:50] = False; s = rng.normal(size=280); ids = subset_for_real_models(rng, av, s)
        self.assertEqual(len(set(ids)), 48); self.assertTrue(av[ids].all()); self.assertIn(np.flatnonzero(av)[s[av].argmax()], ids)


def perfect(truth): return truth.cover.copy(), truth.loss.copy(), np.where(truth.cover > 0, truth.loss/np.maximum(truth.cover, 1e-6), 0)


class Scoring(unittest.TestCase):
    def random_plate(self, i, n): cfg, opt, _ = small(); return make_plate(cfg, opt, 'train', 1000+i, n)

    def test_perfect_empty_and_healthy(self):
        cfg, _, _ = small()
        for i in range(12):
            p = self.random_plate(i, 1+i % 3); t = Truth(cfg, p.defects); e, facts, ok = strict(cfg, *perfect(t), t); self.assertTrue(ok, facts); self.assertGreater(float(combine(cfg, e)), .97)
            e, facts, ok = strict(cfg, EMPTY, EMPTY, EMPTY, t); self.assertFalse(ok); self.assertLessEqual(float(combine(cfg, e)), .0801); self.assertEqual(facts['missed'], len(p.defects))
            s = SmoothTruth(cfg, p.defects); z = torch.zeros(1, 128, 128); self.assertLess(float(s.score(s.sums_of_maps(z, z))), .1)
            P, L, _ = perfect(t); self.assertGreater(float(s.score(s.sums_of_maps(torch.tensor(P, dtype=torch.float32)[None], torch.tensor(L, dtype=torch.float32)[None]))), .98)
        t = Truth(cfg, []); e, _, ok = strict(cfg, EMPTY, EMPTY, EMPTY, t); self.assertTrue(ok); self.assertEqual(float(combine(cfg, e)), 1)

    def test_removing_a_found_defect_never_helps(self):
        """Random imperfect maps: shifted, wrong size and depth, extra false alarms. Then one correctly found defect is erased."""
        cfg, _, _ = small(); rng = np.random.default_rng(3); tried = 0
        for i in range(150):
            p = self.random_plate(100+i, 1+i % 3); t = Truth(cfg, p.defects); d = p.defects.copy(); d[:, :2] += rng.normal(0, 7, (len(d), 2)); d[:, 2] *= rng.uniform(.5, 2., len(d)); d[:, 3] = rng.uniform(.1, 3., len(d))
            if i % 4 == 0: d = np.concatenate([d, [[rng.uniform(60, 440), rng.uniform(60, 440), 20, 1.]]])
            c = coverage(d, 128).numpy(); prob = c.max(0); depth = (c*d[:, 3, None, None]).max(0); loss = prob*depth; e, f0, _ = strict(cfg, prob, loss, depth, t); before = float(combine(cfg, e))
            from adaptive_ai.score import match
            found = find_defects(cfg, prob, depth)
            for a, _ in match(cfg, found, t):
                lab = np.zeros((128, 128), bool); lab[found[a]['cells']] = True; near = __import__('scipy.ndimage').ndimage.binary_dilation(lab, iterations=2)
                q, l = np.where(near, 0, prob), np.where(near, 0, loss); e2, _, _ = strict(cfg, q, l, depth, t); tried += 1
                self.assertLess(float(combine(cfg, e2)), before+1e-9)
        self.assertGreater(tried, 150)

    def test_too_shallow_costs_more_and_false_alarms_cost(self):
        cfg, _, _ = small(); p = self.random_plate(1, 1); t = Truth(cfg, p.defects); P, L, D = perfect(t); s = [float(combine(cfg, strict(cfg, P, P*(D+dz)*(P > 0), D+dz, t)[0])) for dz in (-.3, .3, 0)]
        self.assertLess(s[0], s[1]); self.assertLess(s[1], s[2]); x = p.defects[0].copy(); x[0] = 500-x[0] if abs(x[0]-250) > 60 else 80; c = coverage([x], 128)[0].numpy()
        self.assertLess(float(combine(cfg, strict(cfg, np.maximum(P, c), L+c, np.maximum(D, c), t)[0])), s[2]-.05)

    def test_smooth_score_gives_early_credit(self):
        """Faint, wide probability closer to the defect scores better, long before the strict score sees a defect."""
        cfg, _, _ = small(); d = np.array([[250., 250., 20., 1.5]]); s = SmoothTruth(cfg, d); xy = torch.tensor(__import__('adaptive_ai.setup', fromlist=['x']).grid_mm(128), dtype=torch.float32); got = []
        for off in (150, 100, 60, 30, 0): m = .15*torch.exp(-.5*((xy-torch.tensor([250.+off, 250.])).norm(dim=-1)/25)**2)[None]; got.append(float(s.score(s.sums_of_maps(m, m*1.5))))
        self.assertTrue(all(a < b for a, b in zip(got, got[1:])), got); self.assertEqual(find_defects(cfg, m[0].numpy(), m[0].numpy()), [])

    def test_weights_can_be_swapped_afterwards(self):
        cfg, _, _ = small(); e = np.array([[.5]*7, [np.nan]*5+[.5, 0]]); np.testing.assert_allclose(combine(cfg, e), [.5, .75]); self.assertEqual(len(TERMS), 7)


if __name__ == '__main__': unittest.main()
