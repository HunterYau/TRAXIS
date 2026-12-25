"""Fast tests with tiny made-up signals; no large files needed.  python -B -m unittest reconstruction_ai.large.tests.test_large"""
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import bad, examples, fit, score, store, trial
from reconstruction_ai.large.core import DT, FREQ, KHZ, OPT, RX, T, TX, load_settings, switched
from reconstruction_ai.large.prepare import Prepare, maps_of, stretch
from reconstruction_ai.model import build_model

SMALL = {'model.width': 8, 'model.embedding': 32, 'model.heads': 2, 'training.batch': 6, 'training.recordings_per_step': 60, 'training.plates_on_gpu': 4, 'training.checking_plates': 2, 'training.steps': 8, 'training.check_every': 4, 'training.most': 20, 'trial.steps': 4}


def pulse(d, k, t, v=3000.):
    """A burst that arrives after d mm."""
    x = t-d/1e3/v; n = 5/(k*1e3); return np.where((x > 0) & (x < n), np.sin(2*np.pi*k*1e3*x)*np.sin(np.pi*x/n)**2, 0.)


def tiny(folder, n=12, senders=((0, 1, 2, 3, 4, 5, 6, 7), (0, 1), (2,)), samples=store.LONG):
    S = store.Store(folder); t = np.arange(samples)*DT; far = np.linalg.norm(OPT.sensors[TX]-OPT.sensors[RX], axis=1); H = np.stack([pulse(d, KHZ[f], t)+.3*pulse(1.4*d+100, KHZ[f], t)+.15*np.sin(2*np.pi*KHZ[f]*1e3*t)*(t > (d+400)/3e6) for d, f in zip(far, FREQ)])*1e-3; S.create('MADE UP FOR TESTS', samples, 'none', np.sqrt((H**2).reshape(56, 5, samples).mean((0, 2)))); S.add_healthy('h', H); rng = np.random.default_rng(0); v = store.wave_speeds()
    for i in range(n):
        d = [[*rng.uniform(100, 400, 2), rng.uniform(12, 40), rng.uniform(.6, 2)] for _ in range(1+i % 2)]; o = np.flatnonzero(np.isin(TX, senders[i % len(senders)])); S.add(f'p{i}', d, o, sum(.2e-3*np.stack([pulse(np.hypot(*(OPT.sensors[TX[k]]-q[:2]))+np.hypot(*(OPT.sensors[RX[k]]-q[:2])), KHZ[FREQ[k]], t, 5200.) for k in o]) for q in d), 'h', v)
    return S


class Free:                                                                  # the limits are tested in adaptive_ai
    def check(self, force=False): pass


class Dataset(unittest.TestCase):
    def setUp(self): self.t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); self.f = Path(self.t.name)/'d'; self.s = load_settings(**SMALL)
    def tearDown(self): self.t.cleanup()

    def test_missing_recordings_stay_missing(self):
        S = tiny(self.f); P = store.Pool(S, range(3), 3, 'cpu'); self.assertEqual(P.available.sum(1).tolist(), [280, 70, 35]); self.assertEqual(float(P.D[2][torch.tensor(TX != 2)].abs().sum()), 0.); self.assertEqual(P.truth.shape, (3, 3, 128, 128)); self.assertGreater(float(P.truth[:, 0].sum()), 0)

    def test_check_finds_a_changed_file_and_a_wrong_label(self):
        S = tiny(self.f, 4); f = self.f/S.plates[0]['file']; x = np.load(f); x[0, 5] += 1; np.save(f, x); lines = (self.f/'plates.jsonl').read_text().splitlines(); r = json.loads(lines[1]); r['defects'] = [[470., 470., 20., 1.]]; r['id'] = 'p1'; lines[1] = json.dumps(r); (self.f/'plates.jsonl').write_text('\n'.join(lines)+'\n'); c = store.check(self.f, self.s); self.assertEqual(set(c['problems']), {'p0', 'p1'}); self.assertIn('before the first possible moment', c['problems']['p1'][0])

    def test_adding_twice_or_nonsense_is_refused(self):
        S = tiny(self.f, 2); o = np.flatnonzero(TX == 0); y = np.zeros((35, T))
        for name, d in (('p0', [[250, 250, 20, 1]]), ('x', [[250, 250, 20, 4]]), ('y', [[600, 250, 20, 1]])):
            with self.assertRaises(ValueError): S.add(name, d, o, y, 'h', {})

    def test_split_keeps_turned_plates_together_and_old_parts(self):
        S = tiny(self.f, 0); rng = np.random.default_rng(1); o = np.flatnonzero(TX == 0); y = np.random.default_rng(0).normal(size=(35, store.LONG))*1e-6; make = []
        for i in range(60):
            c = rng.uniform(80, 420, (2, 2)); make += [(f'a{i}', c, 20.), (f'b{i}', np.stack([500-c[::-1, 1], c[::-1, 0]], 1)+.5, 35.)]             # b = a turned by 90 degrees, other sizes, other order
        for n, c, d in make: S.add(n, [[*q, d, 1.] for q in c], o, y, 'h', {})
        fine = lambda: store.save_json(self.f/'check.json', dict(problems={}, plates=len(S))); fine(); store.split(self.f, self.s); a = S.split(); self.assertTrue(all(a[f'a{i}'] == a[f'b{i}'] for i in range(60))); self.assertEqual(set(a.values()), set(store.PARTS))
        S.add('new', [[250, 250, 20, 1.]], o, y, 'h', {}); self.assertRaises(SystemExit, store.split, self.f, self.s); fine(); store.split(self.f, self.s); b = S.split(); self.assertTrue(all(b[k] == v for k, v in a.items())); self.assertIn('new', b)
        self.assertRaises(PermissionError, S.part, 'final_test')

    def test_filter_and_resampling(self):
        h = store.band_filter(1e-7, 4500); H = np.abs(np.fft.rfft(h, 2**15)); f = np.fft.rfftfreq(2**15, 1e-7); self.assertLess(abs(H[(f > 80e3) & (f < 400e3)]-1).max(), .02); self.assertLess(H[f > 600e3].max(), .02); t = (np.arange(1900)+1)*2.49e-7; y = np.sin(2*np.pi*2e5*t)*np.sin(np.pi*t/4.8e-4)**2; z = store.resample(y[None], t, 2000)[0]; g = np.arange(2000)*DT; self.assertLess(abs(z-np.sin(2*np.pi*2e5*g)*np.sin(np.pi*g/4.8e-4)**2).max(), 1e-3)
        with self.assertRaises(ValueError): store.resample(y[None, :900], t[:900], 2000)


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Options(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1); cls.t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); cls.S = tiny(Path(cls.t.name)/'d'); cls.s = load_settings(**SMALL); cls.P = store.Pool(cls.S, range(6), 6)
    @classmethod
    def tearDownClass(cls): cls.t.cleanup()

    def batches(self, on, n=60, done=1.):
        s = switched(self.s, on); prep = Prepare(fit.fit_scale(self.P, s), s, False); B = examples.Batches(self.P, prep, s); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0)
        for _ in range(n): B(rng, gen, done); yield B.last

    def test_a_third_stays_free_and_switches_work(self):
        for on in ('', 'C', 'D', 'CD'):
            free = total = c = d = 0
            for z in self.batches(on): hit = z['lost'] | z['hurt'].any(1) | z['blocked'].any(1); free += int((~hit & ~z['C']).sum()); total += len(hit); c += int(z['C'].sum()); d += int(hit.sum()); self.assertTrue(bool(z['mask'].any(1).all()))
            self.assertGreater(free/total, .28); self.assertEqual(c > 0, 'C' in on); self.assertEqual(d > 0, 'D' in on)

    def test_difficulty_grows_until_40_percent(self):
        s = switched(self.s, 'E'); v = [examples.difficulty(s, q) for q in (0, .2, .4, 1)]; self.assertAlmostEqual(v[0], .1); self.assertTrue(v[0] < v[1] < v[2] == v[3] == 1.); self.assertEqual(examples.difficulty(switched(self.s, ''), 0), 1.)

    def test_missed_types_are_shown_at_most_three_times_as_often(self):
        r = score.repeats([(0, [[0, 0, 10, .5]]), (1, [[0, 0, 40, 2.]]), (2, [])], {'small, shallow': .9, 'large, deep': .1}, self.s['trial'], 3.); self.assertAlmostEqual(r[0], 3.); self.assertAlmostEqual(r[1], 1.); self.assertAlmostEqual(r[2], 1.)

    def test_bad_readings_are_found_and_defects_are_not(self):
        fx = examples.Effects(self.s, self.P.unit); C = bad.Check(self.s['bad_readings'], self.P.unit); raw, base, have, x, rng, gen = examples.fixed_scan(self.P, 0, fx); o = torch.arange(280, device='cuda'); self.assertEqual(int((C(raw, base, o) > 0).sum()), 0)
        for k in range(4): self.assertGreater(float((C(fx.broken(raw, torch.full((280,), k, device='cuda'), gen), base, o) > 0).float().mean()), .9, examples.BROKEN[k])

    def test_stretch_by_nothing_changes_nothing(self):
        y = self.P.healthy(torch.zeros(5, dtype=torch.long, device='cuda'), torch.arange(5, device='cuda')); z = torch.zeros(5, device='cuda'); self.assertLess(float((stretch(y, torch.tensor(FREQ[:5], device='cuda'), z, z, T)-y[:, :T]).abs().max()/y.abs().max()), 1e-3)

    def test_kept_shares_give_the_same_maps(self):
        """Adaptive AI: joined shares against a normal calculation, for both lookups and broken recordings."""
        from reconstruction_ai.large.adaptive import Bench, Link, Scans
        for on in ('', 'AB'):
            s = switched(self.s, on); prep = Prepare(fit.fit_scale(self.P, s), s, 'B' in on); torch.manual_seed(0); net = build_model(fit.model_settings(s)).cuda().eval(); path = Path(self.t.name)/f'm{on}.pt'; fit.save_model(path, net, prep.scale if hasattr(prep, 'scale') else fit.fit_scale(self.P, s), s, fit.start_map([p['defects'] for p in self.S.plates]), {}); L = Link([path]); B = Bench(L, self.P, [0]); z = Scans(B, [0]); [z.acquire([o]) for o in (3, 77, 150)]; z.maps(); given = (z.line[0], z.line[1]); H, more = [3, 77, 150], [9, 200]
            _, _, (obs, _, _) = z.inputs(torch.zeros(1, dtype=torch.long, device='cuda'), [H+more], given); fast = L.one_more(L.shares(obs), 3)
            for j, o in enumerate(more):
                _, _, (one, _, _) = z.inputs(torch.zeros(1, dtype=torch.long, device='cuda'), [H+[o]], given); from reconstruction_ai.large.prepare import draw_maps; slow = draw_maps(L.models, one)
                for k in slow: self.assertLess(float((slow[k][0]-fast[k][j]).abs().max()), 2e-3)

    def test_training_stops_and_continues_with_the_same_result(self):
        out = []; s = switched(self.s, 'ABCDE'); real = fit.loss_of; log = []
        def spy(net, obs, maps): L = real(net, obs, maps); log.append(([float(obs[k].double().sum()) for k in ('signals', 'context', 'echo_samples')]+[float(maps.double().sum())], float(L[0].detach()))); return L
        for name, stops in (('one', [None]), ('two', [4, None])):
            with unittest.mock.patch.object(fit, 'loss_of', spy):
                for q in stops: f = fit.train(self.S.folder, s, name, self.t.name, Free(), (list(range(8)), [8, 9, 10]), q, self.t.name)
            out.append((torch.load(f, weights_only=True)['model'], list(log))); log.clear()
        (a, p), (b, q) = out; self.assertEqual([x for x, _ in p], [x for x, _ in q]); self.assertLess(max(abs(x-y) for (_, x), (_, y) in zip(p, q)), 2e-4); self.assertTrue(all(torch.allclose(a[k], b[k], atol=5e-4) for k in a))         # exactly the same examples; the rest is rounding on the GPU, which also differs between two runs without a stop

    def test_plates_rotate_through_the_gpu(self):
        P = store.Pool(self.S, range(12), 4); seen = set(P.now)
        for _ in range(12): P.exchange(1); seen |= set(P.now); self.assertEqual(len(set(P.now)), 4)
        self.assertEqual(seen, set(range(12)))


class Rules(unittest.TestCase):
    def test_trial_rule(self):
        c = load_settings()['trial']; d = lambda n, r, high=1.: {'normal plates': dict(difference=n, high=high), 'real life': dict(difference=r, high=1.)}
        self.assertTrue(trial.verdict(d(0., .05), .01, c)['keep']); self.assertFalse(trial.verdict(d(-.03, .2), .01, c)['keep']); self.assertFalse(trial.verdict(d(0., .01), .02, c)['keep']); self.assertFalse(trial.verdict(d(-.012, .1, -.001), .01, c)['keep'])

    def test_a_third_free_is_enforced(self):
        with self.assertRaises(ValueError): load_settings(**{'every_example.free_of_C_and_D': .2})
        with self.assertRaises(ValueError): load_settings(**{'E.most_repeats_of_missed_types': 4})


if __name__ == '__main__': unittest.main()
