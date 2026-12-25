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

SMALL = {'model.width': 8, 'model.embedding': 32, 'model.heads': 2, 'training.batch': 6, 'training.recordings_per_step': 60, 'training.plates_on_gpu': 4, 'training.checking_plates': 2, 'training.steps': 8, 'training.check_every': 4, 'training.most': 20, 'trial.steps': 4, 'split.new_shapes.count': 0, 'healthy_scans.checking': 2, 'healthy_scans.final_test': 2}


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

    def test_plates_that_share_any_position_stay_together(self):
        """One defect, two defects, turned, mirrored, a little moved, and chains; and nothing else is joined."""
        P = lambda *d: dict(defects=[[x, y, 20., 1.] for x, y in d]); far = [(100, 150), (200, 130), (60, 240)]; turned = lambda x, y: (y, 500-x); mirrored = lambda x, y: (500-x, y); g = store.same_places([P(far[0]), P(far[1], turned(*far[0])), P(far[2]), P(mirrored(far[1][0]+1.9, far[1][1]-1.9)), P((far[2][0]+2.2, far[2][1])), P(), P()], 2.)
        self.assertEqual(len({g[0], g[1], g[3]}), 1); self.assertEqual(len(set(g)), 4); self.assertEqual(g[5], g[6]); self.assertNotEqual(g[2], g[4])
        rng = np.random.default_rng(5); Q = [P(*rng.uniform(50, 450, (rng.integers(1, 4), 2))) for _ in range(150)]; g = store.same_places(Q, 4.); images = lambda x, y: [(a*u+250, b*v+250) for u, v in ((x-250, y-250), (y-250, x-250)) for a in (1, -1) for b in (1, -1)]; n = list(range(150)); near = lambda p, q: any(max(abs(x-u), abs(y-v)) <= 4 for a in p['defects'] for x, y in images(*a[:2]) for u, v, *_ in q['defects'])
        for i in range(150):                                                         # the same by simply trying everything
            for j in range(i):
                if n[i] != n[j] and near(Q[i], Q[j]): a, b = n[i], n[j]; n = [b if v == a else v for v in n]
        pairs = lambda v: {(i, j) for i in range(150) for j in range(i) if v[i] == v[j]}; self.assertEqual(pairs(g), pairs(n)); self.assertGreater(len(pairs(n)), 20)

    def test_split_has_no_shared_position_between_parts(self):
        """Plates with two defects reuse the positions of plates with one, like the planned 500."""
        S = tiny(self.f, 0); rng = np.random.default_rng(3); o = np.flatnonzero(TX == 0); y = np.random.default_rng(0).normal(size=(35, store.LONG))*1e-6; X = rng.uniform(60, 440, (90, 2)); q = lambda i: [*X[i], float(rng.choice((20, 30, 40))), float(rng.choice((.75, 1.5, 2.)))]
        for i in range(90): S.add(f'one{i}', [q(i)], o, y, 'h', {})
        for i in range(0, 60, 2): S.add(f'two{i}', [[500-q(i)[0], *q(i)[1:]], q(i+1)], o, y, 'h', {})
        store.save_json(self.f/'check.json', dict(problems={}, plates=len(S)))
        for count in (0, 3): (self.f/'split.json').unlink(missing_ok=True); store.split(self.f, load_settings(**{'split.new_shapes.count': count})); part = S.split(); at = [(part[p['id']], np.sort(np.abs(np.array(d[:2])-250))) for p in S.plates if p['id'] in part for d in p['defects']]; self.assertFalse([1 for i, (a, x) in enumerate(at) for b, z in at[:i] if a != b and np.abs(x-z).max() <= 2.]); self.assertEqual(set(part.values()), set(store.PARTS))

    def test_new_shapes_are_only_in_the_final_test(self):
        S = tiny(self.f, 0); rng = np.random.default_rng(2); o = np.flatnonzero(TX == 0); y = np.random.default_rng(0).normal(size=(35, store.LONG))*1e-6; sizes = [(a, b) for a in (20., 30., 40.) for b in (.75, 1.5, 2.)]; s = load_settings()
        def add(n, name):
            for i in range(n):
                c = rng.uniform(80, 420, 2); S.add(f'{name}{i}', [[*c, *sizes[i % 9]]], o, y, 'h', {})
                if i % 3 == 0: S.add(f'{name}{i}again', [[500-c[0], c[1], *sizes[(i+4) % 9]]], o, y, 'h', {})                       # the same place, mirrored, with another shape
            store.save_json(self.f/'check.json', dict(problems={}, plates=len(S)))
        def right():
            z = json.loads((self.f/'split.json').read_text()); shapes, within = S.new_shapes(); part = S.split(); new = {p['id'] for p in S.plates if store.has_new(p, shapes, within)}; self.assertEqual({part.get(i) for i in new} | {'final_test', None}, {'final_test', None}); self.assertEqual({i for i in new if i not in part}, set(z['set_aside']))
            g = store.same_places(S.plates, 2.); by = {}; [by.setdefault(k, set()).add(part[p['id']]) for k, p in zip(g, S.plates) if p['id'] in part]; self.assertTrue(all(len(v) == 1 for v in by.values())); self.assertTrue(new & {i for i, v in part.items() if v == 'final_test'}); self.assertTrue({i for i, v in part.items() if v == 'final_test'}-new); return shapes, part
        add(120, 'a'); look = store.split(self.f, s, True); self.assertFalse((self.f/'split.json').exists()); store.split(self.f, s); shapes, a = right(); self.assertEqual(len(shapes), 3); self.assertEqual(look['count']['final_test']['plates'], sum(v == 'final_test' for v in a.values()))
        left = {t for t in sizes if list(t) not in shapes}; self.assertEqual(({t[0] for t in left}, {t[1] for t in left}), ({20., 30., 40.}, {.75, 1.5, 2.})); self.assertIn((20., .75), left)
        add(60, 'b'); store.split(self.f, s); again, b = right(); self.assertEqual(again, shapes); self.assertTrue(all(b[k] == v for k, v in a.items())); self.assertRaises(SystemExit, store.split, self.f, load_settings(**{'split.new_shapes.count': 0}))
        self.assertEqual(len(store.pick_shapes(S.plates, 4)), 4)
        z = json.loads((self.f/'split.json').read_text()); i = next(p['id'] for p in S.plates if store.has_new(p, shapes, [1., .1])); z['parts'][i] = 'reconstruction_training'; store.save_json(self.f/'split.json', z); self.assertRaises(ValueError, S.part, 'reconstruction_training')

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

    def scans(self, always, quiet=True, C=False, plates=(0,), D=True, **more):
        """Recordings of all 280 options in units of the healthy signal, without noise and sensor drift if quiet."""
        s = load_settings(**{**SMALL, **({'every_example.noise': 0., 'every_example.sensor_drift_sd': 0., 'every_example.sensor_strength_sd': 0., 'C.different_between_scans.sensor_drift': 0.} if quiet else {}), **more}); fx = examples.Effects(s, self.P.unit); gen = torch.Generator('cuda').manual_seed(3); o = torch.arange(280, device='cuda'); x = fx.draw(1, gen, torch.full((1,), C, device='cuda'), always); w = 0*o; raw, base = fx.record(self.P.healthy(w, o), self.P.change(w, o)*D, o, 0*o, x, gen); u = self.P.unit[fx.freq][:, None]; return raw/u, base/u, x, s

    def test_effects_that_belong_to_both_scans_are_in_both(self):
        """Without defect, noise, temperature, trigger and timing the two recordings must be exactly the same, whatever group C does; and C must do something."""
        a, b, _, _ = self.scans(False, D=False); self.assertTrue(torch.equal(a, b)); c, d, _, _ = self.scans(False, C=True, D=False); self.assertTrue(torch.equal(c, d)); self.assertGreater(float((c-a).abs().max()), .05)

    def test_every_recording_has_its_own_timing_in_both_scans(self):
        far = torch.tensor(FREQ, device='cuda'); w = 2*np.pi*1e3*torch.tensor(KHZ, device='cuda')[far]; clean = self.P.healthy(0*far, torch.arange(280, device='cuda'))[:, :T]; slope = torch.gradient(clean, spacing=DT, dim=1)[0]
        a, b, x, _ = self.scans(True, D=False, **{'always_on.temperature': 0., 'always_on.trigger_us': 0., 'always_on.recording_timing_us': .02}); late = [-((y-clean)*slope).sum(1)/slope.square().sum(1)*1e6 for y in (a, b)]
        for v in late: self.assertAlmostEqual(float(v.std()), .02, delta=.004); self.assertLess(abs(float(v.mean())), .005)
        self.assertLess(abs(float(torch.corrcoef(torch.stack(late))[0, 1])), .25)

    def test_the_ai_gets_the_finished_recordings(self):
        """Nothing is added after lining up: the new recording reaches the AI as it was before, and hidden sections are hidden in both recordings before. (Without C, because its oscilloscope steps make other samples exactly 0 too.)"""
        s = switched(self.s, 'D'); prep = Prepare(fit.fit_scale(self.P, s), s, False); B = examples.Batches(self.P, prep, s); given = []; real = prep.__call__
        class Spy:
            warmer = prep.warmer
            def __call__(self, raw, base, *a, **k): given.append((raw.clone(), base.clone())); return real(raw, base, *a, **k)
        B.prep = Spy(); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0); hidden = 0
        for _ in range(25):
            obs, _ = B(rng, gen); raw, base = given.pop(); z = B.last; f = prep.freq[z['pick']]; want = raw/prep.table[f][..., :1]*z['mask'][..., None]; got = obs['signals'][:, :, 0]; free = ~z['blocked']; self.assertTrue(torch.equal(got[free], want[free])); self.assertEqual(B.last['x']['moved'], True); self.assertGreater(float(z['x']['warmer'].abs().min()), 0)
            if z['blocked'].any(): r, h, g = raw[z['blocked']], base[z['blocked']], obs['signals'][z['blocked']]; gap = (h == 0) & (r == 0); hidden += int((gap.sum(1) >= 45).all()); self.assertEqual(float(g.transpose(1, 2)[gap].abs().sum()), 0.); there = z['has'][z['blocked'].nonzero()[:, 0]]; self.assertLess(float((((g == 0).all(1) & ~gap).sum(1)*there).max()), 2*(.015*T+20))
        self.assertGreater(hidden, 5)

    def test_healthy_scans_are_new_and_repeatable(self):
        fx = examples.Effects(self.s, self.P.unit); get = lambda *a: examples.healthy_scan(self.P, *a[:2], fx, a[2])[0]; a = get('checking', 0, 'normal'); self.assertTrue(torch.equal(a, get('checking', 0, 'normal')))
        for b in (get('checking', 1, 'normal'), get('final_test', 0, 'normal'), get('checking', 0, 'real life'), get('checking', 0, 'noise only')): self.assertFalse(torch.equal(a, b))
        L = Prepare(fit.fit_scale(self.P, self.s), self.s, False); torch.manual_seed(0); net = build_model(fit.model_settings(self.s)).cuda().eval(); rows = score.judge_healthy([net], L, self.P, self.s, 'checking', (3, 10)); self.assertEqual(len(rows), 2*3*2); t = score.healthy_table(rows); self.assertEqual(len(t), 6); self.assertTrue(all(0 <= r['share'] <= r['at_most'] <= 1 for r in t))

    def test_known_and_new_shapes_are_reported_apart(self):
        make = lambda d, e: dict(plate=str(d), case='normal', senders='all', count=35, defects=d, score=.5, errors=[.1]*7, facts=[0, 0, 0, 1., 1., .1], met=False, found=[v is not None for v in e], each=e, skipped=0); t = score.shape_table([make([[100, 100, 20, 1.5], [300, 300, 40, 2.]], [[1., 2., .1], None]), make([[200, 100, 40, 2.]], [[3., 2., .1]])], [[20., 1.5]], [1., .1], self.s['trial'])
        got = {r['shapes']: r for r in t['defects']}; self.assertEqual((got['new']['found'], got['known']['found'], got['known']['centre_mm']), (1., .5, 3.)); self.assertEqual({r['shapes']: r['plates'] for r in t['plates']}, {'with a new shape': 1, 'known shapes only': 1}); self.assertEqual([r['new'] for r in t['by_shape']], [True, False])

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
        (a, p), (b, q) = out; self.assertEqual([x for x, _ in p], [x for x, _ in q]); self.assertLess(max(abs(x-y) for (_, x), (_, y) in zip(p, q)), 2e-4); self.assertTrue(all(torch.allclose(a[k], b[k], atol=3e-3) for k in a))         # exactly the same examples; the rest is rounding on the GPU: two runs without any stop differ by up to 1.1e-3 too (measured)

    def test_plates_rotate_through_the_gpu(self):
        P = store.Pool(self.S, range(12), 4); seen = set(P.now)
        for _ in range(12): P.exchange(1); seen |= set(P.now); self.assertEqual(len(set(P.now)), 4)
        self.assertEqual(seen, set(range(12)))


class Rules(unittest.TestCase):
    def test_trial_rule(self):
        c = load_settings()['trial']; d = lambda n, r, high=1.: {'normal plates': dict(difference=n, high=high), 'real life': dict(difference=r, high=1.)}
        self.assertTrue(trial.verdict(d(0., .05), .01, c)['keep']); self.assertFalse(trial.verdict(d(-.03, .2), .01, c)['keep']); self.assertFalse(trial.verdict(d(0., .01), .02, c)['keep']); self.assertFalse(trial.verdict(d(-.012, .1, -.001), .01, c)['keep'])

    def test_group_C_stays_unless_it_clearly_hurts(self):
        c = load_settings()['trial']; d = lambda n, r, high=1.: {'normal plates': dict(difference=n, high=high), 'real life': dict(difference=r, high=1.)}; keep = lambda *a: trial.verdict(d(*a), .01, c, True)['keep']
        self.assertTrue(keep(0., 0.)); self.assertTrue(keep(-.005, -.01)); self.assertFalse(keep(-.03, .2)); self.assertFalse(keep(-.005, -.06))

    def test_temperature_and_trigger_must_be_on(self):
        from reconstruction_ai.large.core import need_always_on
        need_always_on(load_settings()); self.assertRaises(SystemExit, need_always_on, load_settings(**{'always_on.temperature': 0.})); self.assertRaises(SystemExit, need_always_on, {})

    def test_whole_trial_keeps_C_in_every_later_step(self):
        """The order of the trainings with invented scores: nothing is trained."""
        gain = dict(A=.05, B=-.05, C=-.004, D=.03, ACD=.01, CE=.03); made = []
        def fake(dataset, q, name, *a, **k): made.append(''.join(g for g in 'ABCDE' if q['switches'][g])); return made[-1]
        def score_of(on, *a): v = {f'p{i}': .5+gain.get(on, 0.)+1e-4*i for i in range(9)}; return {k: v for k in trial.CHECKS}, [], []
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(trial, 'train', fake), unittest.mock.patch.object(trial, 'results', score_of), unittest.mock.patch.object(trial, 'divide', lambda S, s: ([0, 1], [2])): tiny(Path(t)/'d', 3); on = trial.trial(Path(t)/'d', load_settings(), Path(t)/'w', Free(), results_folder=t); frozen = json.loads((Path(t)/'w/frozen_settings.json').read_text())
        self.assertEqual(made, ['', '', 'A', 'B', 'C', 'D', 'ACD', 'ACDE']); self.assertEqual(on, 'ACD'); self.assertGreater(frozen['settings']['always_on']['temperature'], 0)

    def test_a_third_free_is_enforced(self):
        with self.assertRaises(ValueError): load_settings(**{'every_example.free_of_C_and_D': .2})
        with self.assertRaises(ValueError): load_settings(**{'E.most_repeats_of_missed_types': 4})


if __name__ == '__main__': unittest.main()
