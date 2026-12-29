"""Fast tests with tiny made-up signals; no large files needed.  python -B -m unittest reconstruction_ai.large.tests.test_large"""
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import bad, examples, fit, labels, score, store, trial
from reconstruction_ai.large.core import DT, FREQ, KHZ, OPT, RX, T, TX, load_settings, switched
from reconstruction_ai.large.prepare import Prepare, maps_of, stretch
from reconstruction_ai.model import build_model

SMALL = {'glue.on': False, 'model.width': 8, 'model.embedding': 32, 'model.heads': 2, 'training.batch': 6, 'training.recordings_per_step': 60, 'training.plates_on_gpu': 4, 'training.checking_plates': 2, 'training.steps': 8, 'training.check_every': 4, 'training.most': 20, 'trial.steps': 4, 'split.new_shapes.count': 0, 'split.new_shapes.shapes': [], 'healthy_scans.checking': 2, 'healthy_scans.final_test': 2, 'left_over.scans': 6, 'left_over.counts': [3, 10]}
SAME = {**SMALL, 'healthy_scan.mode': 'same plate'}; PERFECT = {'every_example.noise': 0., 'every_example.sensor_drift_sd': 0., 'every_example.sensor_strength_sd': 0., 'C.different_between_scans.sensor_drift': 0., 'C.all_real_plates.scope_bits': 0}; NOTHING = {'always_on.temperature': 0., 'always_on.trigger_us': 0., 'always_on.recording_timing_us': 0.}


def pulse(d, k, t, v=3000.):
    """A burst that arrives after d mm."""
    x = t-d/1e3/v; n = 5/(k*1e3); return np.where((x > 0) & (x < n), np.sin(2*np.pi*k*1e3*x)*np.sin(np.pi*x/n)**2, 0.)


def tiny(folder, n=12, senders=((0, 1, 2, 3, 4, 5, 6, 7), (0, 1), (2,)), samples=store.LONG):
    S = store.Store(folder); t = np.arange(samples)*DT; far = np.linalg.norm(OPT.sensors[TX]-OPT.sensors[RX], axis=1); H = np.stack([pulse(d, KHZ[f], t)+.5*pulse(d, KHZ[f], t, 5400.)+.3*pulse(1.4*d+100, KHZ[f], t)+.15*np.sin(2*np.pi*KHZ[f]*1e3*t)*(t > (d+400)/3e6) for d, f in zip(far, FREQ)])*1e-3; S.create('MADE UP FOR TESTS', samples, 'none', np.sqrt((H**2).reshape(56, 5, samples).mean((0, 2)))); S.add_healthy('h', H); rng = np.random.default_rng(0); v = store.wave_speeds()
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
        for count in (0, 3): (self.f/'split.json').unlink(missing_ok=True); store.split(self.f, load_settings(**{'split.new_shapes.count': count, 'split.new_shapes.shapes': []})); part = S.split(); at = [(part[p['id']], np.sort(np.abs(np.array(d[:2])-250))) for p in S.plates if p['id'] in part for d in p['defects']]; self.assertFalse([1 for i, (a, x) in enumerate(at) for b, z in at[:i] if a != b and np.abs(x-z).max() <= 2.]); self.assertEqual(set(part.values()), set(store.PARTS))

    def test_new_shapes_are_only_in_the_final_test(self):
        S = tiny(self.f, 0); rng = np.random.default_rng(2); o = np.flatnonzero(TX == 0); y = np.random.default_rng(0).normal(size=(35, store.LONG))*1e-6; sizes = [(a, b) for a in (20., 30., 40.) for b in (.75, 1.5, 2.)]; s = load_settings(**{'split.new_shapes.count': 3, 'split.new_shapes.shapes': []})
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
        add(60, 'b'); store.split(self.f, s); again, b = right(); self.assertEqual(again, shapes); self.assertTrue(all(b[k] == v for k, v in a.items())); self.assertRaises(SystemExit, store.split, self.f, load_settings(**{'split.new_shapes.count': 0, 'split.new_shapes.shapes': []}))
        self.assertEqual(len(store.pick_shapes(S.plates, 4)), 4)
        z = json.loads((self.f/'split.json').read_text()); i = next(p['id'] for p in S.plates if store.has_new(p, shapes, [1., .1])); z['parts'][i] = 'reconstruction_training'; store.save_json(self.f/'split.json', z); self.assertRaises(ValueError, S.part, 'reconstruction_training')

    def test_new_shapes_can_be_named_when_their_plates_arrive(self):
        S = tiny(self.f, 0); rng = np.random.default_rng(4); o = np.flatnonzero(TX == 0); y = np.random.default_rng(0).normal(size=(35, store.LONG))*1e-6; fine = lambda: store.save_json(self.f/'check.json', dict(problems={}, plates=len(S)))
        for i in range(60): S.add(f'a{i}', [[*rng.uniform(80, 420, 2), 20., 1.5]], o, y, 'h', {})
        s = load_settings(**{'split.new_shapes.shapes': []}); self.assertEqual(s['split']['new_shapes']['count'], 0); fine(); store.split(self.f, s); old = S.split(); q = next(p for p in S.plates if old[p['id']] == 'reconstruction_training')['defects'][0]
        for i in range(10): S.add(f'new{i}', [[*rng.uniform(80, 420, 2), 25., 1.]], o, y, 'h', {})
        S.add('same place', [[q[0], q[1], 25., 1.]], o, y, 'h', {}); fine(); store.split(self.f, load_settings(**{'split.new_shapes.shapes': [[25, 1.]]})); part = S.split(); self.assertTrue(all(part[k] == v for k, v in old.items())); got = [part.get(f'new{i}') for i in range(10)]; self.assertLessEqual(set(got), {'final_test', None}); self.assertGreater(got.count('final_test'), 5); self.assertNotIn('same place', part); self.assertRaises(SystemExit, store.split, self.f, load_settings(**{'split.new_shapes.shapes': [[25, 1.], [20, 1.5]]}))

    # ------------------------------------------------ the simulator's own split
    def plan(self, n=90, seed=6, pairs=0):
        """Labelled plates on a 10 mm grid, every fifth position validation, every seventh test; the first `pairs` positions of each label are linked in a chain."""
        rng = np.random.default_rng(seed); g = np.arange(5., 200, 10); Z = np.array([(a, b) for a in g for b in g if a < b]); Z = Z[rng.permutation(len(Z))[:n]]; label = lambda i: 'test' if i % 7 == 0 else 'validation' if i % 5 == 0 else 'train'; turned = lambda z: [250-z[1], 250+z[0]]; out = [dict(id=f'p{i}', split=label(i), defects=[[250+z[0], 250+z[1], *[(20., .75), (30., 1.5), (22.5, 2.), (37.5, 1.5)][i % 4]]], senders=[0]) for i, z in enumerate(Z)]
        for s in labels.LABELS: q = [i for i in range(n) if label(i) == s][:pairs+1]; out += [dict(id=f'{s}{i}', split=s, defects=[[*turned(Z[i]), 20., 1.5], [*(250+Z[j]), 40., 2.]], senders=[0]) for i, j in zip(q, q[1:])]
        return out

    def splitted(self, P, **settings):
        self.f.mkdir(exist_ok=True); (self.f/'plates.jsonl').write_text('\n'.join(map(json.dumps, P))+'\n'); store.save_json(self.f/'check.json', dict(problems={}, plates=len(P))); r = store.split(self.f, load_settings(**{'split.real_test_plates.holes_mm': [], **{f'split.{k}': v for k, v in settings.items()}})); return r, store.Store(self.f).split()

    def test_the_simulators_split_is_followed(self):
        P = self.plan(pairs=6); r, part = self.splitted(P); self.assertEqual(set(part), {p['id'] for p in P}); self.assertTrue(r['method'].startswith('labels')); self.assertEqual(r['left_out'], [])
        for p in P: self.assertIn(part[p['id']], labels.LABELS[p['split']])
        at = [(part[p['id']], np.sort(np.abs(np.array(d[:2])-250))) for p in P for d in p['defects']]; self.assertFalse([1 for i, (a, x) in enumerate(at) for b, z in at[:i] if a != b and np.abs(x-z).max() <= 2.]); self.assertEqual(set(part.values()), set(store.PARTS)); n = lambda q: r['count'][q]['plates']; self.assertLessEqual(abs(n('adaptive_training')-13/83*(n('adaptive_training')+n('reconstruction_training'))), 2); self.assertGreaterEqual(r['smallest_distances_mm']['train - test'], 10.)
        S = store.Store(self.f); self.assertTrue(S.part('reconstruction_training')); self.assertRaises(PermissionError, S.part, 'final_test')

    def test_wrong_splits_are_stopped(self):
        P = self.plan(); first = {s: next(p for p in P if p['split'] == s)['defects'][0] for s in labels.LABELS}; add = lambda s, *d: P+[dict(id='wrong', split=s, defects=[list(map(float, q)) for q in d], senders=[0])]; mirrored = lambda d, dx=0.: [500-d[1], d[0]+dx, 20, 1.5]
        for Q, words in ((add('train', mirrored(first['test'], 4.)), 'only 4.00 mm from a test hole'), (add('train', mirrored(first['validation'], 6.9)), 'mm from a validation hole'), (add('validation', mirrored(first['test'])), 'in two parts'), (add('train', [320, 330, 20, 2], mirrored(first['test'])), 'in two parts'), (add('train', [250+3, 250+1, 25, 1.]), 'kept for the final test'), (add('valid', [320, 330, 20, 2]), 'unknown split label'), (add(None, [320, 330, 20, 2]), 'no split label')):
            with self.assertRaises(SystemExit) as e: self.splitted(Q)
            self.assertIn(words, str(e.exception)); self.assertFalse((self.f/'split.json').exists())
        _, part = self.splitted(P); q = next(k for k, v in part.items() if v == 'reconstruction_checking'); z = json.loads((self.f/'split.json').read_text()); z['parts'][q] = 'reconstruction_training'; store.save_json(self.f/'split.json', z)       # changed afterwards: stopped before any use
        with self.assertRaises(SystemExit) as e: store.Store(self.f).part('adaptive_training')
        self.assertIn('label and part disagree', str(e.exception))

    def test_seven_mm_exactly_is_allowed(self):
        P = self.plan(); d = next(p for p in P if p['split'] == 'test')['defects'][0]; Q = [p for p in P if p['split'] != 'train']; self.splitted(Q+[dict(id='edge', split='train', defects=[[d[0]+7., d[1], 20., 2.]], senders=[0])]); (self.f/'split.json').unlink(); self.assertRaises(SystemExit, self.splitted, Q+[dict(id='edge', split='train', defects=[[d[0]+6.99, d[1], 20., 2.]], senders=[0])])

    def test_later_plates_and_long_chains(self):
        P = self.plan(180, pairs=25); one = [p for p in P if len(p['defects']) == 1]; _, a = self.splitted(one); r, b = self.splitted(P); self.assertTrue(all(b[k] == v for k, v in a.items())); two = [p['id'] for p in P if len(p['defects']) == 2]; self.assertEqual({k for k in two if k not in b}, set(r['left_out'])); self.assertTrue(r['left_out'])
        P = [p for p in self.plan(180, pairs=179) if len(p['defects']) == 2]; (self.f/'split.json').unlink(); r, b = self.splitted(P); self.assertEqual(r['left_out'], []); self.assertEqual(r['count']['adaptive_training']['plates'], 0); self.assertIn('split.most_left_out', ' '.join(r['uneven']))
        (self.f/'split.json').unlink(); r, b = self.splitted(P, most_left_out=.1); self.assertTrue(0 < len(r['left_out']) <= 4); self.assertTrue(all(v['plates'] for v in r['count'].values()))

    def test_no_adaptive_training_now_and_new_plates_for_it_later(self):
        """Share 0: every training plate goes to reconstruction training, and nothing else changes. Later new plates at new positions all become adaptive training, and no old plate moves."""
        P = self.plan(pairs=6); _, usual = self.splitted(P); (self.f/'split.json').unlink(); r, a = self.splitted(P, adaptive_training=0); self.assertEqual({p['id'] for p in P if a[p['id']] == 'reconstruction_training'}, {p['id'] for p in P if p['split'] == 'train'}); self.assertEqual(r['count']['adaptive_training']['plates'], 0); self.assertEqual(set(a), set(usual)); self.assertNotIn('wanted', ' '.join(u for u in r['uneven'] if 'training' in u))
        self.assertEqual(*({k: v for k, v in q.items() if v not in labels.LABELS['train']} for q in (a, usual))); self.assertEqual(store.Store(self.f).part('adaptive_training'), []); now = (self.f/'split.json').read_bytes()
        used = labels.fold([d[:2] for p in P for d in p['defects']]); g = np.arange(0., 200, 10); Z = [z for z in ((x, y) for x in g for y in g if x < y) if np.abs(used-z).max(1).min() > 2. and np.linalg.norm(used-z, axis=1).min() >= 7.]; self.assertGreater(len(Z), 30); hole = lambda z: [250+z[0], 250-z[1], 30., 1.1]; N = [dict(id=f'new{i}', split='train', defects=[hole(z)], senders=[0]) for i, z in enumerate(Z)]+[dict(id=f'pair{i}', split='train', defects=[hole(Z[i]), hole(Z[i+1])], senders=[0]) for i in range(0, 12, 2)]
        later = dict(reconstruction_training=0, adaptive_training=.13); r, b = self.splitted(P+N, **later); self.assertTrue(all(b[k] == v for k, v in a.items())); self.assertEqual({b[p['id']] for p in N}, {'adaptive_training'}); self.assertEqual(r['left_out'], []); self.assertNotIn('even would be 0)', ' '.join(r['uneven'])); self.assertEqual(r['count']['reconstruction_training']['plates'], sum(v == 'reconstruction_training' for v in a.values()))
        old = next(p for p in P if p['split'] == 'train')['defects'][0]; Q = P+N+[dict(id='same place', split='train', defects=[[500-old[0], old[1], 20., 2.]], senders=[0]), dict(id='link', split='train', defects=[[*old[:2], 20., 2.], hole(Z[0])], senders=[0])]; r, c = self.splitted(Q, **later); self.assertEqual(c['same place'], 'reconstruction_training'); self.assertEqual(r['left_out'], ['link']); self.assertTrue(all(c[k] == v for k, v in b.items()))
        (self.f/'split.json').write_bytes(now); near = next(p for p in P if p['split'] == 'validation')['defects'][0]
        for new, set_, words in ((dict(id='near', split='train', defects=[[near[0]+5., near[1], 20., 2.]], senders=[0]), later, 'mm from a validation hole'), (N[0], dict(reconstruction_training=0, adaptive_training=0), 'both 0')):
            with self.assertRaises(SystemExit) as e: self.splitted(P+[new], **set_)
            self.assertIn(words, str(e.exception)); self.assertEqual((self.f/'split.json').read_bytes(), now)

    def test_shapes_for_the_final_test_only(self):
        P = self.plan(); t = [p for p in P if p['split'] == 'test']
        for p, s in zip(t, ((25., 1.), (25., 1.75), (35., 1.), (35., 1.75))): p['defects'][0][2:] = s
        r, part = self.splitted(P); self.assertEqual({part[p['id']] for p in t}, {'final_test'}); self.assertLessEqual({'22.5x2', '25x1', '25x1.75', '35x1', '35x1.75', '37.5x1.5'}, set(r['count']['final_test']['holes_by_shape'])); self.assertIn('22.5x2', r['count']['reconstruction_training']['holes_by_shape'])

    def test_trial_never_trains_on_validation_plates(self):
        self.splitted(self.plan(180, pairs=5)); S = store.Store(self.f); s = load_settings(); a, b = trial.divide(S, s); label = lambda v: {S.plates[i]['split'] for i in v}; self.assertEqual(label(a), {'train'}); self.assertLessEqual(set(S.part('reconstruction_checking')), set(b)); self.assertFalse(set(a) & set(b)); self.assertGreaterEqual(labels.nearest([S.plates[i] for i in a], [S.plates[i] for i in b])[0], 7.); self.assertAlmostEqual(len(b)/len(a+b), .25, delta=.06)

    def test_converting_keeps_label_and_width(self):
        src = self.f.parent/'plates'; src.mkdir(); pairs = [(a, b) for a in range(8) for b in range(8) if a != b]; t = (np.arange(1800)+1)*2.5e-7; y = np.random.default_rng(0).normal(size=(56, 7, 1800)).astype(np.float32)*1e-6
        def write(name, width, **label): np.savez(src/f'{name}.npz', y=y, t=t, transmitter=np.array([f'P{a+1}' for a, _ in pairs]), receiver=np.array([f'P{b+1}' for _, b in pairs]), burst_hz=np.array([100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3]), meta=json.dumps(dict(units='mm', plate_mm=[500, 500, 3.175], signal='defect minus healthy voltage, band filter h5b', commit='c', accuracy='a', defects=[dict(x=300., y=310., diameter=width, depth=.75)], **label)))
        write('A', 22.5, split='train'); write('B', 37.5, split='test'); write('C', 20)
        with unittest.mock.patch.object(store, 'healthy_from_runs', lambda f, n: (np.random.default_rng(1).normal(size=(280, n))*1e-3, {'x': '1'})):
            with self.assertRaises(SystemExit) as e: store.convert_plates(self.f, src, [], 'one')
            self.assertIn('C.npz (None)', str(e.exception)); self.assertFalse(self.f.exists())
            (src/'C.npz').unlink(); r = store.convert_plates(self.f, src, [], 'one'); S = store.Store(self.f); self.assertEqual((r['converted'], r['problems']), (2, [])); self.assertEqual([(p['split'], p['defects'][0][2]) for p in S.plates], [('train', 22.5), ('test', 37.5)]); self.assertEqual(store.check(self.f, self.s)['split_labels'], dict(train=1, validation=0, test=1))
            self.assertRaises(ValueError, S.add, 'no label', [[300, 300, 20, 1.]], np.flatnonzero(TX == 0), np.zeros((35, store.LONG)), 'h', {})
            old = self.f.parent/'old'; tiny(old, 2); self.assertRaises(SystemExit, store.convert_plates, old, src, [], 'one')
        rng = np.random.default_rng(0); at = rng.uniform(100, 400, (100, 2))                                           # one map cell is 3.9 mm, so the width in the maps is right on average over places
        for w in (20., 22.5, 37.5): self.assertAlmostEqual(np.mean([2*np.sqrt(float(examples.truth_maps([[*q, w, 1.]], 'cpu')[0].sum())/np.pi)*500/128 for q in at]), w, delta=.3)

    def test_old_datasets_say_so(self):
        S = tiny(self.f, 30); store.save_json(self.f/'check.json', dict(problems={}, plates=30)); r = store.split(self.f, self.s); self.assertIn('OLD METHOD', r['method']); self.assertIn('OLD METHOD', json.loads((self.f/'split.json').read_text())['method'])
        with unittest.mock.patch('sys.stderr') as e: store.TOLD.clear(); store.Store(self.f).part('reconstruction_training')
        self.assertIn('OLD METHOD', ''.join(str(c) for c in e.write.call_args_list))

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
        fx = examples.Effects(self.s, self.P.unit); C = bad.Check(self.s['bad_readings'], self.P.unit); raw, base, have, x, rng, gen = examples.fixed_scan(self.P, 0, fx, 'normal'); o = torch.arange(280, device='cuda'); self.assertEqual(int((C(raw, base, o) > 0).sum()), 0)
        for k in range(4): self.assertGreater(float((C(fx.broken(raw, torch.full((280,), k, device='cuda'), gen), base, o) > 0).float().mean()), .9, examples.BROKEN[k])

    def scans(self, always, quiet=True, C=False, D=True, mode='same plate', stress=False, **more):
        """Recordings of all 280 options in units of the healthy signal, without noise and sensor drift if quiet."""
        s = load_settings(**{**SMALL, 'healthy_scan.mode': mode, **(PERFECT if quiet else {}), **more}); fx = examples.Effects(s, self.P.unit); gen = torch.Generator('cuda').manual_seed(3); o = torch.arange(280, device='cuda'); w = 0*o; x = fx.draw(self.P, w[:1], gen, torch.full((1,), C, device='cuda'), always, stress); H, d, h = self.P.signals(w[:1], 0*o, o, x, D); raw, base = fx.record(H, d, h, o, 0*o, x, gen); u = self.P.unit[fx.freq][:, None]; return raw/u, base/u, x, s

    def test_effects_that_belong_to_both_scans_are_in_both(self):
        """Without defect, noise, temperature, trigger and timing the two recordings must be exactly the same, whatever group C does; and C must do something."""
        a, b, _, _ = self.scans(False, D=False); self.assertTrue(torch.equal(a, b)); c, d, _, _ = self.scans(True, C=True, D=False, **{**NOTHING, 'C.all_real_plates.scope_bits': 8}); self.assertTrue(torch.equal(c, d)); self.assertGreater(float((c-a).abs().max()), .05)

    def test_every_recording_has_its_own_timing_in_both_scans(self):
        far = torch.tensor(FREQ, device='cuda'); w = 2*np.pi*1e3*torch.tensor(KHZ, device='cuda')[far]; clean = self.P.H[self.P.key[0]][:, :T]; slope = torch.gradient(clean, spacing=DT, dim=1)[0]
        a, b, x, _ = self.scans(True, D=False, **{**NOTHING, 'always_on.recording_timing_us': .02, 'C.size_without_C': 0.}); late = [-((y-clean)*slope).sum(1)/slope.square().sum(1)*1e6 for y in (a, b)]
        for v in late: self.assertAlmostEqual(float(v.std()), .02, delta=.004); self.assertLess(abs(float(v.mean())), .005)
        self.assertLess(abs(float(torch.corrcoef(torch.stack(late))[0, 1])), .25)

    def test_the_ai_gets_the_finished_recordings(self):
        """Nothing is added after lining up: the new recording reaches the AI as it was before, and hidden sections are hidden in both recordings before. (Without C, because its oscilloscope steps make other samples exactly 0 too.)"""
        s = switched(load_settings(**SAME), 'D'); prep = Prepare(fit.fit_scale(self.P, s), s, False); B = examples.Batches(self.P, prep, s); given = []; real = prep.__call__
        class Spy:
            warmer, mode, other, version = prep.warmer, prep.mode, prep.other, prep.version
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
        make = lambda d, e: dict(plate=str(d), case='normal', senders='all', count=35, defects=d, score=.5, errors=[.1]*7, facts=[0, 0, 0, 1., 1., .1], met=False, warned=False, found=[v is not None for v in e], each=e, skipped=0); t = score.shape_table([make([[100, 100, 20, 1.5], [300, 300, 40, 2.]], [[1., 2., .1], None]), make([[200, 100, 40, 2.]], [[3., 2., .1]])], [[20., 1.5]], [1., .1], self.s['trial'])
        got = {r['shapes']: r for r in t['defects']}; self.assertEqual((got['new']['found'], got['known']['found'], got['known']['centre_mm']), (1., .5, 3.)); self.assertEqual({r['shapes']: r['plates'] for r in t['plates']}, {'with a new shape': 1, 'known shapes only': 1}); self.assertEqual([r['new'] for r in t['by_shape']], [True, False])

    # ---------------------------------------------------------------- healthy scan of another plate, or none
    def lined_up(self, mode='other plate', C=True, D=True, more={}, spoil=None, count=140, seed=0, stress=False, places=None):
        """Estimates on noisy recordings, then measures on clean ones. -> size of what is wrongly left before and after, against the healthy signal; share of the defect signal that is kept; numbers"""
        a, b, x, s = self.scans(True, False, C, mode=mode, stress=stress, **{'C.all_real_plates.scope_bits': 0, **more}); h, g, _, _ = self.scans(True, True, C, D=False, mode=mode, stress=stress, **{**more, **PERFECT}); f, _, _, _ = self.scans(True, True, C, mode=mode, stress=stress, **{**more, **PERFECT}); q = torch.tensor(np.random.default_rng(seed).permutation(280)[:count], device='cuda'); prep = Prepare(fit.fit_scale(self.P, s), s, False); v, w = (z[:1]/(1+x['old']['stretch'][:, None, None]) for z in (self.P.group, self.P.phase))
        if spoil is not None: a = spoil(a)
        L = prep.other.estimate(a[q][None], b[q][None], q[None], torch.ones(1, count, dtype=torch.bool, device='cuda'), v, w, None, None if places is None else places(x)); wrong = h[q]-prep.other(h[q], g[q], q, 0*q, L, v, w); d = (f-h)[q]; return float((h-g)[q].norm()/h[q].norm()), float(wrong.norm()/h[q].norm()), float(1+(wrong*d).sum()/d.square().sum()), L, x, prep

    def test_new_scans_are_the_same_in_every_mode(self):
        A = {m: self.scans(True, False, C=True, mode=m) for m in ('other plate', 'none', 'same plate')}; a = A['other plate']; [self.assertTrue(torch.equal(a[0], v[0])) for v in A.values()]; self.assertGreater(float((a[1]-A['same plate'][1]).norm()/a[1].norm()), .05)
        for k in ('gain', 'delay', 'curve', 'position', 'stretch'): self.assertFalse(torch.equal(a[2]['new'][k], a[2]['old'][k]), k); self.assertTrue(torch.equal(A['same plate'][2]['new'][k], A['same plate'][2]['old'][k]), k)

    def test_shared_differences_are_in_both_scans_and_the_others_keep_their_range(self):
        fx = examples.Effects(load_settings(**SMALL), self.P.unit); gen = torch.Generator('cuda').manual_seed(0); n = 4000; on = torch.ones(n, dtype=torch.bool, device='cuda'); a, b = fx.two_plates(n, gen, on, on.float()); c = fx.c['between_two_plates']; top = lambda v: float(v.abs().max())
        self.assertAlmostEqual(top(a['position']-b['position']), .2, delta=.002); self.assertAlmostEqual(top(a['gain']/b['gain']-1), .2, delta=.002); self.assertAlmostEqual(top(a['delay']-b['delay'])*1e6, .1, delta=.002); self.assertAlmostEqual(top((1+a['stretch'])/(1+b['stretch'])-1), .005, delta=1e-4); self.assertAlmostEqual(top(b['stretch']), .03, delta=1e-3); self.assertLess(top(a['fade']-b['fade']), 1e-6); self.assertGreater(top(b['fade']), .6)
        self.assertTrue(torch.equal(a['curve'][:, 8], b['curve'][:, 8])); self.assertGreater(top(b['curve'][:, 8]), .2); self.assertEqual(top(b['curve'][:, :8]), 0.); self.assertAlmostEqual(float((a['curve']-b['curve'])[:, :8, :, 0].std()), c['by_frequency_strength'], delta=.002)
        a, b = fx.two_plates(n, gen, on, on.float(), True); self.assertAlmostEqual(top(a['position']), 1.5, delta=.01); self.assertLess(abs(float(torch.corrcoef(torch.stack([a['stretch'], b['stretch']]))[0, 1])), .1)
        a, b, _, _ = self.scans(True, C=True, D=False, mode='other plate', **{**NOTHING, 'C.all_real_plates.scope_bits': 0, **{f'C.between_two_plates.{k}': 0. for k in ('position_mm', 'time_stretch', 'sensor_strength', 'sensor_delay_us', 'by_frequency_strength', 'by_frequency_delay_us')}}); self.assertLess(float((a-b).abs().max()), 1e-3)                       # only shared differences: both scans are the same

    def test_the_stress_test_is_never_in_training(self):
        s = switched(self.s, 'CD'); B = examples.Batches(self.P, Prepare(fit.fit_scale(self.P, s), s, False), s); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0); real = B.fx.two_plates; seen = []
        with unittest.mock.patch.object(B.fx, 'two_plates', lambda *a: seen.append(a[4]) or real(*a)): [B(rng, gen) for _ in range(5)]
        self.assertEqual(seen, [False]*5); self.assertNotIn(examples.STRESS, examples.CASES); raw = {k: examples.fixed_scan(self.P, 0, B.fx, k) for k in ('real life', examples.STRESS)}; self.assertGreater(float(raw[examples.STRESS][3]['new']['position'].abs().max()), .5); self.assertLessEqual(float(raw['real life'][3]['new']['position'].abs().max()), .2)

    def test_x_y_shift_delay_and_speed_are_told_apart(self):
        """Clean S0 and A0 waves, one kind of difference at a time, large enough to be seen."""
        off = {f'C.between_two_plates.{k}': 0. for k in ('position_mm', 'time_stretch', 'sensor_strength', 'sensor_delay_us', 'by_frequency_strength', 'by_frequency_delay_us')}; move = lambda x: ((x['new']['position']-x['old']['position']).flatten(1)[0], (x['new']['delay']-x['old']['delay'])[0]*1e6)
        for name, size in (('position_mm', .5), ('sensor_delay_us', .3)):
            _, _, _, L, x, prep = self.lined_up(count=280, D=False, more={**off, f'C.between_two_plates.{name}': size}); p, t = move(x); o = torch.arange(280, device='cuda'); S = prep.other; way = lambda v: S.place[o]@v; late = S.delay[o]@L['delay'][0]
            if name == 'position_mm': self.assertGreater(float(torch.corrcoef(torch.stack([way(p), way(L['place'][0])]))[0, 1]), .95); self.assertLess(float((way(p)-way(L['place'][0])).square().mean().sqrt()), .4*float(way(p).square().mean().sqrt())); self.assertLess(float((late-late.mean()).abs().median()), .05)
            else: want = S.delay[o, 1:9]@t+x['late'][0]*1e6; self.assertLess(float((late-want).square().mean().sqrt()), .3*float((want-want.mean()).square().mean().sqrt())); self.assertLess(float(way(L['place'][0]).abs().median()), .1)
            self.assertLess(abs(float(L['slower']-x['slower'])), 5e-4)

    def test_positions_measured_by_hand_are_used(self):
        xy = torch.tensor(OPT.sensors, dtype=torch.float32, device='cuda')[None]; more = {'other_plate.measured_error_mm': .01}; both = lambda x: [xy+x[k]['position'] for k in ('new', 'old')]; error = lambda r: float((r[3]['place']-(r[4]['new']['position']-r[4]['old']['position']).flatten(1)).square().mean().sqrt())
        a, b = self.lined_up(count=10, more=more), self.lined_up(count=10, more=more, places=both); self.assertLess(error(b), .02); self.assertLess(error(b), .5*error(a))
        def some(x): new, old = both(x); new = new.clone(); new[0, 2:] = torch.nan; return [new, old]
        c = self.lined_up(count=10, more=more, places=some); d = (c[3]['place']-(c[4]['new']['position']-c[4]['old']['position']).flatten(1))[0]; self.assertLess(float(d[:4].abs().max()), .03)                         # a PZT that was not measured is estimated as before
        s = load_settings(**SMALL); prep = Prepare(fit.fit_scale(self.P, s), s, False); o = torch.tensor([[0]], device='cuda'); zero = torch.zeros(1, device='cuda'); at = xy.clone(); plain = prep.echoes(o, self.P.group[:1], zero, zero); self.assertLess(float((prep.echoes(o, self.P.group[:1], zero, zero, at)-plain).abs().max()), .01); at[0, 0, 0] += 1.; self.assertGreater(float((prep.echoes(o, self.P.group[:1], zero, zero, at)-plain).abs().max()), .5)
        torch.manual_seed(0); net = build_model(fit.model_settings(s)).cuda().eval(); raw, base, _, x, *_ = examples.fixed_scan(self.P, 0, examples.Effects(s, self.P.unit), 'real life'); maps_of([net], prep, raw, base, self.P.group[0], self.P.phase[0], [[3, 77]], places=[v[0] for v in both(x)])

    def test_position_file(self):
        from reconstruction_ai.large.sensors import read_places
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)/'p.json'; f.write_text(json.dumps({'P1': [40.1, 39.9], 'P3': [460, 40.2]})); v = read_places(f); self.assertAlmostEqual(float(v[0, 0]), 40.1, places=4); self.assertTrue(bool(torch.isnan(v[1]).all())); self.assertAlmostEqual(float(v[2, 1]), 40.2, places=4)
            for bad_ in ({'P9': [1, 2]}, {'P1': [4.0, 4.0]}, {'P1': [40.]}): f.write_text(json.dumps(bad_)); self.assertRaises(ValueError, read_places, f)

    def test_position_error_moves_direct_wave_and_echo_by_their_own_paths(self):
        m = examples.Moved('cuda'); o = torch.tensor([0], device='cuda'); fx = examples.Effects(self.s, self.P.unit); a, b = fx.tx[o], fx.rx[o]; p = torch.zeros(1, 8, 2, device='cuda'); u = m.xy[b]-m.xy[a]; u = u/u.norm(); p[0, a[0]] = u[0]; far = float((m.xy[b]-m.xy[a]).norm())/1e3; g, h = self.P.group[:1], self.P.phase[:1]; mid = fx.mid[fx.freq[o]][:, None]; at = lambda v: int((far/float(v)+float(mid))/DT)
        t = [v[0]*1e6 for v in m(p, 0*o, o, a, b, fx.freq[o], mid, g, h)]; [self.assertAlmostEqual(float(t[k][at(g[0, w, 0])]), -1e3/float(v[0, w, 0]), delta=.03) for w in (0, 1) for k, v in enumerate((g, h))]; self.assertGreater(abs(float(t[1][at(g[0, 1, 0])])), 1.2*abs(float(t[0][at(g[0, 1, 0])])))         # A0: the oscillation moves more than the burst                              # 1 mm nearer: earlier by 1 mm / speed
        spot = (m.xy[a]-50*u)[:, None]; t = m(p, 0*o, o, a, b, fx.freq[o], mid, g, h, spot)[0][0]*1e6; self.assertGreater(float(t[at(g[0, 0, 0])]), .1)                                 # a defect behind the PZT: later

    def test_another_plate_is_corrected_and_the_defect_stays(self):
        before, after, kept, L, x, _ = self.lined_up(more={'C.between_two_plates.position_mm': 0.}); self.assertGreater(before, .15); self.assertLess(after, .4*before); self.assertGreater(kept, .75); self.assertLess(kept, 1.25); self.assertLess(abs(float(L['slower']-x['slower'])), 1e-3)
        before, after, kept, *_ = self.lined_up(); self.assertLess(after, .7*before); self.assertGreater(kept, .75); before, after, *_ = self.lined_up(stress=True); self.assertLess(after, before)

    def test_no_difference_gives_no_correction(self):
        _, after, _, L, _, prep = self.lined_up('other plate', C=False, D=False, more={**NOTHING, 'C.size_without_C': 0., 'every_example.sensor_strength_sd': 0., 'every_example.sensor_drift_sd': 0.}); o = torch.arange(280, device='cuda'); size, late = (prep.other.strength[o] @ L['strength'][0]).abs(), prep.other.shift(o, 0*o, L).abs()*1e6; self.assertLess(float(size.median()), .06); self.assertLess(float(late.median()), .1); self.assertLess(after, .15)

    def test_paths_a_defect_blocks_do_not_spoil_the_sensors(self):
        """A defect on some straight lines: these recordings get much weaker and later from the start."""
        hit = torch.zeros(280, dtype=torch.bool, device='cuda'); hit[torch.arange(0, 280, 20, device='cuda')[:, None]+torch.arange(5, device='cuda')] = True; spoil = lambda a: torch.where(hit[:, None], .4*torch.roll(a, 5, 1), a); more = {'C.between_two_plates.position_mm': 0.}
        a, b = self.lined_up(more=more, D=False), self.lined_up(more=more, D=False, spoil=spoil); o = torch.arange(280, device='cuda')[~hit]; S = a[5].other; self.assertLess(float((S.strength[o] @ (a[3]['strength']-b[3]['strength'])[0]).abs().median()), .12); self.assertLess(b[1], 2*a[1]+.05)

    def test_without_a_healthy_scan_nothing_of_it_reaches_the_ai(self):
        s = switched(load_settings(**{**SMALL, 'healthy_scan.mode': 'none'}), 'CD'); prep = Prepare(fit.fit_scale(self.P, s), s, False); B = examples.Batches(self.P, prep, s); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0)
        for _ in range(8): obs, _ = B(rng, gen); self.assertFalse(bool(B.last['has'].any())); self.assertEqual(float(obs['signals'][:, :, 1].abs().sum()), 0.); self.assertEqual(float(obs['context'][..., -1].abs().sum()), 0.); self.assertGreater(float(obs['signals'][:, :, 0].abs().sum()), 0)
        raw, base, *_ = examples.fixed_scan(self.P, 0, B.fx, 'normal'); torch.manual_seed(0); net = build_model(fit.model_settings(s)).cuda().eval(); m = [maps_of([net], prep, raw, b, self.P.group[0], self.P.phase[0], [[3, 77]]) for b in (base, None)]; self.assertTrue(all(torch.equal(m[0][k], m[1][k]) for k in m[0])); self.assertEqual(fit.fit_left(self.P, s, prep), {})

    def test_warning_when_the_healthy_scan_does_not_fit(self):
        for mode in ('same plate', 'other plate'):
            s = load_settings(**{**SMALL, 'healthy_scan.mode': mode}); prep = Prepare(fit.fit_scale(self.P, s), s, False); prep.limits = fit.fit_left(self.P, s, prep); self.assertEqual(set(prep.limits), {'3', '10'}); fx = examples.Effects(s, self.P.unit); torch.manual_seed(0); net = build_model(fit.model_settings(s)).cuda().eval(); rng = np.random.default_rng(0); sets = [sorted(rng.permutation(280)[:35].tolist()) for _ in range(5)]
            raw, base, *_ = examples.fixed_scan(self.P, 0, fx, 'normal', 1); left = lambda b: maps_of([net], prep, raw, b, self.P.group[0], self.P.phase[0], sets)['left']; good, bad_ = left(base), left(base[torch.arange(280, device='cuda').roll(35)]); self.assertFalse(any(prep.too_much(v, 35) for v in good)); self.assertTrue(all(prep.too_much(v, 35) for v in bad_)); self.assertFalse(prep.too_much(left(None)[0], 35))

    def test_report_per_hole(self):
        row = lambda p, d, e, false: dict(plate=p, case='normal', senders='all', count=35, defects=d, each=e, facts=[0, 0, false], warned=False); t = {r['holes']: r for r in score.holes([row('a', [[0, 0, 20, .75], [9, 9, 40, 2.]], [[2., 1., .1], [4., 4., .3]], 1), row('b', [[0, 0, 20, .75]], [None], 0), row('d', [[0, 0, 40, .75]], [None], 0), row('c', [[0, 0, 20, 2.]], [[3., 2., .2]], 0)], self.s['trial'])}
        self.assertEqual([t[k]['number'] for k in ('all', '20x0.75', '0.75 deep', 'deeper')], [5, 2, 3, 2]); self.assertEqual((t['20x0.75']['found'], t['20x0.75']['false_holes'], t['20x0.75']['width_percent']), (.5, .5, 5.)); self.assertAlmostEqual(t['deeper']['position_mm'], 3.5); self.assertAlmostEqual(t['all']['found'], .6); self.assertNotIn('note', t['all']); larger = [dict(row('a', [[0, 0, 20, 2.]], [None], 0), case=examples.LARGER)]; self.assertIn('about 9%', score.holes(larger, self.s['trial'])[0]['note']); self.assertAlmostEqual(t['all']['depth_mm'], .2)

    def test_stretch_by_nothing_changes_nothing(self):
        y = self.P.H[self.P.key[0], :5]; z = torch.zeros(5, device='cuda'); self.assertLess(float((stretch(y, torch.tensor(FREQ[:5], device='cuda'), z, z, T)-y[:, :T]).abs().max()/y.abs().max()), 1e-3)

    def test_kept_shares_give_the_same_maps(self):
        """Adaptive AI: joined shares against a normal calculation, for both lookups and broken recordings."""
        from reconstruction_ai.large.adaptive import Bench, Link, Scans
        for on, mode in (('', 'other plate'), ('AB', 'other plate'), ('', 'same plate'), ('AB', 'none')):
            s = switched(load_settings(**{**SMALL, 'healthy_scan.mode': mode}), on); prep = Prepare(fit.fit_scale(self.P, s), s, 'B' in on); torch.manual_seed(0); net = build_model(fit.model_settings(s)).cuda().eval(); path = Path(self.t.name)/f'm{on}{mode[:4]}.pt'; fit.save_model(path, net, prep.scale if hasattr(prep, 'scale') else fit.fit_scale(self.P, s), s, fit.start_map([p['defects'] for p in self.S.plates]), {}); L = Link([path]); B = Bench(L, self.P, [0], case='normal'); z = Scans(B, [0]); [z.acquire([o]) for o in (3, 77, 150)]; z.maps(); given = z.numbers(0); H, more = [3, 77, 150], [9, 200]
            _, _, (obs, _) = z.inputs(torch.zeros(1, dtype=torch.long, device='cuda'), [H+more], given); fast = L.one_more(L.shares(obs), 3)
            for j, o in enumerate(more):
                _, _, (one, _) = z.inputs(torch.zeros(1, dtype=torch.long, device='cuda'), [H+[o]], given); from reconstruction_ai.large.prepare import draw_maps; slow = draw_maps(L.models, one)
                for k in slow: self.assertLess(float((slow[k][0]-fast[k][j]).abs().max()), 2e-3)

    def test_predicted_gain_is_the_real_gain_with_another_plate(self):
        """After 12 recordings, when time could be saved with kept numbers: every new recording also changes the correction of the PZTs."""
        from reconstruction_ai.large.adaptive import Bench, Link, Scans
        s = switched(load_settings(**SMALL), 'C'); prep = Prepare(fit.fit_scale(self.P, s), s, False); torch.manual_seed(0); net = build_model(fit.model_settings(s)).cuda().eval(); path = Path(self.t.name)/'gain.pt'; fit.save_model(path, net, prep.scale, s, fit.start_map([p['defects'] for p in self.S.plates]), {}); B = Bench(Link([path]), self.P, [0], case='real life'); truth = score.smooth_truth(B.defects[0]); past = [int(o) for o in np.random.default_rng(1).permutation(280) if not int(B.reason[0, int(o)])]
        def scan(o): z = Scans(B, [0]); [z.acquire([k]) for k in o]; return z
        value = lambda z: float(truth.score(truth.sums_of_maps(z.maps()['probability'], z.maps()['loss']))[0]); z = scan(past[:12]); gain, now_ = z.what_if(0, past[12:15], truth); [self.assertAlmostEqual(float(gain[j]), value(scan(past[:12]+[o]))-value(z), delta=2e-4) for j, o in enumerate(past[12:15])]

    def test_whole_comparison_of_the_three_modes(self):
        """Two steps per model on artificial signals, only to see that everything fits together, also when it continues."""
        from reconstruction_ai.large import healthy
        s = load_settings(**{**SMALL, 'healthy_comparison.steps': 2, 'left_over.scans': 2}); folder = Path(self.t.name)/'three'
        with unittest.mock.patch.object(healthy, 'divide', lambda S, s: (list(range(8)), [8, 9, 10])), unittest.mock.patch('builtins.print'):
            f = healthy.compare(self.S.folder, s, folder, Free(), folder/'small'); r = json.loads(f.read_text())
            with unittest.mock.patch.object(healthy, 'train', side_effect=AssertionError('trained twice')): healthy.compare(self.S.folder, s, folder, Free(), folder/'small')
        self.assertEqual(set(r['models']), {'other plate', 'other plate, but the healthy scan is missing', 'none', 'same plate'}); self.assertEqual(set(r['against_best_case']), set(r['models'])-{'same plate'}); self.assertEqual(set(r['models']['none']['scores']), {*examples.CASES, examples.STRESS}); self.assertEqual(len({v['model'] for v in r['models'].values()}), 3)
        for m, v in r['models'].items(): self.assertTrue({'found', 'false_holes', 'position_mm', 'width_mm', 'depth_mm'} <= set(v['holes'][0])); used = json.loads(torch.load(v['model'], weights_only=True)['settings'])['healthy_scan']['mode']; self.assertEqual(used, m.split(',')[0])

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

    def test_comparison_trains_only_after_approval(self):
        from reconstruction_ai.large import __main__ as M, healthy
        def never(*a, **k): raise AssertionError('trained without approval')
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(healthy, 'train', never), unittest.mock.patch.object(M, 'Guard', never), unittest.mock.patch('builtins.print') as say:
            S = tiny(Path(t)/'d', 12); store.save_json(S.folder/'split.json', dict(parts={p['id']: 'reconstruction_training' for p in S.plates})); M.go(M.options().parse_args(['compare-healthy', str(S.folder)])); self.assertIn('PROPOSAL ONLY', say.call_args[0][0]); self.assertRaises(SystemExit, M.go, M.options().parse_args(['compare-healthy', str(S.folder), '--approved']))
            p = healthy.proposal(S, load_settings(**{'healthy_comparison.seconds_per_step': {'other plate': .3, 'none': .2, 'same plate': .25}, 'healthy_comparison.steps': 6000, 'healthy_comparison.checking_minutes': 6})); self.assertAlmostEqual(p['gpu_hours_together'], 1.55, places=1); self.assertFalse(p['enough'])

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

    def test_a_single_kept_group_is_not_lost(self):
        """Only B passes, as in the real trial of 2026-12-26: B must stay, and E is tested on top of B. Before the repair the trial went back to "nothing"."""
        def play(gain):
            made = []; fake = lambda dataset, q, name, *a, **k: made.append(''.join(g for g in 'ABCDE' if q['switches'][g])) or made[-1]
            def score_of(on, *a): v = {f'p{i}': .5+gain.get(on, 0.)+1e-4*i for i in range(9)}; return {k: v for k in trial.CHECKS}, [], []
            with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(trial, 'train', fake), unittest.mock.patch.object(trial, 'results', score_of), unittest.mock.patch.object(trial, 'divide', lambda S, s: ([0, 1], [2])): tiny(Path(t)/'d', 3); on = trial.trial(Path(t)/'d', load_settings(), Path(t)/'w', Free(), results_folder=t); frozen = json.loads((Path(t)/'w/frozen_settings.json').read_text())
            self.assertEqual(''.join(g for g in 'ABCDE' if frozen['settings']['switches'][g]), on); return made, on
        first = ['', '', 'A', 'B', 'C', 'D']; self.assertEqual(play(dict(B=.03, C=-.05, BE=.05)), (first+['BE'], 'BE')); self.assertEqual(play(dict(B=.03, C=-.05, BE=.031)), (first+['BE'], 'B')); self.assertEqual(play({}), (first+['CE'], 'C'))
        self.assertEqual(play(dict(B=.03, D=.04, C=-.05, BD=.01, DE=.06)), (first+['BD', 'DE'], 'DE')); self.assertEqual(play(dict(C=-.05, E=.05)), (first+['E'], 'E'))          # two pass but don't fit together: the better one stays

    def test_a_third_free_is_enforced(self):
        with self.assertRaises(ValueError): load_settings(**{'every_example.free_of_C_and_D': .2})
        with self.assertRaises(ValueError): load_settings(**{'E.most_repeats_of_missed_types': 4})


if __name__ == '__main__': unittest.main()
