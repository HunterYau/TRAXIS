"""Glue, real test plates, more plates, position errors and the Linux setup, with tiny made-up plates in the simulator's file format.  python -B -m unittest reconstruction_ai.large.tests.test_glue_and_linux"""
import json
from pathlib import Path
import re
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import core, examples, fit, glue, labels, more_plates, positions, ready, setup_linux, store
from reconstruction_ai.large.core import DT, KHZ, OPT, load_settings
from reconstruction_ai.large.tests.test_large import Free, SMALL

GLUE = {**SMALL, 'glue.on': True}; F = np.arange(38, 38+glue.NF)/1800e-6; HZ = np.array([100, 150, 200, 250, 270, 285, 300])*1e3; WINDOW = np.clip(np.minimum(F-F[0], F[-1]-F)/2e4, 0, 1)


def bursts_at(response, burst, t): return np.real((response[:, None]*burst[None])@np.exp(2j*np.pi*np.outer(F, t)))


def world(root, plates, seed=3):
    """Made-up plates as the simulator writes them, with healthy file and glue parts. plates: [(name, label, defects)]"""
    root = Path(root); rng = np.random.default_rng(seed); t = np.arange(1, 1807)*2.4904e-7; late = lambda n, first=4e-5: np.exp(-2j*np.pi*F*(first+rng.uniform(4e-5, 1.2e-4, (*n, 1)))); burst = np.exp(-((F-HZ[:, None])/1.2e4)**2)*WINDOW+0j; a, b = np.array(glue.PAIRS).T; names = dict(transmitter=np.array([f'P{i+1}' for i in a]), receiver=np.array([f'P{i+1}' for i in b]))
    far = np.linalg.norm(OPT.sensors[a]-OPT.sensors[b], axis=1)[:, None]/3e6; H = 1e-2*(late((56,), far)+.5*late((56,), far))*WINDOW; h = root/'TRAXIS-extras/healthy_response.npz'; h.parent.mkdir(parents=True); np.savez(h, response=H, y=bursts_at(H, burst, t), t=t, **names, frequency_hz=F, burst_hz=HZ, burst_filter=burst, band_window=WINDOW, scale=1., dt=2.4904e-7, meta='{}'); code = store.sha(h); lines = ['plate,split']
    for name, label, defects in plates:
        d = np.linalg.norm(OPT.sensors[:, None]-np.array([q[:2] for q in defects])[None], axis=2); way = (d[:, None]+d[None]).min(2)/3e6; P = (1e-3*late((8, 2, 8, 2), way[:, None, :, None, None])*rng.uniform(.3, 1, (8, 2, 8, 2, 1))*WINDOW).astype(np.complex64); whole = P.sum((1, 3), dtype=complex); direct, drive = whole[a, b], whole[range(8), range(8)]; D = WINDOW*(direct-drive[a]*H); f = root/'TRAXIS-dataset'/label/f'{name}.npz'; f.parent.mkdir(parents=True, exist_ok=True); lines.append(f'{name},{label}')
        meta = dict(units='mm', plate_mm=[500, 500, 3.175], signal='defect minus healthy voltage, h5b', split=label, commit='x', accuracy={}, healthy_sha256=code, defects=[dict(zip(('x', 'y', 'diameter', 'depth'), d)) for d in defects]); np.savez(f, y=bursts_at(D, burst, t).astype(np.float32), t=t, response=D.astype(np.complex64), response_direct=direct.astype(np.complex64), response_drive=drive.astype(np.complex64), **names, burst_hz=HZ, meta=json.dumps(meta))
        q = root/'TRAXIS-extras/glue_parts'/label/f'{name}.parts.npz'; q.parent.mkdir(parents=True, exist_ok=True); np.savez(q, parts=P, plate_sha256=store.sha(f), plate=name, sum_error=0.)
    (root/'TRAXIS-dataset/index.csv').write_text('\n'.join(lines)+'\n'); return h


PLATES = [(f't{i}', 'train', [[120+22*i, 330-9*i, 25, 1.5]]) for i in range(6)]+[('t6', 'train', [[163, 182, 25, 1.5]]), ('t7', 'train', [[320, 338.5, 30, 1.5], [400, 150, 30, 1.5]]), ('v0', 'validation', [[250, 110, 30, 1.5]]), ('v1', 'validation', [[210, 70, 30, 1.5]]), ('e0', 'test', [[310, 189, 30, 1.5]])]


class Glue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1); cls.t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); cls.root = Path(cls.t.name); cls.h = world(cls.root, PLATES); cls.f = cls.root/'ai'; cls.s = load_settings(**GLUE); cls.at = core.places(load_settings(data_folder=str(cls.root)))
        cls.made = store.convert_plates(cls.f, cls.at['plates'], [cls.h], 'main', cls.at['parts']); cls.checked = store.check(cls.f, cls.s); cls.told = store.split(cls.f, cls.s); cls.S = store.Store(cls.f); cls.P = store.Pool(cls.S, range(len(cls.S)), 99)

    @classmethod
    def tearDownClass(cls): cls.t.cleanup()

    def number(self, name): return self.P.ids.index(f'main:{name}')

    def test_converted_and_checked(self):
        self.assertEqual((self.made['converted'], self.made['problems'], self.made['glue']), (11, [], True)); self.assertEqual(self.checked['problems'], {}); self.assertEqual(store.convert_plates(self.f, self.at['plates'], [self.h], 'main', self.at['parts'])['already_there'], 11)

    def test_signals_follow_the_written_formula(self):
        """An independent, slow calculation in double precision against the GPU, for random thicknesses."""
        i = self.number('t7'); u, w = np.random.default_rng(0).uniform(10, 60, (2, 8)); T = glue.Table('cpu'); s, r = (getattr(T, k)(u).numpy().astype(complex) for k in ('send', 'receive')); G = self.P.glue.G[i].cpu().numpy().astype(complex); X = np.load(glue.TABLES/'split_30um.npz')['parts'].astype(complex)
        with np.load(self.h) as z: H, burst = z['response'], z['burst_filter'][[0, 1, 2, 3, 6]]
        parts = G[:256].reshape(8, 2, 8, 2, -1); o = torch.arange(280, device='cuda'); get = self.P.glue.signals(0*o+i, 0*o, 0*o, o, *(torch.tensor(v, dtype=torch.float32, device='cuda')[None] for v in (u, w))); t = np.arange(core.T)*DT
        for k in (0, 57, 131, 279):
            a, b, q = OPT.tx[k], OPT.rx[k], OPT.freq[k]; p = glue.PAIRS.index((a, b)); new = H[p]+((s[a]*r[b]-1)*X[p]).sum(0); f = lambda c: s[a][:, None]*r[c][None]; one = lambda c: parts[a][:, c]; D = G[256+p]+WINDOW*((f(b)*one(b)).sum((0, 1))-(f(a)*one(a)).sum((0, 1))*new-one(b).sum((0, 1))+one(a).sum((0, 1))*H[p])
            for y, z in zip(get, (new, D)): x = bursts_at(z[None], burst[[q]], t)[0, 0]/float(self.P.unit[q]); self.assertLess(np.linalg.norm(y[k, :core.T].cpu().numpy()-x)/np.linalg.norm(x), 1e-4)

    def test_30_um_gives_the_simulated_signals(self):
        i = self.number('t2'); o = torch.arange(280, device='cuda'); u = torch.full((1, 8), 30., device='cuda'); H, D, before = self.P.glue.signals(0*o+i, 0*o, 0*o, o, u, u); S = self.S; self.assertIs(H, before)
        for y, want in ((H, S.healthy(S.plates[i]['healthy'])), (D, S.change(self.P.now[i]))): want = torch.tensor(np.asarray(want), dtype=torch.float32, device='cuda'); self.assertLess(float(((y-want).norm(dim=1)/want.norm(dim=1)).max()), 3e-3)

    def test_training_is_random_and_validation_stays_fixed(self):
        fx = examples.Effects(self.s, self.P.unit); i, v = self.number('t1'), self.number('v0'); g = torch.Generator('cuda').manual_seed(1); w = torch.tensor([i, i], device='cuda'); x, y = fx.draw(self.P, w, g), fx.draw(self.P, w, g); u = torch.cat([*x['glue'], *y['glue']]); self.assertEqual(len(u.unique()), 64); self.assertGreaterEqual(float(u.min()), 10.); self.assertLessEqual(float(u.max()), 60.)
        a, b = (examples.fixed_scan(self.P, v, fx, 'normal', d)[3]['glue'] for d in (0, 1)); saved = glue.read_fixed(self.f)['plates']['main:v0']; self.assertTrue(torch.equal(a[0], b[0])); np.testing.assert_allclose(a[0][0].cpu(), saved['tested'], rtol=1e-6); np.testing.assert_allclose(a[1][0].cpu(), saved['healthy'], rtol=1e-6)
        before = (self.f/glue.FILE).read_bytes(); store.split(self.f, self.s); self.assertEqual((self.f/glue.FILE).read_bytes(), before); self.assertEqual(set(glue.read_fixed(self.f)['plates']), {'main:v0', 'main:v1', 'main:e0'}); same = examples.Effects(load_settings(**{**GLUE, 'healthy_scan.mode': 'same plate'}), self.P.unit).draw(self.P, w, g)['glue']; self.assertIs(same[0], same[1])

    def test_near_real_test_plates_are_left_out(self):
        """The test calculates the folded distances itself."""
        real = self.s['split']['real_test_plates']; f = lambda q: np.sort(np.abs(np.array(q)-250)); near = {n for n, l, ds in PLATES if l == 'train' and min(np.linalg.norm(f(d[:2])-f(r)) for d in ds for r in real['holes_mm']) <= 3}; r = self.told['near_the_real_test_plates']; part = self.S.split()
        self.assertEqual({p.split(':')[1] for p in r['plates']}, near); self.assertEqual(r['training_plates_left_out'], len(near)); self.assertTrue(all(f'main:{n}' not in part for n in near)); self.assertTrue(all(f'main:{n}' in part for n, l, _ in PLATES if n not in near)); self.assertEqual(r['test_plates_near'], 1)

    def test_mirrored_copies_and_the_limit(self):
        real = dict(holes_mm=[[160, 180]], keep_away_mm=3.); P = [dict(id=str(i), split='train', defects=[[*q, 20, 1]]) for i, q in enumerate([(163, 180), (163.01, 180), (180, 160), (340, 180), (320, 340), (320, 337), (250, 250)])]+[dict(id='two', split='train', defects=[[100, 100, 20, 1], [160, 320, 20, 1]])]; self.assertEqual(set(labels.near_real(P, real)), {'0', '2', '3', '4', '5', 'two'})
        with self.assertRaises(SystemExit) as e: labels.verify([P[0]], {'0': 'reconstruction_training'}, [], 1., 2., 7., real)
        self.assertIn('real test plate', str(e.exception))

    def test_nothing_is_written_when_parts_or_labels_are_wrong(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); h = world(t, PLATES[:2]); go = lambda parts=t/'TRAXIS-extras/glue_parts': store.convert_plates(t/'ai', t/'TRAXIS-dataset', [h], 'main', parts); q = t/'TRAXIS-extras/glue_parts/train/t1.parts.npz'; q.rename(t/'away'); self.assertRaisesRegex(SystemExit, '1 of 2 plates have no glue parts', go); self.assertFalse((t/'ai/plates.jsonl').exists()); (t/'away').rename(q)
            (t/'TRAXIS-dataset/test').mkdir(); (t/'TRAXIS-dataset/train/t1.npz').rename(t/'TRAXIS-dataset/test/t1.npz'); self.assertRaisesRegex(SystemExit, 'wrong folder', go); (t/'TRAXIS-dataset/test/t1.npz').rename(t/'TRAXIS-dataset/train/t1.npz')
            z = dict(np.load(q)); z['plate_sha256'] = 'x'; np.savez(q, **z); r = go(); self.assertEqual(r['converted'], 1); self.assertIn('belong to another plate', r['problems'][0]); self.assertRaisesRegex(SystemExit, 'another folder', go, None)

    def test_a_dataset_without_parts_needs_glue_off(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); h = world(t, PLATES[:2]); store.convert_plates(t/'ai', t/'TRAXIS-dataset', [h], 'main'); P = store.Pool(store.Store(t/'ai'), [0, 1], 2); g = torch.Generator('cuda').manual_seed(0); w = torch.zeros(1, dtype=torch.long, device='cuda'); self.assertRaisesRegex(SystemExit, 'no glue parts', examples.Effects(self.s, P.unit).draw, P, w, g); self.assertIsNone(examples.Effects(load_settings(**SMALL), P.unit).draw(P, w, g)['glue'])

    def test_training_and_maps_work_with_glue(self):
        S = self.S; a, b = [self.P.now[self.number(f't{i}')] for i in range(5)], [self.P.now[self.number(n)] for n in ('v0', 'v1')]; f = fit.train(self.f, self.s, 'glue', self.t.name, Free(), (a, b), results=self.t.name); net, prep, _ = fit.load_model(f); V = store.Pool(S, b, 2); from reconstruction_ai.large.score import judge; rows = judge([net], prep, V, self.s, ('normal', 'real life')); self.assertTrue(rows and all(np.isfinite(r['score']) for r in rows))

    def test_a_place_for_exact_position_errors(self):
        """The imitation switches itself off and the exact changes arrive in the signals; the calculation itself doesn't exist yet."""
        s = load_settings(**{**GLUE, 'position_errors.method': 'exact'}); fx = examples.Effects(s, self.P.unit); w = torch.tensor([self.number('t3')], device='cuda'); o = torch.arange(280, device='cuda'); x = fx.draw(self.P, w, torch.Generator('cuda').manual_seed(0)); self.assertRaisesRegex(SystemExit, 'does not exist yet', self.P.signals, w, 0*o, o, x); asked = []

        class Some:
            def __init__(self, size): self.size = size
            def healthy(self, g, key, pair, sent, received): asked.append((sent, received)); return self.size*torch.ones(len(pair), 2, glue.NF, dtype=torch.complex64, device='cuda')
        old = self.P.signals(w, 0*o, o, dict(x, exact=False)); got = {}
        for size in (0., 1e-3):
            with unittest.mock.patch.object(positions, 'Exact', lambda: Some(size)): self.P.glue.moves = None; got[size] = self.P.signals(w, 0*o, o, x)
        self.assertTrue(torch.equal(got[1e-3][1], old[1])); self.assertEqual(fx.draw(self.P, w, torch.Generator('cuda').manual_seed(0), stress=True)['exact'], False)          # holes stay at the planned positions
        p, q = x['new']['position'], x['old']['position']; self.assertLessEqual(float(torch.stack([p, q]).abs().max()), .2); self.assertGreater(float((p-q).abs().min()), 0); still = examples.Effects(load_settings(**{**GLUE, 'position_errors.method': 'exact', 'healthy_scan.mode': 'same plate'}), self.P.unit).draw(self.P, w, torch.Generator('cuda').manual_seed(0)); self.assertIs(still['new']['position'], still['old']['position'])
        self.P.glue.moves = None; self.assertTrue(all(torch.allclose(a, b, atol=1e-5) for a, b in zip(old, got[0.]))); self.assertGreater(float((got[1e-3][0]-old[0]).abs().max()), 1e-3); torch.testing.assert_close(asked[0][0], x['new']['position'][0, fx.tx]); torch.testing.assert_close(asked[1][1], x['old']['position'][0, fx.rx])
        self.assertRaises(SystemExit, positions.method, {'position_errors': {'method': 'other'}})

    def test_ready_names_what_is_wrong(self):
        s = load_settings(**{'data_folder': str(self.root), 'expected_plates': dict(train=8, validation=2, test=1)}); R = ready.Report(); at = core.places(s)
        with unittest.mock.patch('builtins.print'), unittest.mock.patch.object(ready, 'against_tool'): P = ready.look(store.plate_files(at['plates'])); ready.plates(R, s, P, at['plates']); ready.data(R, s, P, at); self.assertEqual([r for r in R.rows if r['ok'] is False], []); self.assertEqual(R.facts['near_the_real_test_plates']['training_plates_left_out'], self.told['near_the_real_test_plates']['training_plates_left_out']); s['expected_plates']['train'] = 9; at['parts'] = self.root/'nowhere'; R = ready.Report(); ready.plates(R, s, P, at['plates']); ready.data(R, s, P, at)
        self.assertEqual({r['what'] for r in R.rows if r['ok'] is False}, {'plates', 'glue parts'})


class Unseen(unittest.TestCase):
    def test_plates_with_unseen_sizes(self):
        """Converted from their own folder with parts from a folder the user names; the final test needs all of them."""
        from reconstruction_ai.large import __main__ as M
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as t2:
            t, t2 = Path(t), Path(t2); h = world(t, PLATES[:9]); world(t2, [(f'u{i}', 'test', [[250, 200+10*i, [25, 35][i], 1.]]) for i in range(2)]); (t/'TRAXIS-extras/shared').mkdir(); h = h.rename(t/'TRAXIS-extras/shared'/h.name); new, parts = t/'TRAXIS-extras/final_test_unseen_sizes', t/'any name'; new.mkdir(); parts.mkdir()
            for f in (t2/'TRAXIS-dataset/test').glob('*.npz'): f.rename(new/f.name)
            for f in (t2/'TRAXIS-extras/glue_parts/test').glob('*.npz'): f.rename(parts/f.name)
            at = [f'data_folder={t}', 'unseen_sizes.count=2', 'split.real_test_plates.holes_mm=[]', 'healthy_scans.checking=1', 'healthy_scans.final_test=1']; s = load_settings(**{'data_folder': str(t), 'unseen_sizes.count': 2}); where = core.places(s); go = lambda *a: M.go(M.options().parse_args([*a, '--set', *at])); P = ready.look(store.plate_files(where['plates'])); self.assertIn(h, where['healthy']); need = lambda n=2: store.need_unseen(store.Store(where['dataset']), where['unseen'], n)
            with unittest.mock.patch('builtins.print'):
                R = ready.Report(); ready.unseen(R, s, P, where, parts); self.assertEqual([r for r in R.rows if r['ok'] is not True], []); R = ready.Report(); ready.unseen(R, s, P, where, None); self.assertEqual([r['ok'] for r in R.rows if r['ok'] is not True], [None]); s['unseen_sizes']['count'] = 39; R = ready.Report(); ready.unseen(R, s, P, where, t/'nowhere'); self.assertEqual(sum(r['ok'] is False for r in R.rows), 2)
                go('convert'); go('check'); go('split'); self.assertRaisesRegex(SystemExit, '2 of 2 plates with unseen sizes are not in the final test', need); self.assertRaisesRegex(SystemExit, 'name the folder', go, 'convert', '--unseen-sizes'); go('convert', '--unseen-sizes', '--parts', str(parts)); go('check'); go('split')
            need(); self.assertRaisesRegex(SystemExit, '39 are expected', need, 39); S = store.Store(where['dataset']); self.assertEqual({S.split()[f'unseen:u{i}'] for i in range(2)}, {'final_test'})

    def test_parts_beside_their_plates(self):
        """Parts files are never taken for plates, wherever they lie."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for f in ('a/plates/x.npz', 'a/parts/x.parts.npz', 'a/healthy_response.npz', 'b/y.npz', 'b/y.parts.npz'): (t/f).parent.mkdir(parents=True, exist_ok=True); (t/f).touch()
            self.assertEqual([f.name for f in store.plate_files(t/'a')], ['x.npz']); self.assertEqual([f.name for f in store.plate_files(t/'b')], ['y.npz']); self.assertEqual(store.parts_file(t/'a/parts', t/'a/plates/x.npz'), t/'a/parts/x.parts.npz'); self.assertEqual(store.parts_file(t/'b', t/'b/y.npz'), t/'b/y.parts.npz')


class Plan(unittest.TestCase):
    def test_strengths_are_smaller_only_with_glue(self):
        a, b, c = load_settings(), load_settings(**{'glue.on': False}), load_settings(**{'glue.on': False, 'every_example.sensor_strength_sd': .03}); k = lambda s: (s['every_example']['sensor_strength_sd'], s['C']['between_two_plates']['sensor_strength'], s['C']['between_two_plates']['by_frequency_strength'], s['C']['stress_test']['sensor_strength']); self.assertEqual(k(a), (.02, .15, .015, .15)); self.assertEqual(k(b), (.05, .2, .03, .2)); self.assertEqual(k(c)[0], .03)

    def test_glue_table(self):
        T = glue.Table('cpu'); torch.testing.assert_close(T.send(30.), torch.ones(2, glue.NF, dtype=torch.complex64)); self.assertRaises(ValueError, T.send, 61.); d = T.usual_differences(10, 60); self.assertTrue(.02 < d['send'] < .06 and .05 < d['receive'] < .12 and d['delay_us'] < .02)

    def test_sets_of_plates_are_nested(self):
        with tempfile.TemporaryDirectory() as t:
            rng = np.random.default_rng(0); P = [dict(id=f'p{i}', split='train', senders=[0], defects=[[*rng.uniform(60, 440, 2), 20, 1.]]) for i in range(80)]+[dict(id=f'v{i}', split='validation', senders=[0], defects=[[*rng.uniform(60, 440, 2), 20, 1.]]) for i in range(5)]
            for i in range(0, 40, 2): P[i+1]['defects'] = [[*P[i]['defects'][0][:2], 30, 2.]]          # pairs at one position
            (Path(t)/'plates.jsonl').write_text('\n'.join(map(json.dumps, P))+'\n'); S = store.Store(t); S.part = lambda part, final=False: [i for i, p in enumerate(P) if (p['split'] == 'train') == (part == 'reconstruction_training')]; s = load_settings(); sets = more_plates.nested(S, s); a, b, c = (set(sets[k]) for k in ('0.25', '0.5', '1')); self.assertTrue(a < b < c); self.assertEqual(len(c), 80); self.assertLessEqual(abs(len(a)-20), 2); self.assertLessEqual(abs(len(b)-40), 2)
            for x in (a, b): self.assertTrue(all((i in x) == (i+1 in x) for i in range(0, 40, 2)))
            q = more_plates.proposal(S, s, t); self.assertEqual(q['checking_plates'], 5); self.assertIn('guess', q['measured'])

    def test_more_plates_trains_only_after_approval(self):
        from reconstruction_ai.large import __main__ as M
        def never(*a, **k): raise AssertionError('trained without approval')
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(more_plates, 'compare', never), unittest.mock.patch.object(M, 'Guard', never), unittest.mock.patch.object(more_plates, 'proposal', lambda *a: {}), unittest.mock.patch('builtins.print') as say: (Path(t)/'d').mkdir(); (Path(t)/'d/plates.jsonl').write_text(''); M.go(M.options().parse_args(['more-plates', str(Path(t)/'d')])); self.assertIn('PROPOSAL ONLY', say.call_args[0][0])

    def test_no_windows_paths_or_windows_only_code(self):
        """Everything the program for the Linux computer uses."""
        root = core.HERE.parents[1]; files = [*core.HERE.glob('*.py'), *core.HERE.glob('*.json'), *(root/'reconstruction_ai').glob('*.py'), *(root/'adaptive_ai').glob('*.py')]; self.assertGreater(len(files), 20)
        for f in files:
            text = f.read_text(encoding='utf-8'); self.assertIsNone(re.search(r'(?<![A-Za-z])[A-Z]:[/\\]{1,2}[A-Za-z]', text), f)
            for m in re.finditer(r'windll|WinDLL|msvcrt|winreg|peak_wset|creationflags', text): self.assertRegex(text[:m.start()], r"win32|os\.name|platform", f'{f}: {m.group()} without asking for the system')
        self.assertEqual(load_settings()['data_folder'], '/mnt/nvme/hunter')

    def test_setup_picks_pytorch_by_driver(self):
        self.assertEqual(setup_linux.choose(595), ('torch==2.15.0', 'cu132')); self.assertEqual(setup_linux.choose(580)[1], 'cu132'); self.assertEqual(setup_linux.choose(575)[1], 'cu128'); self.assertRaises(SystemExit, setup_linux.choose, 560)
        with unittest.mock.patch.object(setup_linux.sys, 'platform', 'win32'): self.assertRaises(SystemExit, setup_linux.main)


if __name__ == '__main__': unittest.main()
