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
from reconstruction_ai.large.prepare import Prepare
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

    def test_exact_position_errors(self):
        """The imitation switches itself off, both plates get their own errors, and the holes stay at the planned positions."""
        s = load_settings(**GLUE); self.assertEqual((positions.method(s), s['position_errors']['exact_mm'], s['C']['between_two_plates']['position_mm']), ('exact', .1, .2)); fx = examples.Effects(s, self.P.unit); w = torch.tensor([self.number('t3')], device='cuda'); o = torch.arange(280, device='cuda'); g = lambda: torch.Generator('cuda').manual_seed(0); x = fx.draw(self.P, w, g()); p, q = x['new']['position'], x['old']['position']
        self.assertLessEqual(float(torch.stack([p, q]).abs().max()), .1); self.assertGreater(float(torch.stack([p, q]).abs().max()), .08); self.assertGreater(float((p-q).abs().min()), 0); got, old = self.P.signals(w, 0*o, o, x), self.P.signals(w, 0*o, o, dict(x, exact=False)); self.assertTrue(torch.equal(got[1], old[1])); [self.assertGreater(float((a-b).norm()/b.norm()), 1e-3) for a, b in ((got[0], old[0]), (got[2], old[2]))]
        self.assertFalse(fx.draw(self.P, w, g(), stress=True)['exact']); same = examples.Effects(load_settings(**{**GLUE, 'healthy_scan.mode': 'same plate'}), self.P.unit).draw(self.P, w, g()); self.assertIs(same['new']['position'], same['old']['position']); self.assertRaises(SystemExit, positions.method, {'position_errors': {'method': 'other'}}); self.assertRaises(SystemExit, positions.method, {'position_errors': {'method': 'exact', 'exact_mm': .1, 'check_mm': .25}})

    def test_moves_follow_the_written_formula(self):
        """An independent, slow calculation with Bessel functions in double precision, for P1 and P2 (simulated senders) and moves of the receiver."""
        from scipy.special import jv
        z = np.load(glue.TABLES/'move.npz'); E = positions.Exact('cpu'); rng = np.random.default_rng(0); n = np.arange(-5, 6)
        for k in (0, 5, 9, 13):
            a, b = (int(z[q][k][1:])-1 for q in ('transmitter', 'receiver')); d = rng.uniform(-.2, .2, 2); r, t = np.hypot(*d)*1e-3, np.arctan2(d[1], d[0]); got = E.moved_receiver(torch.tensor([positions.PAIRS.index((a, b))]), torch.tensor([d], dtype=torch.float32))[0].numpy()
            for m, (name, sign) in enumerate((('S0', -1), ('A0', 1))): X = z[name][:, :, k]; w = z['wavenumber'][:, m]; f = lambda r: (jv(n[None], w[:, None]*r)*np.exp(1j*n*t)*X).sum(1); want = sign*(f(r)-f(0.))*z['receive'][m]; self.assertLess(np.linalg.norm(got[m]-want)/np.linalg.norm(want), 1e-5)

    def test_slopes_are_small_moves(self):
        E = positions.Exact('cpu'); i = torch.arange(56); s = E.slopes(i)
        for k in (0, 1): d = torch.zeros(56, 2); d[:, k] = .002; y = E.moved_receiver(i, d)/.002; self.assertLess(float((s[:, k]-y).norm()/y.norm()), 5e-3)

    def test_position_checks_change_only_the_positions(self):
        """No errors and errors up to 0.2 mm: the same scans, the same glue, only other positions; never in training or in a decision."""
        s = self.s; fx = examples.Effects(s, self.P.unit); v = self.number('v0'); saved = glue.read_fixed(self.f)['plates']['main:v0']; x = {c: examples.fixed_scan(self.P, v, fx, c)[3] for c in ('normal', examples.PLANNED, examples.LARGER)}; n = x['normal']
        for name, plate in (('tested_mm', 'new'), ('healthy_mm', 'old')): torch.testing.assert_close(n[plate]['position'][0].cpu(), torch.tensor(saved[name])); torch.testing.assert_close(x[examples.LARGER][plate]['position'], 2*n[plate]['position']); self.assertEqual(float(x[examples.PLANNED][plate]['position'].abs().max()), 0.)
        for c in examples.position_checks(s): self.assertTrue(torch.equal(x[c]['glue'][0], n['glue'][0])); self.assertTrue(torch.equal(x[c]['new']['gain'], n['new']['gain'])); self.assertNotIn(c, (*examples.CASES, *examples.HEALTHY_CASES, examples.STRESS))
        self.assertEqual(examples.position_checks(load_settings(**{**GLUE, 'glue.on': False})), ()); bad = load_settings(**{**GLUE, 'position_errors.exact_mm': .12}); self.assertRaisesRegex(SystemExit, 'never change', glue.choose_fixed, self.f, self.S.plates, bad)
        with tempfile.TemporaryDirectory() as t:                                # a file of the time before position errors: the thicknesses stay, the errors are added
            old = {k: ({n: {q: r[q] for q in ('tested', 'healthy')} for n, r in v.items()} if isinstance(v, dict) else v) for k, v in glue.read_fixed(self.f).items() if k != 'position_mm'}; core.save_json(Path(t)/glue.FILE, old); self.assertEqual(glue.choose_fixed(t, self.S.plates, s), glue.read_fixed(self.f))

    def test_the_ai_never_gets_the_true_positions(self):
        """Same recordings, other true positions in the notes: the inputs of the AI don't change. Arrival times and context belong to the planned positions."""
        s = load_settings(**GLUE); prep = Prepare(fit.fit_scale(self.P, s), s, False); B = examples.Batches(self.P, prep, s); seen = []; real = prep.__class__.__call__
        def spy(self_, *a, **k): seen.append((a, k)); return real(self_, *a, **k)
        with unittest.mock.patch.object(prep.__class__, '__call__', spy): obs, _ = B(np.random.default_rng(0), torch.Generator('cuda').manual_seed(0))
        (raw, base, option, mask, group, phase, has, start), k = seen[0]; self.assertIsNone(k.get('places')); x = B.last['x']; self.assertTrue(x['exact']); hidden = torch.cat([x[q]['position'].flatten() for q in ('new', 'old')])
        for v in (group, phase, start[0], start[1], obs['context'], obs['echo_samples']): self.assertFalse(bool(torch.isin(hidden, v.float()).any()))
        torch.testing.assert_close(obs['context'], prep.ctx[has.long()[:, None], option]*mask[..., None]); late, e = B.last['late'], B.last['slower']; torch.testing.assert_close(obs['echo_samples'], prep.echoes(option, group, e, late)*mask[..., None, None])

    def test_ready_names_what_is_wrong(self):
        s = load_settings(**{'data_folder': str(self.root), 'expected_plates': dict(train=8, validation=2, test=1)}); R = ready.Report(); at = core.places(s)
        with unittest.mock.patch('builtins.print'), unittest.mock.patch.object(ready, 'against_tool'): P = ready.look(store.plate_files(at['plates'])); ready.plates(R, s, P, at['plates']); ready.data(R, s, P, at); self.assertEqual([r for r in R.rows if r['ok'] is False], []); self.assertEqual(R.facts['near_the_real_test_plates']['training_plates_left_out'], self.told['near_the_real_test_plates']['training_plates_left_out']); s['expected_plates']['train'] = 9; at['parts'] = self.root/'nowhere'; R = ready.Report(); ready.plates(R, s, P, at['plates']); ready.data(R, s, P, at)
        self.assertEqual({r['what'] for r in R.rows if r['ok'] is False}, {'plates', 'glue parts'})


class Correction(unittest.TestCase):
    def test_correction_with_calculated_signals(self):
        """Clean signals of the simulated healthy plate with known moves: "off" leaves the positions alone, measured ones are used as they are, and the estimate from the signals finds them. Two scans at once."""
        from reconstruction_ai.large import calculated
        from reconstruction_ai.large.sensors import XY, Sensors
        H, C = calculated.world(); o = torch.arange(280, device='cuda')[None].expand(2, -1); move = torch.tensor(np.random.default_rng(0).uniform(-.1, .1, (2, 8, 2)), dtype=torch.float32, device='cuda'); make = lambda how: calculated.corrector(load_settings(**{'other_plate.position': how}), 'cuda'); held = S = make('off'); one = torch.ones(2, 280, dtype=torch.bool, device='cuda'); v = store.wave_speeds(); g, p = (torch.tensor(v[k], dtype=torch.float32, device='cuda').expand(2, -1, -1) for k in ('group', 'phase')); a, b = S.tx, S.rx
        base = H[:, :core.T].expand(2, -1, -1); k = torch.cat([move[:, a], move[:, b]], 2); raw = base+torch.einsum('sok,okt->sot', k, C[:, :4, :core.T]); own = torch.arange(2, device='cuda').repeat_interleave(280); xy = XY.to('cuda')[None]; size = float((raw-base).norm())
        left = lambda S, line: float((raw.flatten(0, 1)-S(raw.flatten(0, 1), base.flatten(0, 1), o.flatten(), own, line, g, p)).norm())/size; off = S.estimate(raw, base, o, one, g, p); self.assertLess(float(off['place'].abs().max()), 1e-3)
        told = S.estimate(raw, base, o, one, g, p, None, [xy+move, xy.expand(2, -1, -1)]); torch.testing.assert_close(told['place'].reshape(2, 8, 2), move, atol=1e-3, rtol=0); self.assertLess(left(S, told), .15)
        S = make('signals'); found = S.estimate(raw, base, o, one, g, p); self.assertLess(float((found['place'].reshape(2, 8, 2)-move).square().mean().sqrt()), .01); self.assertLess(left(S, found), .2); self.assertGreater(left(held, off), .5); self.assertNotIn('glue', off); self.assertIn('glue', told); self.assertIs(type(calculated.corrector(load_settings(**{'glue.on': False}), 'cuda')), Sensors)


class Unseen(unittest.TestCase):
    def test_plates_with_unseen_sizes(self):
        """Converted from their own folder with parts from a folder the user names; the final test needs all of them."""
        from reconstruction_ai.large import __main__ as M
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as t2:
            t, t2 = Path(t), Path(t2); h = world(t, PLATES[:9]); world(t2, [(f'u{i}', 'test', [[250, 200+10*i, [25, 35][i], 1.]]) for i in range(2)]); (t/'TRAXIS-extras/shared').mkdir(); h = h.rename(t/'TRAXIS-extras/shared'/h.name); new, parts = t/load_settings()['unseen_sizes']['folder'], t/'any name'; new.mkdir(parents=True); parts.mkdir()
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

    def test_every_name_exists(self):
        """A missing import only shows when the line runs, perhaps after days of training. So every global name in every function is looked up here."""
        import builtins, dis, importlib, types
        def names(code): return {i.argval for i in dis.get_instructions(code) if i.opname in ('LOAD_GLOBAL', 'LOAD_NAME')} | set().union(*(names(c) for c in code.co_consts if isinstance(c, types.CodeType)))
        for f in core.HERE.glob('*.py'):
            if f.stem in ('__init__', 'glue_tool'): continue
            m = importlib.import_module(f'reconstruction_ai.large.{f.stem}'); code = compile(f.read_text(encoding='utf-8'), str(f), 'exec'); inside = set().union(*(names(c) for c in code.co_consts if isinstance(c, types.CodeType) and not c.co_name.startswith('<') and c.co_name not in vars(m) or isinstance(c, types.CodeType) and callable(vars(m).get(c.co_name)) and not isinstance(vars(m).get(c.co_name), type)))
            for t in vars(m).values():
                if isinstance(t, type) and t.__module__ == m.__name__: inside |= set().union(*(names(v.__code__) for v in vars(t).values() if isinstance(v, types.FunctionType)))
            self.assertEqual({n for n in inside if not hasattr(m, n) and not hasattr(builtins, n)}, set(), f.name)

    def test_setup_picks_pytorch_by_driver(self):
        self.assertEqual(setup_linux.choose(595), ('torch==2.15.0', 'cu132')); self.assertEqual(setup_linux.choose(580)[1], 'cu132'); self.assertEqual(setup_linux.choose(575)[1], 'cu128'); self.assertRaises(SystemExit, setup_linux.choose, 560)
        with unittest.mock.patch.object(setup_linux.sys, 'platform', 'win32'): self.assertRaises(SystemExit, setup_linux.main)


if __name__ == '__main__': unittest.main()
