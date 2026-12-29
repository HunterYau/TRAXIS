"""The analysis of the adaptive AI.  python -B -m unittest reconstruction_ai.large.tests.test_investigate"""
import contextlib
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import torch

from reconstruction_ai.large import adaptive, investigate as I, store
from reconstruction_ai.large.core import CFG, OPT
from reconstruction_ai.large.score import Judge
from reconstruction_ai.large.tests import test_adaptive_again as again
from reconstruction_ai.large.tests.test_large import Free

D = [[150., 150., 40., 1.], [350., 350., 40., 1.5]]


def maps(blobs):
    """A perfect map of these holes: [x, y, width, depth, probability]."""
    n = CFG['map_size']; c = (np.arange(n)+.5)*I.CELL; X, Y = np.meshgrid(c, c); p, d = np.zeros((n, n)), np.zeros((n, n))
    for x, y, w, z, q in blobs: m = np.hypot(X-x, Y-y) <= w/2; p[m] = q; d[m] = z
    return dict(probability=p, depth=d, loss=p*d, variance=np.zeros((n, n)))


def step(found=(1, 1), peak=(.9, .9), merged=(0, 0), near=(None, None), false=0, own=None, score=.5):
    return dict(own=own or dict(found=[[1., 1., 20., 1.]], unsure=50., elsewhere=0., change=1.), score=score, each=[[1., 1., .1] if f else None for f in found], false=false, holes=[dict(found=bool(f), peak=p, merged=bool(m), nearest_false=n) for f, p, m, n in zip(found, peak, merged, near)])


class Parts(unittest.TestCase):
    def test_look(self):
        J = Judge(np.array(D)); a = I.look(maps([[*D[0], .9], [*D[1], .9]]), J, None); self.assertEqual([h['found'] for h in a['holes']], [True, True]); self.assertEqual((a['false'], len(a['own']['found']), a['own']['change']), (0, 2, None)); self.assertGreater(a['score'], .85); self.assertEqual(a['own']['unsure'], a['own']['unsure'])
        one = maps([[*D[0], .9], [350, 350, 40, 1.5, .3], [350, 270, 30, 1., .8]]); b = I.look(one, J, maps([[*D[0], .9]])['probability']); h = b['holes'][1]; self.assertFalse(h['found']); self.assertAlmostEqual(h['peak'], .3); self.assertAlmostEqual(h['nearest_false'], 80, delta=3); self.assertEqual(b['false'], 1); self.assertGreater(b['own']['change'], 0); self.assertAlmostEqual(b['own']['elsewhere'], .3)
        near = np.array([[200., 200., 40., 1.], [245., 200., 40., 1.]]); c = I.look(maps([[222, 200, 90, 1., .9]]), Judge(near), None); self.assertEqual(sum(h['found'] for h in c['holes']), 1); self.assertTrue([h for h in c['holes'] if not h['found']][0]['merged'])

    def test_why_missing(self):
        w = lambda *S: I.why_missing(list(S), len(S), 1); f = dict(found=(1, 0)); self.assertIsNone(w(step())); self.assertEqual(w(step(**f, peak=(.9, .05))), 'never seen'); self.assertEqual(w(step(**f, peak=(.9, .3)), step(**f, peak=(.9, .05))), 'seen too weakly'); self.assertEqual(w(step(), step(**f)), 'found before, lost again'); self.assertEqual(w(step(**f, near=(None, 40.), false=1)), 'wrong position'); self.assertEqual(w(step(**f, near=(None, 90.), false=1, peak=(.9, .01))), 'never seen'); self.assertEqual(w(step(**f, merged=(0, 1))), 'merged with the other hole')

    def test_distance_to_a_path(self):
        o = next(i for i in range(OPT.n) if OPT.tx[i] == 0 and OPT.rx[i] == 2); self.assertAlmostEqual(I.distance(o, [250, 100]), 60, places=6); self.assertAlmostEqual(I.distance(o, [490, 40]), 30, places=6)          # (40, 40) to (460, 40)

    def test_stopping(self):
        own = lambda x, c, n=1, u=50.: dict(found=[[x+200*i, 1., 20., 1.] for i in range(n)], unsure=u, elsewhere=.01, change=c); S = [step(own=o) for o in (own(0, None, 0), own(0, 500), own(0, 100), own(1, 10), own(2, 10), own(3, 10), own(4, 10, 2))]; s = I.signals(S); self.assertEqual(I.stops(s, dict(change=20)), 6); self.assertEqual(I.stops(s, dict(moves=3.)), 5); self.assertEqual(I.stops(s, dict(moves=1.)), 7)          # recording 1 had no hole yet, so the holes are steady from 5 on; never: the last recording
        self.assertTrue(np.isinf(s['change'][:3]).all()); self.assertTrue(np.isinf(I.signals([step(own=own(0, 1., 0))]*8)['change']).all())          # no hole found: go on

    def test_stopping_is_chosen_on_other_plates(self):
        rows = []
        for m in I.REAL:
            for p in range(12):
                late = 6 if p % 3 else 15; own = lambda k: dict(found=[[0., 0., 20., 1.]] if k >= late else [], unsure=50., elsewhere=0., change=5. if k > late else 900.); rows.append(dict(plate=f'p{p:02d}', method=m, draw=0, defects=[D[0]], recordings=list(range(30)), tests=[], steps=[step(found=(k >= late,), peak=(.9,), merged=(0,), near=(None,), own=own(k), score=float(k >= late)) for k in range(30)]))
        s = I.stopping(rows); o = s['rules']['map steady']['methods'][I.AI]; self.assertAlmostEqual(o['recordings'], np.mean([late+4 for late in [15, 6, 6]*4])); self.assertEqual((o['missed_percent'], o['false_per_100'], o['wrong_holes_per_100_scans_minus_always_20'][0]), (0, 0, 0)); self.assertGreater(o['same_number_for_all_plates']['missed_percent'], 20); self.assertLess(o['wrong_holes_per_100_scans_minus_same_number'][0], -20); self.assertEqual(s['fixed'][I.AI][10]['missed_percent'], 100/3)


    def test_the_whole_report(self):
        """All kinds of rows at once, as the real run gives them. Repaired on 2026-12-28: rows of 'all recordings' have no list of tested options, which stopped the report after the measurements."""
        rows = []; one = lambda m, p, late, d, n=30: dict(plate=f'p{p}', method=m, draw=d, defects=D[:1+p % 2], recordings=list(range(n)), tests=[], steps=[step(found=[k >= late+3*j for j in range(1+p % 2)], peak=[.9]*(1+p % 2), merged=[0]*(1+p % 2), near=[None]*(1+p % 2), own=dict(found=[[1., 1., 20., 1.]], unsure=50., elsewhere=0., change=900. if k < late+5 else 5.), score=float(k >= late)) for k in range(n)])
        for p in range(8):
            for d in range(2): rows += [one(m, p, 4+j, d) for j, m in enumerate((*I.REAL, 'cheater', 'cheater without the noise'))]+[{k: v for k, v in one('all recordings', p, 0, d, 1).items() if k != 'tests'}]
            rows.append(dict(one('adaptive AI, all options tested', p, 7, 0), tests=[dict(best=.5, taken=.2, average=.1, better=.25, best_option=1)]*30))
        with tempfile.TemporaryDirectory() as t: I.report(rows, Path(t)); self.assertEqual({q.name for q in Path(t).iterdir()}, {*(f'{n}.{e}' for n in ('limit', 'stopping') for e in ('json', 'csv', 'png', 'pdf')), 'two_holes.json'}); z = json.loads((Path(t)/'limit.json').read_text())
        self.assertEqual((z['all']['plates'], z['two holes']['plates'], z['one step ahead']['taken'][0]), (8, 4, .2)); self.assertAlmostEqual(z['one hole']['score']['methods'][I.AI][0][7], 1.); self.assertAlmostEqual(z['one hole']['score']['average_over_30'][I.AI][0], 23/30, places=5)


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls): again.Whole.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def test_everything(self):
        S = store.Store(self.f/'ai'); opened = []
        def pool(u, part, final=False): opened.append(part); return store.Pool(S, [4, 5, 6, 7], 4)
        s = json.loads(json.dumps(self.link.settings)); s['adaptive'] = dict(self.s['adaptive'], passes=1); W, out = self.f/'work', self.f/'out'; out.mkdir(exist_ok=True); up = lambda folder, case: adaptive.Setup(self.f/'ai', [self.model], dict(s, adaptive=dict(s['adaptive'], conditions=case, measurements=6)), W/folder, Free(), out)
        with unittest.mock.patch.object(adaptive.Setup, 'pool', pool):
            for folder, case in (('adaptive', 'normal'), ('adaptive_real_life', 'real life')): adaptive.prepare(up(folder, case), tries=1, plates=2)
            u = up('adaptive_real_life', 'real life'); adaptive.labels(u); [adaptive.train(u, adaptive.name_of(k), k, 1) for k in (0, 1)]; chose = json.loads(u.tables.read_text())['plates']; opened.clear()
            with unittest.mock.patch('reconstruction_ai.large.core.Guard', lambda *a: contextlib.nullcontext(Free())), unittest.mock.patch.object(I, 'STEPS', 6), unittest.mock.patch.object(I, 'report') as rep: rows = I.main(self.f/'ai', W, settings=s, model=self.model, results=out, plates=2, draws=2, cheats=2, seeds=(0, 1))
        self.assertEqual(set(opened), {'adaptive_training'}); self.assertFalse(set(chose) & {r['plate'] for r in rows}); rep.assert_called_once(); by = lambda m, d=0: sorted([r for r in rows if r['method'] == m and r['draw'] == d], key=lambda r: r['plate'])
        self.assertEqual({r['method'] for r in rows}, {*I.REAL, 'cheater', 'cheater without the noise', 'all recordings', 'adaptive AI, all options tested'}); self.assertTrue(all(len(r['steps']) == 6 for r in rows if r['method'] != 'all recordings'))
        self.assertEqual([r['recordings'] for r in by('cheater without the noise')], [r['recordings'] for r in by('cheater', 1)]); w = by('adaptive AI, all options tested'); self.assertEqual([r['recordings'] for r in w], [r['recordings'] for r in by(I.AI)]); self.assertTrue(all(t['best'] >= t['taken'] for r in w for t in r['tests'])); self.assertEqual([r['tests'][0]['best_option'] for r in w], [r['recordings'][0] for r in by('cheater')])          # same scan, so the best first recording is the cheater's first


if __name__ == '__main__': unittest.main()
