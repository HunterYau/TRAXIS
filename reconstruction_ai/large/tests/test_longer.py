"""The comparison up to 70 recordings.  python -B -m unittest reconstruction_ai.large.tests.test_longer"""
import contextlib
import csv
import json
from pathlib import Path
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from reconstruction_ai.large import adaptive, longer as L, store
from reconstruction_ai.large.tests import test_adaptive_again as again
from reconstruction_ai.large.tests.test_large import Free


def rows(n=dict(zip(L.STYLE, (70, 30, 30, 70, 70))), start=dict(zip(L.STYLE, (20, 12, 14, 9, 4))), plates=8, draws=2):
    """Made-up scans: a method finds everything from recording `start` on; plate 0 has two holes, and its second one is never found."""
    out = []
    for m, k in n.items():
        for p in range(plates):
            for d in range(draws):
                D = [[100, 100, 30, 1.5]]+[[300, 300, 30, 1.5]]*(p == 0); at = start[m]+d; steps = [dict(each=[[1., 1., .1] if i >= at else None]+[None]*(p == 0), false=int(i < 2), met=False) for i in range(k)]; out.append(dict(plate=f'p{p}', method=m, repeat=d, score=[float(i >= at) for i in range(k)], steps=steps, defects=D, recordings=list(range(k))))
    return out


class Numbers(unittest.TestCase):
    def test_time_limit(self): self.assertEqual(L.LIMIT, .8); self.assertTrue(L.fits(.1, 25., 80, .1)); self.assertFalse(L.fits(.1, 25., 80, .11))

    def test_averages(self):
        X, T = L.tidy(rows()); n, holes, C, D = L.curves(X, T, 'found', 'all plates', 200); self.assertEqual((n, holes), (8, 9)); y = C[L.AI][0]; self.assertEqual(y[3], 0); self.assertAlmostEqual(y[4], 100*8*.5/9); self.assertAlmostEqual(y[5], 100*8/9); self.assertTrue(np.isnan(C['old fixed list'][0][30:]).all() and np.isfinite(C['old fixed list'][0][:30]).all())          # 2 draws: from 4 and from 5 on; holes count, not plates
        _, _, C, _ = L.curves(X, T, 'score', 'all plates', 200); self.assertAlmostEqual(C[L.AI][0][4], .5); _, _, C, _ = L.curves(X, T, 'good', 'all plates', 200); self.assertAlmostEqual(C[L.AI][0][10], 100*7/8); _, _, C, _ = L.curves(X, T, 'false', 'all plates', 200); self.assertEqual(list(C[L.AI][0][:3]), [100, 100, 0]); self.assertEqual(L.curves(X, T, 'score', 'two-hole plates', 50)[:2], (1, 2))
        with self.assertRaises(ValueError): L.tidy(rows()[:-1])

    def test_how_the_lead_reads(self):
        y = np.array([-1, -1, -1, 2, 5, 3, 1, .5, -.1, -.1, .2, np.nan]); lo = y-1.5; r = L.reading((y, lo, y+1.5)); self.assertEqual((r['until'], r['largest_at'], r['largest'], r['proven_at'], r['not_proven_from'], r['overtaken']), (11, 5, 5., [4, 5, 6], 7, [[1, 3]])); self.assertEqual(r['behind_beyond_chance_at'], [])
        self.assertIsNone(L.reading((np.ones(5), np.ones(5)*.5, np.ones(5)*2))['not_proven_from']); r = L.reading((np.zeros(5), -np.ones(5), np.ones(5))); self.assertEqual((r['proven_at'], r['not_proven_from'], r['overtaken']), ([], 1, []))

    def test_all_files(self):
        with tempfile.TemporaryDirectory() as t:
            L.make(rows(), t, 100); t = Path(t)
            for g in L.PLATES.values(): self.assertEqual({f.name for f in (t/g).iterdir()}, {f'{n}.{e}' for n in (*L.GRAPHS, 'main', 'lead_of_the_adaptive_AI') for e in ('png', 'pdf')})
            z = list(csv.DictReader((t/'all_numbers.csv').open())); self.assertEqual(len(z), 3*4*(3*70+2*30)); self.assertEqual({r['practised'] for r in z if int(r['recordings']) > 30}, {'False'}); self.assertEqual(len(list(csv.DictReader((t/'lead_of_the_adaptive_AI.csv').open()))), 3*4*(2*70+2*30))


    def test_rule_for_the_combined_version(self):
        f = lambda a, b: [dict(plate=f'p{p}', score=[v]*30+[0.]*40) for p, v in ((0, a), (0, b), (1, .788), (1, .788))]; self.assertEqual(L.NEEDED, .788); self.assertEqual(L.decide(f(.788, .788))['chosen'], 'combined'); z = L.decide(f(.78, .79)); self.assertEqual((z['chosen'], z['plates'], z['draws']), ('seed 0', 2, 2)); self.assertAlmostEqual(z['score'], .7865)          # only the first 30 count

    def test_graphs_with_the_combined_version(self):
        with tempfile.TemporaryDirectory() as t, unittest.mock.patch.dict(L.STYLE):
            L.with_combined(); L.make(rows(dict(zip(L.STYLE, (70, 70, 70, 70, 70, 70))), dict(zip(L.STYLE, (20, 12, 14, 9, 4, 3)))), t, 50); self.assertTrue((Path(t)/'all_plates/lead_of_the_combined_adaptive_AI.png').exists()); z = json.loads((Path(t)/'how_the_lead_reads.json').read_text()); self.assertNotIn(L.TOGETHER, z['all plates']['score']); self.assertEqual(set(z['all plates, combined']['score']), set(L.STYLE)-{L.AI, L.TOGETHER})


@unittest.skipUnless(torch.cuda.is_available(), 'needs the GPU')
class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls): again.Whole.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls): cls.quiet.stop(); cls.t.cleanup()

    def test_lists_grow_as_they_were_made_and_scans_start_the_same(self):
        S = store.Store(self.f/'ai'); parts = dict(adaptive_training=[4, 5, 6, 7], adaptive_checking=[8, 9]); opened = []
        def pool(u, part, final=False): opened.append(part); return store.Pool(S, parts[part], len(parts[part]))
        s = json.loads(json.dumps(self.link.settings)); s['adaptive'] = dict(self.s['adaptive'], passes=1); W, out = self.f/'work', self.f/'out'; out.mkdir(exist_ok=True); up = lambda folder, case, n: adaptive.Setup(self.f/'ai', [self.model], dict(s, adaptive=dict(s['adaptive'], conditions=case, measurements=n)), W/folder, Free(), out)
        with unittest.mock.patch.object(adaptive.Setup, 'pool', pool):
            for folder, case, n in (('adaptive', 'normal', 5), ('adaptive_real_life', 'real life', 5), ('once_normal', 'normal', 8), ('once', 'real life', 8)): adaptive.prepare(up(folder, case, n), tries=1, plates=4)
            u = up('adaptive_real_life', 'real life', 5); adaptive.labels(u); adaptive.train(u, 'selector', 0, 1); opened.clear(); go = lambda to: L.main(to, self.f/'ai', W, settings=s, model=self.model, draws=2, results=out)
            with unittest.mock.patch('reconstruction_ai.large.core.Guard', lambda *a: contextlib.nullcontext(Free())):
                r = go(8); lists = json.loads((out/'adaptive_real_life/up_to_70/lists.json').read_text()); once = [json.loads((W/f/'tables.json').read_text())['fixed_list'] for f in ('once_normal', 'once')]; self.assertEqual([lists['old'], lists['new']], once); self.assertEqual(lists['length'], 8)          # continued = made in one go
                self.assertEqual(set(opened), {'adaptive_training', 'adaptive_checking'}); self.assertEqual({(q['method'], q['repeat'], len(q['score'])) for q in r}, {(m, d, 8) for m in L.STYLE for d in range(2)})
                short = adaptive.compare(up('adaptive_real_life', 'real life', 5), 'adaptive_checking', draws=2, modes=('all',)); z = {(q['plate'], q['method'], q['repeat']): q['recordings'] for q in json.loads((out/'adaptive_checking_scans.json').read_text())['senders']['all']}; name = {'old fixed list': 'fixed list', 'new fixed list': 'second fixed list'}; [self.assertEqual(q['recordings'][:5], z[q['plate'], name.get(q['method'], q['method']), q['repeat']]) for q in r]; self.assertEqual(short['plates'], 2)
                import shutil; shutil.rmtree(W/'adaptive_real_life/up_to_70')
                with unittest.mock.patch.object(L, 'longer_list', side_effect=L.NoTime('no time')): r = go(8)          # the lists stay as they were
                n = {q['method']: len(q['score']) for q in r}; self.assertEqual((n['old fixed list'], n['new fixed list'], n[L.AI]), (5, 5, 8))


if __name__ == '__main__': unittest.main()
