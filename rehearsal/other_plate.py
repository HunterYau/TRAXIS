"""Healthy scan of ANOTHER plate: how well does the per-sensor correction work? Finished models only, nothing is trained.

  python -B -m rehearsal.other_plate left [pilot|unseen|artificial]     what is left after subtracting: all differences, each one alone, all but one, the stress test, positions measured by hand
  python -B -m rehearsal.other_plate needed [ai|ideal|size|now]             how small must the leftover be to find a hole?
  python -B -m rehearsal.other_plate warning                            how often does "too much is left" warn, rightly and wrongly?
  python -B -m rehearsal.other_plate maps                               maps of two finished models that were trained for the SAME plate (artificial plates): a first impression only

The differences between the plates are those of settings.json, C: all_real_plates (shared, so they cancel), between_two_plates, stress_test. Position errors are imitated by time shifts of the direct wave, the
echo and the later waves. Other thicknesses and metals are NOT included. The correction was tuned on the plates "pilot"; "unseen" are 27 other simulated plates, copied from the simulator's sample."""
from functools import partial
import json
import math
import sys

import numpy as np
import torch

from reconstruction_ai.large.core import FREQ, Guard, KHZ, OPT, RESULTS, RX, TX, WHERE, load_settings, read_json, save_json, seed_of
from reconstruction_ai.large.examples import STRESS, SYM, Effects, fixed_scan
from reconstruction_ai.large.fit import fit_left, load_model
from reconstruction_ai.large.prepare import LineUp, Prepare, draw_maps
from reconstruction_ai.large.score import Judge, holes, judge, show_holes
from reconstruction_ai.large.sensors import Sensors
from reconstruction_ai.large.store import Pool, Store

from .common import main

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts

E = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/'; MODELS = {'trained with groups A-E, 3000 steps': E+'stability/long_all.pt', 'rehearsal, about 25 minutes of training, without group C': E+'link-check/best_arrivals_new_format.pt'}
NAMES = dict(position='position', stretch='time stretch', gain='strength', delay='delay', curve='frequency curves'); KEYS = (*NAMES, 'fade'); NO_BITS = {'C.all_real_plates.scope_bits': 0}; PERFECT = {**NO_BITS, 'every_example.noise': 0., 'every_example.sensor_drift_sd': 0., 'C.different_between_scans.sensor_drift': 0.}
SETS = dict(pilot=('pilot', 10, 3), unseen=('first500-sample', 27, 1), artificial=('made-up-nine-shapes', 20, 1)); ASKED = ((20, .75), (30, 1.5), (40, 2.)); d0 = 'cuda'


def pool(name, n, want=lambda d: len(d) > 0):
    S = Store(E+'test-datasets/'+name); q = [i for i, p in enumerate(S.plates) if len(p['options']) == 280 and want(p['defects'])][:n]; return Pool(S, q, len(q)) if q else []


def shape(d): return round(float(d[2]), 1), round(float(d[3]), 2)


class Scan:
    """One scan of plate i against the healthy scan of another plate, with only the differences `only`: noisy recordings for the estimate, clean ones for measuring."""

    def __init__(self, P, i, draw, c, only=KEYS, stress=False, measured=None, **more):
        s = load_settings(**{**NO_BITS, **more}); self.fx = Effects(s, P.unit); clean = Effects(load_settings(**{**PERFECT, **more}), P.unit); o = torch.arange(280, device=d0); w = 0*o+i; got = []
        for fx, defect in ((self.fx, 1), (clean, 0), (clean, 1)):
            gen = torch.Generator(d0).manual_seed(seed_of('other plate', P.ids[i], draw)); x = fx.draw(P, w[:1], gen, torch.ones(1, dtype=torch.bool, device=d0), True, stress)
            for q in KEYS:
                if q not in only: x['old'] = dict(x['old'], **{q: x['new'][q]})
            x['slower'] = (1+x['new']['stretch'])*(1+x['warmer'])/(1+x['old']['stretch'])-1; H, D, before = P.signals(w[:1], 0*o, o, x); got.append(fx.record(H, D*defect, before, o, 0*o, x, gen))
        self.x = x; self.q = q = torch.tensor(np.random.default_rng(seed_of('other plate order', P.ids[i], draw)).permutation(280)[:c], device=d0); self.raw, self.base = (v[q] for v in got[0]); self.h, self.b = (v[q] for v in got[1]); self.D = got[2][0][q]-self.h; self.noise = self.raw-self.h-self.D; self.u = P.unit[self.fx.freq[q]][:, None]
        k = 1+x['old']['stretch'][:, None, None]; self.group, self.phase = P.group[i:i+1]/k, P.phase[i:i+1]/k; self.places = None; self.own = 0*q; self.se = Sensors(s, d0); self.one = torch.ones(1, c, dtype=torch.bool, device=d0); self.line_up = LineUp(s['lining_up'])
        if measured is not None: g = torch.Generator(d0).manual_seed(seed_of('ruler', P.ids[i], draw)); xy = torch.tensor(OPT.sensors, dtype=torch.float32, device=d0)[None]; self.places = [xy+x[z]['position']+measured*torch.randn(1, 8, 2, device=d0, generator=g) for z in ('new', 'old')]

    def right(self):
        """The true numbers: what is left with them can't be repaired by better estimates."""
        a, b = self.x['new'], self.x['old']; g = (a['gain']/b['gain']).log()[0]; c = (a['curve']-b['curve'])[0]; m = (c[:, :-1]+c[:, 1:])/2; at = torch.stack([m[:, 0], c[:, 1], m[:, 1], c[:, 2], m[:, 2]], 1); late = self.x['late']*1e6
        return dict(slower=self.x['slower'], late=self.x['late'], fade=a['fade']-b['fade'], strength=torch.cat([0*late, g[:, 0], g[:, 1], at[:8, :, 0].flatten(), at[8, :, 0]])[None], delay=torch.cat([late, (a['delay']-b['delay'])[0]*1e6, at[:8, :, 1].flatten()*1e6, at[8, :, 1]*1e6])[None], place=(a['position']-b['position']).flatten(1))

    def estimate(self): return self.se.estimate(self.raw[None], self.base[None], self.q[None], self.one, self.group, self.phase, None, self.places)

    def left(self, line): return self.h-self.se(self.h, self.b, self.q, self.own, line, self.group, self.phase)

    def before(self): r = self.group/self.phase; f = self.fx.freq[self.q]; e, l = self.line_up.estimate(self.raw[None], self.base[None], f[None], self.one, r); n = len(f); return self.h-self.line_up(self.h, self.b, f, e.expand(n), l.expand(n), r[0][:, f])


def left(which=''):
    names = [which] if which else list(SETS); file = RESULTS/'other_plate_left.json'; out = read_json(file) if file.exists() and which else {}
    if 'ranges' not in out: out = dict(about=__doc__, columns='against the defect signal: before (whole scan lined up), after (with the correction per PZT), after_worst_tenth, with_right_numbers (true numbers instead of estimates). kept: share of the defect signal that survives', plates={})
    out['ranges'] = {k: load_settings()['C'][k] for k in ('between_two_plates', 'stress_test')}
    with Guard(load_settings(), 'healthy scan of another plate') as g:
        for key in names:
            name, n, draws = SETS[key]; P = pool(name, n); rows = []; real = tuple(NAMES)
            cases = [('all differences', dict(c=c)) for c in (3, 10, 35)]+[('no difference between the plates', dict(only=()))]+[(f'only {t}', dict(only=(k,))) for k, t in NAMES.items()]+[(f'all but {t}', dict(only=tuple(q for q in real if q != k))) for k, t in NAMES.items()]+[('all, positions measured by hand', dict(measured=.05)), ('all, twice as large', {f'C.between_two_plates.{k}': 2*v for k, v in out['ranges']['between_two_plates'].items() if isinstance(v, float)})]+[('stress test', dict(c=c, stress=True)) for c in (10, 35)]
            for title, k in cases:
                k = dict(c=35) | k; R = []
                for i in range(len(P)):
                    for d in range(draws): z = Scan(P, i, d, **k); u, D = z.u, (z.D/z.u); new = z.left(z.estimate())/u; R.append([float(v) for v in (z.before().div(u).norm()/D.norm(), new.norm()/D.norm(), z.left(z.right()).div(u).norm()/D.norm(), 1+(new*D).sum()/D.square().sum(), new.norm()/(z.h/u).norm())])
                    g.check()
                m = np.median(R, 0); r = dict(differences=title, recordings=k['c'], scans=len(R), before=m[0], after=m[1], after_worst_tenth=float(np.quantile(R, .9, axis=0)[1]), with_right_numbers=m[2], kept=m[3], after_against_healthy_signal=m[4]); rows.append(r); print(f"{key:11s}{title:34s}{k['c']:4d}  before {m[0]:.2f}  after {m[1]:.2f}  worst tenth {r['after_worst_tenth']:.2f}  right numbers {m[2]:.2f}  kept {m[3]:.2f}  of healthy {m[4]:.1%}", flush=True)
            out['plates'][key] = dict(kind=P.store.info['label'], number=len(P), rows=rows); save_json(file, out)


# ---------------------------------------------------------------- how small must the leftover be?
SIZES = (0., .1, .2, .3, .4, .5, .7, 1., 1.5, 2., 3., 4., 6.)


def needed(which=''):
    """Real leftovers (all differences, after the correction) are made larger or smaller until they have the wished size against the defect signal, and added to the clean recordings with normal noise.
      ai     today's two models on artificial plates with one hole; both were trained without such leftovers, so a retrained AI should bear more. A hole counts as found by the rules of the score
      ideal  physics-simulated plates with one hole: a detector that knows the exact echo pattern of every place and picks the best of all patterns (25 plates, each turned 8 ways). No AI can be better
      now    the leftover that is reached now for exactly these holes, with normal and doubled differences (physics-simulated, 35 recordings, 8 scans each)
      size   how large is the defect signal of a hole, against the healthy signal? (physics-simulated)"""
    file = RESULTS/'other_plate_needed.json'; out = read_json(file) if file.exists() else {}; out['about'] = needed.__doc__
    with Guard(load_settings(), 'leftover that is still good enough') as g:
        if which in ('', 'ai'):
            pools = {a: pool('made-up-nine-shapes', 16, lambda d, a=a: len(d) == 1 and shape(d[0]) == a) for a in ASKED}; out['ai'] = dict(kind='ARTIFICIAL - NOT REALISTIC', recordings=35, rows=[])
            for title, path in MODELS.items():
                net, prep, _ = load_model(path, load_settings(**{'healthy_scan.mode': 'same plate'})); zero = dict(slower=torch.zeros(1, device=d0), late=torch.zeros(1, device=d0))
                for a, P in pools.items():
                    R = {r: [] for r in SIZES[:-2]}
                    for i in range(len(P)):
                        z = Scan(P, i, 0, 35); W = z.left(z.estimate()); J = Judge(P.defects[i]); norm = lambda y: float((y/z.u).norm()); k = 1+z.x['new']['stretch'][:, None, None]
                        for r in R: raw = z.h+z.D+z.noise+W*r*norm(z.D)/norm(W); obs, _ = prep(raw[None], z.h[None], z.q[None], z.one, P.group[i:i+1]/k, P.phase[i:i+1]/k, None, None, zero); v = J(draw_maps([net], obs)); R[r].append((v['found'][0], v['facts'][2], norm(z.D)/norm(z.h)))
                        g.check()
                    for r, v in R.items(): v = np.array(v, float); out['ai']['rows'].append(dict(model=title, hole=a, leftover_against_defect=r, plates=len(v), found=v[:, 0].mean(), false_holes=v[:, 1].mean(), defect_against_healthy=float(np.median(v[:, 2]))))
                    print(title[:12], a, {r: (round(float(np.mean([q[0] for q in v])), 2), round(float(np.mean([q[1] for q in v])), 2)) for r, v in R.items()}, flush=True)
                del net
        if which in ('', 'ideal', 'size'):
            Q = [pool(n, 99, lambda d: len(d) == 1) for n in ('first500-sample', 'pilot')]; o = torch.arange(280, device=d0); u = Q[0].unit[torch.tensor(FREQ, device=d0)][:, None]; each = [(P, i) for P in Q for i in range(len(P))]; w = lambda P, i: P.change(0*o+i, o)[:, :2000]/u
            rows = [dict(hole=shape(P.defects[i][0]), place=[float(v) for v in P.defects[i][0][:2]], defect_against_healthy=float(w(P, i).norm()/(P.H[P.key[i]][:, :2000]/u).norm())) for P, i in each]; X = np.array([[1, math.log(r['hole'][0]), math.log(r['hole'][1])] for r in rows]); y = np.log([r['defect_against_healthy'] for r in rows]); th = np.linalg.lstsq(X, y, rcond=None)[0]; spread = float(np.std(y-X@th))
            out['size'] = dict(kind='PHYSICS-SIMULATED', plates=rows, trend='defect/healthy = exp(a) * diameter^b * depth^c, all single holes', numbers=th.tolist(), typical_factor_between_places=math.exp(spread), asked=[dict(hole=a, trend=float(np.exp(th@[1, math.log(a[0]), math.log(a[1])])), measured=[r['defect_against_healthy'] for r in rows if r['hole'] == a]) for a in ASKED]); print(json.dumps(out['size']['asked']), 'exponents', np.round(th, 2), 'factor between places', round(math.exp(spread), 2), flush=True)
        if which in ('', 'now'):
            out['now'] = dict(kind='PHYSICS-SIMULATED', recordings=35, rows=[])
            for title, more in (('expected differences', {}), ('twice as large', {f'C.between_two_plates.{k}': 2*v for k, v in load_settings()['C']['between_two_plates'].items() if isinstance(v, float)})):
                for a in ASKED:
                    v = [(float((W/z.u).norm()/(z.D/z.u).norm()), float((W/z.u).norm()/(z.h/z.u).norm())) for n in ('first500-sample', 'pilot') for P in [pool(n, 99, lambda d: len(d) == 1 and shape(d[0]) == a)] for i in range(len(P)) for d in range(8) for z in [Scan(P, i, 200+d, 35, **more)] for W in [z.left(z.estimate())]]; v = np.array(v); r = dict(differences=title, hole=a, scans=len(v), against_defect=float(np.median(v[:, 0])), against_defect_worst_tenth=float(np.quantile(v[:, 0], .9)), against_healthy=float(np.median(v[:, 1])), against_healthy_worst_tenth=float(np.quantile(v[:, 1], .9))); out['now']['rows'].append(r); print(r, flush=True); g.check()
        if which in ('', 'ideal'):
            turned = [torch.tensor(inv, device=d0) for *_, inv in SYM]; out['ideal'] = dict(kind='PHYSICS-SIMULATED', patterns=len(each)*8, rows=[])
            for c in (10, 35):
                hit = {a: {r: [] for r in SIZES} for a in ASKED}
                for k in range(12):
                    P0, i0 = each[(5*k+1) % len(each)]; z = Scan(P0, i0, 100+k, c); W = z.left(z.estimate())/z.u; N = z.noise/z.u; A = torch.stack([w(P, i)[inv[z.q]] for P, i in each for inv in turned]).flatten(1); size = A.norm(dim=1)
                    for j, (P, i) in enumerate(each):
                        a = shape(P.defects[i][0])
                        if a not in hit: continue
                        for m in range(8): D = A[8*j+m]; R = torch.stack([D+N.flatten()+W.flatten()*r*size[8*j+m]/W.norm() for r in SIZES]); best = ((R@A.T)/size).abs().argmax(1); [hit[a][r].append(int(b) == 8*j+m) for r, b in zip(SIZES, best.tolist())]
                    del A; g.check()
                for a, v in hit.items(): out['ideal']['rows'] += [dict(hole=a, recordings=c, leftover_against_defect=r, holes=len(b)//96, tries=len(b), found=float(np.mean(b))) for r, b in v.items()]; print('ideal', c, a, {r: round(float(np.mean(b)), 2) for r, b in v.items()}, flush=True)
        save_json(file, out)


def warning():
    """Limits from 10 plates, tried on 10 others."""
    out = dict(kind='ARTIFICIAL - NOT REALISTIC', results=[]); counts = (3, 10, 35)
    with Guard(load_settings(), 'warning: too much is left') as g:
        A, S = pool('made-up-nine-shapes', 10), Store(E+'test-datasets/made-up-nine-shapes'); P = Pool(S, [i for i, p in enumerate(S.plates) if len(p['options']) == 280 and p['defects']][10:20], 10); scale = json.loads(torch.load(E+'stability/long_all.pt', map_location='cpu', weights_only=True)['scale']); o = torch.arange(280, device='cuda')
        for mode in ('other plate', 'same plate'):
            s = load_settings(**{'healthy_scan.mode': mode}); prep = Prepare(scale, s); prep.limits = fit_left(A, s, prep); tries = {'fits, normal size': (s, 'normal', None), 'fits, full size': (s, 'real life', None), 'stress test (1.5 mm, 3%)': (s, STRESS, None), 'healthy recordings in the wrong order': (s, 'normal', 'order'), 'healthy scan with sensors numbered wrongly by one': (s, 'normal', 'sensors'), 'differences between the plates twice as large': (load_settings(**{'healthy_scan.mode': mode, **{f'C.between_two_plates.{k}': 2*v for k, v in s['C']['between_two_plates'].items() if isinstance(v, float)}}), 'real life', None)}
            if mode == 'same plate': m = load_settings(); tries |= {'another plate, normal size': (m, 'normal', None), 'another plate, full size': (m, 'real life', None)}
            for name, (q, case, spoil) in tries.items():
                fx = Effects(q, P.unit); hit = {c: [] for c in counts}
                for k in range(20):
                    i = k % 10; raw, base, *_ = fixed_scan(P, i, fx, case, f'warning {k}'); order = np.random.default_rng(k).permutation(280)
                    if spoil == 'order': base = base[torch.tensor(np.random.default_rng(k+99).permutation(280), device='cuda')]
                    if spoil == 'sensors': base = base[torch.tensor([WHERE[(int(a)+1) % 8, (int(b)+1) % 8, KHZ[f]] for a, b, f in zip(TX, RX, FREQ)], device='cuda')]
                    for c in counts: z = torch.tensor(order[:c], device='cuda')[None]; w = torch.ones_like(z, dtype=torch.bool); _, line = prep(raw[z], base[z], z, w, P.group[i:i+1], P.phase[i:i+1]); hit[c].append(prep.too_much(prep.left_over(line, w)[0], c))
                r = dict(mode=mode, scan=name, warned={c: float(np.mean(v)) for c, v in hit.items()}, limits=prep.limits); out['results'].append(r); print(mode, '|', name, r['warned'], flush=True); g.check()
            print('limits', {k: round(v, 2) for k, v in prep.limits.items()})
    save_json(RESULTS/'other_plate_warning.json', out)


def maps():
    out = dict(kind='ARTIFICIAL - NOT REALISTIC', about='models trained for the same plate; the wanted models are not trained yet', results=[])
    with Guard(load_settings(), 'maps with another plate') as g:
        P = pool('made-up-nine-shapes', 40)
        for title, path in MODELS.items():
            for mode in ('same plate', 'other plate', 'none'):
                s = load_settings(**{'healthy_scan.mode': mode}); net, prep, _ = load_model(path, s); prep.limits = fit_left(P, s, prep); rows = judge([net], prep, P, s, ('normal', 'real life', STRESS), (10, 35), ('all',), guard=g); h = holes(rows, s['trial']); out['results'].append(dict(model=title, healthy_scan=mode, holes=h)); show_holes([r for r in h if r['count'] == 35], f'{title} | {mode}'); del net
    save_json(RESULTS/'other_plate_maps.json', out)


if __name__ == '__main__': main(lambda: dict(left=left, needed=needed, warning=warning, maps=maps)[sys.argv[1]](*sys.argv[2:]))
