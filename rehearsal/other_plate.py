"""Healthy scan of ANOTHER plate: how well does the per-sensor correction work? Finished models only, nothing is trained.

  python -B -m rehearsal.other_plate left     what is left after subtracting, and how much of the defect signal is kept (physics-simulated and artificial plates)
  python -B -m rehearsal.other_plate warning  how often does "too much is left" warn, rightly and wrongly?
  python -B -m rehearsal.other_plate maps     maps of two finished models that were trained for the SAME plate (artificial plates): a first impression only

Every plate has its own sensor strength, delay, frequency curves, position, time stretch and fading ("full size", group C) or a quarter of these differences ("normal", without C). Position errors are
imitated by time shifts of the direct wave, the echo and the later waves. Other thicknesses and metals are NOT included."""
import json
import sys

import numpy as np
import torch

from reconstruction_ai.large.core import FREQ, Guard, KHZ, RESULTS, RX, TX, WHERE, load_settings, save_json, seed_of
from reconstruction_ai.large.examples import Effects, fixed_scan
from reconstruction_ai.large.fit import fit_left, load_model
from reconstruction_ai.large.prepare import LineUp, Prepare
from reconstruction_ai.large.score import holes, judge, show_holes
from reconstruction_ai.large.sensors import Sensors
from reconstruction_ai.large.store import Pool, Store

from .common import main

E = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/'; MODELS = {'trained with groups A-E, 3000 steps': E+'stability/long_all.pt', 'rehearsal, about 25 minutes of training, without group C': E+'link-check/best_arrivals_new_format.pt'}
KEYS = ('gain', 'delay', 'curve', 'position', 'stretch', 'fade'); PERFECT = {'every_example.noise': 0., 'every_example.sensor_drift_sd': 0., 'C.different_between_scans.sensor_drift': 0.}


def pool(name, n, defects=True): S = Store(E+'test-datasets/'+name); return Pool(S, [i for i, p in enumerate(S.plates) if len(p['options']) == 280 and (p['defects'] or not defects)][:n], n)


def scan(fx, P, i, d, full, only, defect):
    """All recordings of plate i with only some kinds of differences between the two plates."""
    o = torch.arange(280, device='cuda'); gen = torch.Generator('cuda').manual_seed(seed_of('other plate', P.ids[i], d)); x = fx.draw(P, 0*o[:1]+i, gen, torch.full((1,), full, device='cuda'))
    for q in KEYS:
        if q not in only: x['old'] = dict(x['old'], **{q: x['new'][q]})
    x['slower'] = (1+x['new']['stretch'])*(1+x['warmer'])/(1+x['old']['stretch'])-1; return *fx.record(P.healthy(0*o+i, o), P.change(0*o+i, o)*defect, o, 0*o, x, gen), x


def left():
    out = dict(about=__doc__, columns='wrong_part: size of what is left besides the defect signal, against the defect signal. kept: share of the defect signal that survives', results=[])
    with Guard(load_settings(), 'healthy scan of another plate') as g:
        for name, n, draws in (('pilot', 10, 3), ('made-up-nine-shapes', 20, 1)):
            P = pool(name, n); s = load_settings(**{'C.of_each_plate.scope_bits': 0}); fx, fc = Effects(s, P.unit), Effects(load_settings(**{'C.of_each_plate.scope_bits': 0, **PERFECT}), P.unit); se = Sensors(s, 'cuda'); L = LineUp(s['lining_up'])
            cases = [('all differences, full size', True, KEYS, (3, 10, 35)), ('all differences, normal size', False, KEYS, (3, 10, 35))]+([(f'only {k}, full size', True, (k,), (35,)) for k in KEYS]+[('all but position, full size', True, tuple(k for k in KEYS if k != 'position'), (35,))] if name == 'pilot' else [])
            for title, full, only, counts in cases:
                R = {c: [] for c in counts}
                for i in range(n):
                    for d in range(draws):
                        raw, base, x = scan(fx, P, i, d, full, only, 1); h, b, _ = scan(fc, P, i, d, full, only, 0); f, _, _ = scan(fc, P, i, d, full, only, 1); v = P.group[i:i+1]/(1+x['old']['stretch'][:, None, None]); order = np.random.default_rng(seed_of('other plate order', i, d)).permutation(280); ratio = (P.group/P.phase)[i:i+1]
                        for c in counts:
                            q = torch.tensor(order[:c], device='cuda'); w = 0*q; ones = torch.ones(1, c, dtype=torch.bool, device='cuda'); u = P.unit[fx.freq[q]][:, None]; line = se.estimate(raw[q][None], base[q][None], q[None], ones, v); e, l = L.estimate(raw[q][None], base[q][None], fx.freq[q][None], ones, ratio); D = (f-h)[q]/u; new = (h[q]-se(h[q], b[q], q, w, line, v))/u; old = (h[q]-L(h[q], b[q], fx.freq[q], e.expand(c), l.expand(c), ratio[0][:, fx.freq[q]]))/u; kept = lambda z: float(1+(z*D).sum()/D.square().sum()); R[c].append((float(old.norm()/D.norm()), float(new.norm()/D.norm()), kept(new)))
                    g.check()
                for c, v in R.items(): a, b_, k = np.array(v).T; r = dict(plates=P.store.info['label'], number=n, scans=len(v), differences=title, recordings=c, wrong_part_without_correction=float(np.median(a)), wrong_part=float(np.median(b_)), wrong_part_worst_tenth=float(np.quantile(b_, .9)), kept=float(np.median(k)), kept_worst_tenth=float(np.quantile(k, .1))); out['results'].append(r); print(' '.join(f'{z:.2f}' if isinstance(z, float) else str(z) for z in r.values()), flush=True)
    save_json(RESULTS/'other_plate_left.json', out)


def warning():
    """Limits from 10 plates, tried on 10 others."""
    out = dict(kind='ARTIFICIAL - NOT REALISTIC', results=[]); counts = (3, 10, 35)
    with Guard(load_settings(), 'warning: too much is left') as g:
        A, S = pool('made-up-nine-shapes', 10), Store(E+'test-datasets/made-up-nine-shapes'); P = Pool(S, [i for i, p in enumerate(S.plates) if len(p['options']) == 280 and p['defects']][10:20], 10); scale = json.loads(torch.load(E+'stability/long_all.pt', map_location='cpu', weights_only=True)['scale']); o = torch.arange(280, device='cuda')
        for mode in ('other plate', 'same plate'):
            s = load_settings(**{'healthy_scan.mode': mode}); prep = Prepare(scale, s); prep.limits = fit_left(A, s, prep); tries = {'fits, normal size': (s, 'normal', None), 'fits, full size': (s, 'real life', None), 'healthy recordings in the wrong order': (s, 'normal', 'order'), 'healthy scan with sensors numbered wrongly by one': (s, 'normal', 'sensors'), 'differences twice as large as trained': (load_settings(**{'healthy_scan.mode': mode, **{f'C.of_each_plate.{k}': 2*v if not isinstance(v, list) else [.25, 4.] for k, v in s['C']['of_each_plate'].items() if k in ('position_mm', 'time_stretch', 'fading_at_the_end', 'sensor_strength', 'sensor_time_us', 'by_frequency_strength', 'by_frequency_delay_us')}}), 'real life', None)}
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
                s = load_settings(**{'healthy_scan.mode': mode}); net, prep, _ = load_model(path, s); prep.limits = fit_left(P, s, prep); rows = judge([net], prep, P, s, ('normal', 'real life'), (10, 35), ('all',), guard=g); h = holes(rows, s['trial']); out['results'].append(dict(model=title, healthy_scan=mode, holes=h)); show_holes([r for r in h if r['count'] == 35], f'{title} | {mode}'); del net
    save_json(RESULTS/'other_plate_maps.json', out)


if __name__ == '__main__': main(dict(left=left, warning=warning, maps=maps)[sys.argv[1]])
