"""Checks of the main program for large datasets (reconstruction_ai/large) on ARTIFICIAL PLATES - NOT REALISTIC. Nothing is trained for real here.

  python -B -m rehearsal.large_checks same_maps      main program against the rehearsal code
  python -B -m rehearsal.large_checks lineup         lining up: is the change found, and does the defect signal survive?
  python -B -m rehearsal.large_checks kept           defect signal kept with 1, 3, 10 and 35 recordings, with the effects of the training examples (artificial and physics-simulated plates)"""
from functools import partial
import json
import sys

import numpy as np
import torch

from plate_recordings.core import load_config as saver_config
from plate_recordings.speeds import entries
from reconstruction_ai.large.core import DT, FREQ, Guard, KHZ, OPT, RESULTS, T, load_settings, save_json
from reconstruction_ai.large.prepare import LineUp, Prepare, maps_of, stretch

from . import signals
from .common import main
from .feed import Feed, maps_for
from .plates import WORLD, Plates
from .recon import recording_order

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts

SCALE = lambda: json.loads((RESULTS.parents[2]/'rehearsal/results/signal_scales.json').read_text())


def speeds(device='cuda'):
    w = entries(saver_config(), .003175)['wave_speeds']['modes']; return tuple(torch.tensor([[w[m][str(q*1000)][k] for q in KHZ] for m in ('S0', 'A0')], dtype=torch.float32, device=device) for k in ('group_m_s', 'phase_m_s'))


def same_maps():
    from .improve import load, speeds_of
    with Guard(load_settings(), 'same maps') as g:
        models, link, f, _ = load(['best_arrivals']); F = Feed(link, **f); P = Prepare(SCALE(), load_settings(**{'lining_up.method': 'two_waves', 'lining_up.trigger': False})); V = Plates('validation'); slow = speeds_of('validation')[1]; sp = speeds(); out = {k: 0. for k in ('main_program_against_rehearsal', 'rehearsal_against_itself_in_other_groups')}
        for i in range(0, 40, 5):
            sets = [recording_order(V.ids[i], m)[:n] for m in ('all', 'P1', 'P1P2') for n in (1, 10, 35)]
            for kw in ({}, dict(stretched=(slow[i, 3].float(), 0.))):
                raw, base = V.fixed(i, 0, **kw)
                for b in (base, None):
                    a, c = maps_for(models, F, raw, b, sets), maps_of(models, P, raw, b, *sp, sets); d = [maps_for(models, F, raw, b, [s]) for s in sets]
                    for k in a: out['main_program_against_rehearsal'] = max(out['main_program_against_rehearsal'], float((a[k]-c[k]).abs().max())); out['rehearsal_against_itself_in_other_groups'] = max(out['rehearsal_against_itself_in_other_groups'], max(float((a[k][j]-d[j][k][0]).abs().max()) for j in range(len(sets))))
            g.check()
        out.update(plates=8, sets=9, cases='normal and 1% slower waves, with and without a healthy scan', what='largest difference anywhere in the four maps (probability, mm, mm2)'); save_json(RESULTS/'same_maps.json', out); print(json.dumps(out, indent=1))


class Warmer:
    """Signal maker for a plate whose metal became slower by the share e. exact: all material speeds change by e, so the wave at f looks like the old one at f(1+e)."""

    def __init__(self, e, exact=True):
        fit = signals.load_fit(); keep = signals.wavenumber
        if exact: signals.wavenumber = lambda mode, f, h: keep(mode, np.minimum(np.asarray(f)*(1+e), 489e3*3.175/h), h)      # the wave-speed table ends there; no burst has energy above 470 kHz
        try: self.m = signals.Maker(fit, stretch=1. if exact else 1+e); self.healthy = self.m.healthy(); self.exact = exact; self.e = e; self.keep = keep
        finally: signals.wavenumber = keep

    def change(self, defects):
        keep = signals.wavenumber
        if self.exact: signals.wavenumber = lambda mode, f, h: keep(mode, np.minimum(np.asarray(f)*(1+self.e), 489e3*3.175/h), h)
        try: return self.m.change(defects)
        finally: signals.wavenumber = keep


def late(y, seconds): f = torch.fft.rfftfreq(4096, DT, device=y.device); return torch.fft.irfft(torch.fft.rfft(y, 4096)*torch.polar(torch.ones((), device=y.device, dtype=f.dtype), -2*torch.pi*f*seconds), 4096)[..., :T]


METHODS = dict(stretch=('stretch', True), stretch_without_trigger=('stretch', False), rehearsal=('two_waves', False))


def lineup():
    """The rehearsal's idea of warming (every wave number +e) and the exact one, each with trigger offsets. 24 damaged validation plates at once, normal noise and sensor drift."""
    rms = lambda v: v.square().mean(-1).sqrt(); size = lambda v: v.square().sum((1, 2)).sqrt()
    with Guard(load_settings(), 'lining up') as g:
        V = Plates('validation'); idx = [i for i, d in enumerate(V.defects) if len(d)][:24]; S = len(idx); und = V.und; group, phase = speeds(); ratio = group/phase; rows = []; f = V.freq; rng = np.random.default_rng(0); out = {}; u = V.unit[f][:, None]
        H0 = Warmer(0.).healthy[und].float(); k = Warmer(.01).healthy[und]; s = stretch(H0, f, torch.full((280,), .01, device='cuda'), torch.zeros(280, device='cuda')); out['stretching a finished recording, against making it with 1% slower metal: median difference'] = {f'{q} kHz': float((rms(s-k)/rms(k))[f == j].median()) for j, q in enumerate(KHZ)}
        gen = torch.Generator('cuda').manual_seed(0); noise = V.noise((S, 280, 2), gen)*WORLD['noise']*u[None, :, None]; drift = 1+WORLD['drift_sd']*torch.randn(S, 280, 1, device='cuda', generator=gen); pick = torch.stack([torch.tensor(np.random.default_rng(i).permutation(280)[:35], device='cuda') for i in idx]); at = torch.arange(S, device='cuda')[:, None]
        for truth, changes in (('exact', (0., .002, .01)), ('rehearsal', (.002,))):
            for e in changes:
                W = Warmer(e, truth == 'exact'); C = torch.stack([W.change(V.defects[i])[und].float() for i in idx]); g.check()
                for trig in (0., 1e-7):
                    c = late(C, trig); new = late(W.healthy[und].float(), trig)+c
                    for n in (1, 5, 35):
                        o = pick[:, :n]; fo = f[o]; own = at.expand(-1, n).flatten(); cc = c[at, o]; raw, base, clean, h = (new+noise[:, :, 0])[at, o], (H0*drift+noise[:, :, 1])[at, o], new[at, o], H0[o]
                        for name, (m, t) in METHODS.items():
                            L = LineUp(dict(load_settings()['lining_up'], method=m, trigger=t)); a, b = L.estimate(raw, base, fo, torch.ones_like(o, dtype=torch.bool), ratio.expand(S, -1, -1)); go = lambda x, y: x-L(x.flatten(0, 1), y.flatten(0, 1), fo.flatten(), a[own], b[own], ratio[:, fo.flatten()]).reshape(x.shape); y, kept = go(raw, base), go(clean, h); part = (kept*cc).sum((1, 2))/cc.square().sum((1, 2)); med = lambda v: float(v.median())
                            rows.append(dict(warming=truth, change=e, trigger_us=trig*1e6, recordings=n, method=name, change_error=med((a-e).abs()), trigger_error_us=med((b-trig).abs())*1e6, defect_signal_kept=med(part), kept_worst=float(part.min()), extra_signal=med(size(kept-cc)/size(cc)), extra_without_lining_up=med(size(clean-h-cc)/size(cc)), extra_with_noise=med(size(y-cc)/size(cc))))
        out['rows'] = rows; out['columns'] = 'defect_signal_kept: 1 = all of it. extra_signal: what is wrong in the subtracted signal, compared with the defect signal, without noise'; save_json(RESULTS/'lineup.json', out); print(json.dumps(list(out.items())[0]))
        for r in rows: print(' '.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in r.values()))


SETS = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/test-datasets/'; COUNTS = (1, 3, 10, 35)


def summary(v): v = np.array(v); return dict(median=float(np.median(v)), worst_tenth=float(np.quantile(v, .1)), worst=float(v.min()), share_above_90_percent=float((v >= .9).mean()), cases=len(v))


def kept():
    """Same plate (best case). How much of the defect signal is left after lining up and subtracting. Every scan is made twice with the same random numbers: with noise for estimating the two numbers, and clean for measuring.
    kept 1 = all of it. wrong_part: size of everything else that is left over, compared with the defect signal."""
    from reconstruction_ai.large.core import switched
    from reconstruction_ai.large.examples import Effects, seed_of
    from reconstruction_ai.large.store import Pool, Store
    out = dict(plates='physics-simulated: the 10 pilot plates; artificial: NOT REALISTIC. Temperature is made here with the same formula that lining up uses.', results=[]); s0 = load_settings()
    with Guard(s0, 'defect signal kept') as g:
        for name, n, draws in (('pilot', 10, 12), ('made-up-300', 60, 2)):
            S = Store(SETS+name); P = Pool(S, [i for i in range(len(S)) if S.plates[i]['defects']][:n], n)
            for timing in (0., .02):
                for case in ('normal', 'real life'):
                    s = load_settings(**{'always_on.recording_timing_us': timing, 'healthy_scan.mode': 'same plate'}); L = LineUp(s['lining_up']); rows = {c: ([], [], []) for c in COUNTS}
                    clean = load_settings(**{'healthy_scan.mode': 'same plate', 'always_on.recording_timing_us': timing, 'every_example.noise': 0., 'C.all_real_plates.scope_bits': 0}); fx, fc = Effects(s, P.unit), Effects(clean, P.unit); o = torch.arange(280, device='cuda')
                    for i in range(len(P)):
                        for d in range(draws):
                            def make(e, defect):
                                gen = torch.Generator('cuda').manual_seed(seed_of('kept', P.ids[i], d)); w = 0*o+i; x = e.draw(P, w[:1], gen, torch.full((1,), case == 'real life', device='cuda')); x = dict(x, drift=1+0*x['drift']) if e is fc else x; return *e.record(P.healthy(w, o), P.change(w, o)*defect, o, 0*o, x, gen), x
                            raw, base, x = make(fx, 1); a, h, _ = make(fc, 1); b, _, _ = make(fc, 0); part = a-b; order = np.random.default_rng(seed_of('kept', P.ids[i], d)).permutation(np.flatnonzero(P.available[i].cpu().numpy()))
                            for c in COUNTS:
                                q = torch.tensor(order[:c], device='cuda'); f = fx.freq[q]; e, late_ = L.estimate(raw[q][None], base[q][None], f[None], torch.ones(1, c, dtype=torch.bool, device='cuda'), (P.group/P.phase)[i:i+1]); y = a[q]-L(a[q], h[q], f, e.expand(c), late_.expand(c), (P.group/P.phase)[i][:, f]); z = part[q]; k = float((y*z).sum()/z.square().sum()); rows[c][0].append(k); rows[c][1].append(float((y-z).norm()/z.norm())); rows[c][2].append(float((late_-x['late']).abs())*1e6)
                        g.check()
                    for c in COUNTS: r = dict(kind=S.info['label'], recording_timing_us=timing, effects='temperature, trigger' + (' and timing' if timing else '') + (', and all of group C' if case == 'real life' else ''), recordings=c, defect_signal_kept=summary(rows[c][0]), wrong_part_median=float(np.median(rows[c][1])), trigger_error_us_median=float(np.median(rows[c][2]))); out['results'].append(r); print(r['kind'][:10], timing, case, c, ' '.join(f'{v:.2f}' for v in r['defect_signal_kept'].values()), f"wrong {r['wrong_part_median']:.2f} trigger {r['trigger_error_us_median']:.3f}", flush=True)
    save_json(RESULTS/'defect_signal_kept.json', out)


if __name__ == '__main__': main(dict(same_maps=same_maps, lineup=lineup, kept=kept)[sys.argv[1]])
