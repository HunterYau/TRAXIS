"""Checks of the options in reconstruction_ai/large on ARTIFICIAL PLATES - NOT REALISTIC (and the bad-reading check also on physics-simulated plates).

  python -B -m rehearsal.large_options examples     are the shares and sizes of groups C, D and E as asked?
  python -B -m rehearsal.large_options bad          bad-reading check: false alarms and what it finds
  python -B -m rehearsal.large_options speed        time and GPU memory per training step
  python -B -m rehearsal.large_options gaps         hidden sections (group D): do their edges leave a wrong signal after lining up?
  python -B -m rehearsal.large_options link         adaptive AI: do kept (cached) and normal maps match?"""
from functools import partial
import json
import sys
import time

import numpy as np
import torch

from reconstruction_ai.large.bad import Check, REASONS
from reconstruction_ai.large.core import CFG, Guard, RESULTS, T, load_settings, save_json, switched
from reconstruction_ai.large.examples import BROKEN, Batches, Effects, difficulty, fixed_scan
from reconstruction_ai.large.fit import fit_scale, loss_of, model_settings, optimizer_for
from reconstruction_ai.large.prepare import Prepare
from reconstruction_ai.large.store import Pool, Store
from reconstruction_ai.model import build_model

from .common import main

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts

SETS = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/test-datasets/'


def examples(batches=150):
    s = load_settings()
    with Guard(s, 'check examples') as g:
        S = Store(SETS+'made-up-300'); P = Pool(S, range(120), 120); out = {}
        for on, mode in (('', 'other plate'), ('CD', 'other plate'), ('CDE', 'other plate'), ('CD', 'none'), ('CD', 'same plate')):
            q = switched(load_settings(**{'healthy_scan.mode': mode}), on); prep = Prepare(fit_scale(P, q, 30), q, False); B = Batches(P, prep, q); rng = np.random.default_rng(1); gen = torch.Generator('cuda').manual_seed(1); n = dict(examples=0, C=0, missing=0, hurt=0, blocked=0, recordings=0, free=0, none=0, has=0); e, l = [], []
            for i in range(batches):
                obs, maps = B(rng, gen, 1. if on != 'CDE' else .1); z = B.last; m = z['mask']; b = len(m); D = z['lost'] | z['hurt'].any(1) | z['blocked'].any(1); n['examples'] += b; n['has'] += int(z['has'].sum()); n['C'] += int(z['C'].sum()); n['missing'] += int(z['lost'].sum()); n['hurt'] += int(z['hurt'].any(1).sum()); n['blocked'] += int(z['blocked'].sum()); n['recordings'] += int(m.sum()); n['free'] += int((~z['C'] & ~D).sum()); n['none'] += int((~m.any(1)).sum())
                if not all(torch.isfinite(v).all() for v in obs.values() if v.is_floating_point()) or not torch.isfinite(maps).all(): raise ArithmeticError(f'invalid numbers with {on}')
                k = z['C'] & z['has'] & (m.sum(1) >= 10) & ~z['healthy']
                if k.any(): e += (z['slower'][k]-z['x']['slower'][k]).abs().tolist(); l += (z['late'][k]-z['x']['late'][k]).abs().tolist()
                if i % 20 == 0: g.check()
            N = n['examples']; on = f"{on or 'nothing'}, {mode}"; out[on] = dict(examples=N, share_without_healthy_scan=1-n['has']/N, difficulty=difficulty(q, 1. if not on.startswith('CDE') else .1), share_real_life=n['C']/N, share_missing_pzt_or_frequency=n['missing']/N, share_with_broken_recordings=n['hurt']/N, share_of_recordings_blocked=n['blocked']/max(n['recordings'], 1), share_free_of_C_and_D=n['free']/N, examples_without_recordings=n['none'], median_error_of_estimated_change=float(np.median(e)) if e else None, median_trigger_error_us=float(np.median(l))*1e6 if l else None); print(on, json.dumps(out[on], default=float), flush=True)
    save_json(RESULTS/'check_examples.json', dict(kind='ARTIFICIAL - NOT REALISTIC', results=out))


def bad():
    s = load_settings(); out = {}
    with Guard(s, 'check bad readings') as g:
        for name, n in (('made-up-300', 40), ('five-plates', 5), ('pilot', 10)):
            S = Store(SETS+name); P = Pool(S, range(n), n); fx = Effects(s, P.unit); C = Check(s['bad_readings'], P.unit); o = torch.arange(280, device='cuda'); r = dict(kind=S.info['label'], recordings=0, wrong_warnings=dict.fromkeys(('normal', 'real life', 'normal, no healthy scan', 'real life, no healthy scan'), 0), found=dict.fromkeys(BROKEN, 0.), found_without_healthy_scan=dict.fromkeys(BROKEN, 0.)); tries = 0
            for i in range(n):
                for case in ('normal', 'real life'):
                    for draw in range(4):
                        raw, base, have, x, rng, gen = fixed_scan(P, i, fx, case, draw); h = int(have.sum()); r['recordings'] += h; r['wrong_warnings'][case] += int((C(raw, base, o) > 0)[have].sum()); r['wrong_warnings'][case+', no healthy scan'] += int((C(raw, None, o) > 0)[have].sum())
                        if draw: continue
                        tries += h
                        for k, b in enumerate(BROKEN): y = fx.broken(raw, torch.full((280,), k, device='cuda'), gen); r['found'][b] += int((C(y, base, o) > 0)[have].sum()); r['found_without_healthy_scan'][b] += int((C(y, None, o) > 0)[have].sum())
                g.check()
            r['found'], r['found_without_healthy_scan'] = ({k: v/tries for k, v in r[q].items()} for q in ('found', 'found_without_healthy_scan')); out[name] = r; print(name, json.dumps(r, indent=1), flush=True)
    save_json(RESULTS/'check_bad_readings.json', out)


def speed(steps=25):
    s = load_settings(); out = {}
    with Guard(s, 'speed') as g:
        S = Store(SETS+'made-up-2000' if len(sys.argv) > 2 else SETS+'made-up-300')
        P = Pool(S, range(len(S)), s['training']['plates_on_gpu']); out['pool_mib'] = torch.cuda.memory_allocated()/2**20
        for on, mode in (('C', 'other plate'), ('C', 'none'), ('C', 'same plate'), ('ABCDE', 'other plate')):
            q = switched(load_settings(**{'healthy_scan.mode': mode}), on); torch.manual_seed(0); prep = Prepare(fit_scale(P, q, 20), q, q['switches']['B']); net = build_model(model_settings(q)).cuda().train(); opt, _ = optimizer_for(net, q); B = Batches(P, prep, q); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0); torch.cuda.reset_peak_memory_stats(); times = []
            for i in range(steps):
                torch.cuda.synchronize(); t = time.time(); obs, maps = B(rng, gen, 1.); L, _ = loss_of(net, obs, maps); opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); P.exchange(2); torch.cuda.synchronize(); times.append(time.time()-t); g.check()
            on = f'{on}, {mode}'; out[on] = dict(ms_per_step=float(np.mean(times[5:]))*1e3, peak_vram_mib=torch.cuda.max_memory_allocated()/2**20); print(on, out[on], flush=True); del net, opt, B; torch.cuda.empty_cache()
    out.update(plates=len(S)); save_json(RESULTS/f'speed_{len(S)}_plates.json', out)


def link(plates=6):
    """With the rehearsal's trained arrival model. Three ways to get the map after one more recording: from kept shares, calculated normally with the same lining up, and calculated
    normally with lining up estimated again including the new recording (that is what really happens after the measurement)."""
    from reconstruction_ai.large.adaptive import Bench, Link, Scans
    from reconstruction_ai.large.fit import save_model, start_map
    from reconstruction_ai.large.prepare import draw_maps
    from reconstruction_ai.large.score import smooth_truth
    from .improve import load
    from .large_checks import SCALE
    path = SETS+'../link-check/best_arrivals_new_format.pt'; s = load_settings()
    with Guard(s, 'check the adaptive link') as g:
        S = Store(SETS+'made-up-300'); save_model(path, load(['best_arrivals'])[0][0], SCALE(), s, start_map([p['defects'] for p in S.plates[:100]]), dict(name='best_arrivals', training_groups=[], validation_groups=[], training_geometry_ids=[], validation_geometry_ids=[])); L = Link([path]); full = [i for i, p in enumerate(S.plates) if len(p['options']) == 280 and p['defects']][:plates]; P = Pool(S, full, plates); out = {}; rng = np.random.default_rng(0)
        for case in ('normal', 'one broken recording'):
            for healthy in (True, False):
                B = Bench(L, P, range(plates), 'link', healthy); r = {}
                if case != 'normal': o = torch.arange(0, 280, 9, device='cuda'); fx = Effects(s, P.unit); gen = torch.Generator('cuda').manual_seed(0); B.raw[0, o] = fx.broken(B.raw[0, o], torch.zeros_like(o), gen); B.reason = torch.stack([Check(s['bad_readings'], P.unit)(B.raw[i], B.base[i] if healthy else None, torch.arange(280, device='cuda')) for i in range(plates)])
                for past in (1, 5, 10, 29):
                    z = Scans(B, range(plates)); order = np.stack([rng.permutation(280) for _ in range(plates)]); [z.acquire(order[:, k]) for k in range(past)]; z.maps(); d, e, gain, t_fast, t_slow = [], [], [], 0., 0.
                    for i in range(plates):
                        o = [int(v) for v in order[i, past:past+16] if not int(B.reason[i, v])]; H = z.good[i]; at = torch.tensor([i], device='cuda'); truth = smooth_truth(B.defects[i]); torch.cuda.synchronize(); t = time.time(); a, now_ = z.what_if(i, o, truth); torch.cuda.synchronize(); t_fast += time.time()-t
                        if H: _, _, (obs, _) = z.inputs(at, [H+o], z.numbers(i)); fast = L.one_more(L.shares(obs), len(H))
                        for j, q in enumerate(o):
                            given = z.numbers(i) if H else None; _, _, (one, _) = z.inputs(at, [H+[q]], given); m = draw_maps(L.models, one); again = m
                            if H: d.append(max(float((m[k][0]-fast[k][j]).abs().max()) for k in m)); _, _, (one, _) = z.inputs(at, [H+[q]]); again = draw_maps(L.models, one)
                            e.append(float(truth.score(truth.sums_of_maps(again['probability'], again['loss']))[0]-now_)); gain.append(float(a[j]))
                    r[past] = dict(kept_against_normal_largest_map_difference=max(d) if d else None, gain_median_size=float(np.median(np.abs(e))), gain_error_median=float(np.median(np.abs(np.array(e)-gain))), gain_correlation=float(np.corrcoef(e, gain)[0, 1])); g.check()
                out[f"{case}, {'with' if healthy else 'without'} healthy scan"] = r; print(case, healthy, json.dumps(r), flush=True)
    save_json(RESULTS/'check_adaptive_link.json', dict(kind='ARTIFICIAL - NOT REALISTIC', plates=plates, results=out))


def gaps(batches=40):
    """The same examples with and without hidden sections: what else changes in the difference between the scans, outside the hidden sections?"""
    with Guard(load_settings(), 'edges of hidden sections') as g:
        P = Pool(Store(SETS+'made-up-300'), range(60), 60); s, s0 = switched(load_settings(), 'CD'), switched(load_settings(**{'D.blocked_recordings': 0.}), 'CD'); prep = Prepare(fit_scale(P, s, 20), s, False); e, moved = [], []
        for k in range(batches):
            (a, z), (c, y) = ((B(np.random.default_rng(k), torch.Generator('cuda').manual_seed(k))[0]['signals'], B.last) for B in (Batches(P, prep, s), Batches(P, prep, s0))); q = z['blocked'] & z['has'][:, None] & ~z['hurt']; moved += ((z['late']-y['late']).abs()*1e6).tolist()
            if q.any(): u, v = a[q][:, 1], c[q][:, 1]; e += (((u-v)*(u != 0)).norm(dim=1)/v.norm(dim=1)).tolist()
            g.check()
    r = dict(kind='ARTIFICIAL - NOT REALISTIC', recordings=len(e), wrong_signal_against_all_that_is_left_after_subtracting=dict(median=float(np.median(e)), worst_twentieth=float(np.quantile(e, .95))), trigger_estimate_moved_us=dict(median=float(np.median(moved)), largest=max(moved))); save_json(RESULTS/'check_hidden_sections.json', r); print(json.dumps(r, indent=1))


if __name__ == '__main__': main({'gaps': gaps, 'link': link, 'examples': examples, 'bad': bad, 'speed': speed}[sys.argv[1]])
