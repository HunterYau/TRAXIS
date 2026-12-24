"""TEST 2: how good are the reconstruction models on new ARTIFICIAL plates?

  python -B -m rehearsal.test2 plan                      writes down what counts as useful, before testing
  python -B -m rehearsal.test2 check --split validation  the same evaluation on validation plates (may be repeated)
  python -B -m rehearsal.test2 final                     the one run on the 60 test plates"""
import argparse
import json

import numpy as np
import torch

from adaptive_ai.compare import interval
from adaptive_ai.score import SmoothTruth, combine

from .common import CFG, Guard, OUT, RESULTS, clean, main, now, plain, save_json, save_torch
from .connect import Judge, encode_plates
from .pick import link_up, models_used
from .plates import Plates
from .recon import COUNTS, MODEL, OPTIONS, details, judge_split, recording_order, show, table

PLAN = RESULTS/'test2_plan.json'; USEFUL = dict(senders='all', recordings=35, more_defects_found=.30, higher_score=.15)


def plan():
    if PLAN.exists(): print('already written'); return
    save_json(PLAN, dict(written=now(), useful_if='with 35 recordings from all senders, on damaged artificial test plates, the models find at least 30 percentage points more defects than the average guess AND their map score is at least 0.15 higher, with a 95% interval across plates above 0', numbers=USEFUL, average_guess="the training plates' mean defect probability and mean material loss, the same map for every plate", counts=COUNTS, random_choices_of_recordings_per_plate=3, models=models_used(), predicted_range='depth +- 1.645 x predicted spread (should hold the true depth 90% of the time)'))


def guess_rows(link, P):
    rows = []
    for i in range(len(P)): J = Judge(P.defects[i]); S = SmoothTruth(CFG, P.defects[i], 'cuda'); m = link.maps_of([[]], None, [[]], [True]); rows.append(dict(plate=P.ids[i], index=i, defects=len(P.defects[i]), senders='average guess', repeat=0, count=0, smooth=float(S.score(S.sums_of_maps(m['probability'], m['loss']))[0]), **J(m), **details(J, m, 0)))
    return rows


def versus(rows, guess, mode, n):
    """Paired per plate: model minus average guess on damaged plates."""
    g = {r['plate']: r for r in guess if r['defects']}; by = {}; [by.setdefault(r['plate'], []).append(r) for r in rows if r['defects'] and r['senders'] == mode and r['count'] == n]; sc = lambda r: float(combine(CFG, np.array(r['errors']))); fd = lambda r: len(r['matched'])/r['defects']
    return {k: interval([np.mean([f(r) for r in by[p]])-f(g[p]) for p in sorted(by)]) for k, f in (('score', sc), ('defects_found', fd), ('smooth_score', lambda r: r['smooth']))}


def uncertainty(rows):
    """Is the error larger where the models are less sure, and does the predicted range hold the true depth?"""
    from scipy.stats import spearmanr
    out = {}
    for n in COUNTS:
        M = [d for r in rows if r['senders'] == 'all' and r['count'] == n for d in r['matched']]
        if len(M) < 10: continue
        e = np.array([abs(d['found'][3]-d['true'][3]) for d in M]); s = np.array([d['depth_sd'] for d in M]); q = np.argsort(s); k = len(q)//2; P = [r for r in rows if r['senders'] == 'all' and r['count'] == n and r['defects']]
        out[n] = dict(defects=len(M), true_depth_inside_90_percent_range=float((e <= 1.645*s).mean()), true_depth_inside_68_percent_range=float((e <= s).mean()), median_predicted_spread_mm=float(np.median(s)), depth_error_surer_half=float(e[q[:k]].mean()), depth_error_less_sure_half=float(e[q[k:]].mean()), rank_correlation_defects=float(spearmanr(s, e)[0]), rank_correlation_plates_map_error=float(spearmanr([r['sd_map'] for r in P], [r['loss_map_error_mm'] for r in P])[0]))
    return out


def cell_uncertainty(link, P, n=35):
    """Per map cell: average depth-map error among the 1% most unsure cells, the next 9%, and the rest."""
    acc = np.zeros((3, 2))
    for i in [i for i, d in enumerate(P.defects) if len(d)]:
        enc, _ = encode_plates(link, P, [i]); o = recording_order(P.ids[i], 'all')[:n]; m = link.maps_of([o], enc, [o], [True]); e = (m['loss'][0].cpu()-torch.tensor(Judge(P.defects[i]).truth.loss)).abs().flatten().numpy(); q = np.argsort(-m['variance'][0].cpu().flatten().numpy()); c = len(q)
        for j, (a, b) in enumerate(((0, c//100), (c//100, c//10), (c//10, c))): acc[j] += e[q[a:b]].sum(), b-a
    return dict(zip(('most unsure 1% of cells', 'next 9%', 'other 90%'), (acc[:, 0]/acc[:, 1]).tolist()))


def pairs(rows, P, n=35):
    """Hard cases: small and deep against wide and shallow, same place, same volume or same echo strength."""
    got = {}
    for r in rows:
        if r['senders'] == 'all' and r['count'] == n and P.pair[r['index']]: got.setdefault(P.pair[r['index']], {}).setdefault(r['index'], []).append(r)
    out = []
    for name, two in got.items():
        f = {i: [d for r in q for d in r['matched']] for i, q in two.items()}; t = {i: P.defects[i][0].tolist() for i in two}; a, b = sorted(two, key=lambda i: t[i][3]); m = lambda i, k: float(np.mean([d['found'][k] for d in f[i]])) if f[i] else None
        out.append(dict(pair=name, shallow_true=t[a], deep_true=t[b], shallow_found=[m(a, 2), m(a, 3)], deep_found=[m(b, 2), m(b, 3)], both_found=bool(f[a] and f[b]), deeper_one_recognised=bool(f[a] and f[b] and m(b, 3) > m(a, 3)), wider_one_recognised=bool(f[a] and f[b] and m(a, 2) > m(b, 2))))
    return out


def evaluate(split, name, guard, each_model=True):
    link = link_up(); P = Plates(split); g = guess_rows(link, P); rows = judge_split(link, P, repeats=3, guard=guard); t = table(rows); show(t); out = dict(plates=split, kind='ARTIFICIAL - NOT REALISTIC', made=now(), models=models_used(), models_hash=link.source, weights=sum(p.numel() for p in link.models[0].parameters()), average_guess=table(g)[0], results=t)
    out['versus_average_guess'] = {m: {n: versus(rows, g, m, n) for n in COUNTS if n <= OPTIONS[m].sum()} for m in OPTIONS}; out['unavailable'] = 'P1 only has 35 recordings and P1 and P2 have 70, so P1 at 70 does not exist'
    out['by_defects'] = {k: table([r for r in rows if r['defects'] == k and r['senders'] == 'all']) for k in (1, 2, 3)}; out['by_size'] = by_size(rows, P); out['uncertainty'] = uncertainty(rows); out['uncertainty_cells'] = cell_uncertainty(link, P); out['hard_pairs'] = pairs(rows, P)
    if each_model and len(link.models) > 1:
        out['single_models'] = {}
        for n, m in zip(models_used(), list(link.models)): L = link_up([n]); out['single_models'][n] = [r for r in table(judge_split(L, P, (10, 35, 70), ('all',), guard=guard)) if r['count']]
    v = out['versus_average_guess']['all'][35]; out['useful'] = bool(v['defects_found']['difference'] >= USEFUL['more_defects_found'] and v['score']['difference'] >= USEFUL['higher_score'] and v['score']['low'] > 0); print('useful:', out['useful'], v)
    keep = {}
    for i in range(len(P)): enc, _ = encode_plates(link, P, [i]); o = recording_order(P.ids[i], 'all')[:35]; m = link.maps_of([o], enc, [o], [True]); keep[P.ids[i]] = {k: m[k][0].half().cpu() for k in ('probability', 'loss', 'variance')}
    save_torch(OUT/f'test2/{name}_maps.pt', keep); (OUT/f'test2/{name}_rows.jsonl').write_text('\n'.join(json.dumps(clean(r)) for r in rows+g)); save_json(RESULTS/f'test2_{name}.json', clean(out)); return out


def by_size(rows, P):
    """Found share and errors by true size and depth, 35 recordings from all senders."""
    out = {}
    for a, b in ((10, 20), (20, 30), (30, 40.01)):
        for z, w in ((.5, 1.25), (1.25, 2.01)):
            ok = lambda t: a <= t[2] < b and z <= t[3] < w; R = [r for r in rows if r['senders'] == 'all' and r['count'] == 35 and r['defects']]; n = sum(ok(t) for r in R for t in P.defects[r['index']]); M = [d for r in R for d in r['matched'] if ok(d['true'])]
            if n: out[f'{a}-{int(b)} mm wide, {z}-{round(w, 2)} mm deep'] = dict(defects=n//3, found_share=len(M)/n, diameter_error_mm=float(np.mean([abs(d['found'][2]-d['true'][2]) for d in M])) if M else None, depth_error_mm=float(np.mean([abs(d['found'][3]-d['true'][3]) for d in M])) if M else None)
    return out


def final():
    if not PLAN.exists(): raise SystemExit('write the plan first')
    if (RESULTS/'test2_final.json').exists(): raise SystemExit('the test plates were already used once')
    with Guard('test 2 final') as g: evaluate('test', 'final', g)


def check(split):
    if split not in ('train', 'validation'): raise SystemExit('only training or validation plates')
    with Guard('test 2 check') as g: evaluate(split, f'check_{split}', g)


if __name__ == '__main__': a = argparse.ArgumentParser(); a.add_argument('step', choices=('plan', 'check', 'final')); a.add_argument('--split', default='validation'); v = a.parse_args(); main({'plan': plan, 'final': final, 'check': lambda: check(v.split)}[v.step])
