"""TEST 1: can the small model memorize the two physics-simulated training plates? A learning check, not evidence about new plates.

  python -B -m rehearsal.test1 run --name t1        train + check + diagnostics
Uses the project's own reader. Only `one-defect` and `two-defects` are read (S1, S2 and S1S3 are in the sealed test split)."""
import argparse
import json
import time

import numpy as np
import torch

from adaptive_ai.score import combine
from reconstruction_ai.data import Dataset
from reconstruction_ai.model import ModelConfig, build_model
from reconstruction_ai.objectives import initialize_center_bias
from reconstruction_ai.uncertainty import predict

from .common import CFG, Guard, KHZ, OPT, OUT, PHYSICS, RESULTS, clean, main, now, save_json, save_torch, sealed_ok, seed_of
from .connect import KEYS, Judge
from .plates import truth_maps
from .recon import MODEL, details, loss_of


def physics_plates(split='train', scale=None):
    """Plates of one split through reconstruction_ai's own loader. The test split stays closed until everything is frozen."""
    if split != 'train': sealed_ok()
    D = Dataset(PHYSICS); out = []
    if scale is None: scale, = D.fit_scales('per_frequency')
    for s in D.select(split):
        idx = [i for i, r in enumerate(s['records']) if r['valid']]; o = D.observe(s, idx, {**scale, 'domain': s['domain']}); opt = [int(np.flatnonzero((OPT.tx == r['tx']) & (OPT.rx == r['rx']) & (OPT.khz[OPT.freq]*1e3 == r['frequency_hz']))[0]) for r in (s['records'][i] for i in idx)]
        out.append(dict(id=s['id'], name=s['id'].split(':')[1], defects=[(*np.array(q['center_m'])*1e3, q['diameter_m']*1e3, q['depth_m']*1e3) for q in s['defects']], options=opt, obs={k: o[k].cuda() for k in ('signals', 'context', 'observed', 'thickness_mm')}))
    return out, scale


def maps(models, obs): p = predict(models, obs); return dict(zip(KEYS, (p['footprint'][:, 0], p['depth_mm'][:, 0], p['conditional_depth_mm'][:, 0], p['total_variance_mm2'][:, 0])))


def change(obs, kind, seed=0):
    """Diagnostic inputs. Channel 0 = full signal, 1 = change."""
    o = {k: v.clone() for k, v in obs.items()}; x, c = o['signals'], o['context']; m = x.shape[1]
    if kind == 'full signal only': x[:, :, 1] = 0; c[..., 10] = 0                                  # flagged as "no healthy recording"
    elif kind == "defect's change only": x[:, :, 0] = 0
    elif kind == 'healthy input': return o | dict(signals=torch.stack([x[:, :, 0]-x[:, :, 1]*o.pop('ratio'), torch.zeros_like(x[:, :, 1])], 2))
    elif kind.endswith('recordings') and kind[0].isdigit():
        n = int(kind.split()[0]); i = torch.tensor(np.random.default_rng(seed_of('test1', n, seed)).permutation(m)[:n], device=x.device); o = dict(o, signals=x[:, i], context=c[:, i], observed=o['observed'][:, i])
    o.pop('ratio', None); return o


def judge(models, plate, kind='all 70 recordings', seed=0):
    obs = change(plate['obs'], kind, seed); m = maps(models, obs); J = Judge(plate['defects']); r = J(m); return dict(plate=plate['name'], defects=len(plate['defects']), input=kind, repeat=seed, **r, **details(J, m, 0), score=float(combine(CFG, np.array(r['errors'])))), m


def verdict(r):
    """Every target for every defect."""
    t = [dict(true=d['true'], found=d['found'], centre_error_mm=float(np.hypot(d['found'][0]-d['true'][0], d['found'][1]-d['true'][1])), diameter_error_percent=100*(d['found'][2]/d['true'][2]-1), depth_error_mm=d['found'][3]-d['true'][3]) for d in r['matched']]
    return dict(found=f"{len(t)} of {r['defects']}", false_alarms=r['facts'][2], dice=1-r['errors'][1], defects=t, targets_met=dict(found=len(t) == r['defects'], no_false_alarms=r['facts'][2] == 0, centre=len(t) == r['defects'] and all(d['centre_error_mm'] <= 3 for d in t), diameter=len(t) == r['defects'] and all(abs(d['diameter_error_percent']) <= 10 for d in t), dice=1-r['errors'][1] >= .8, depth=len(t) == r['defects'] and all(abs(d['depth_error_mm']) <= .2 for d in t)), all_met=r['met'])


def run(name, steps, lr, seed=0, model=None):
    with Guard(f'test 1 {name}') as g:
        P, scale = physics_plates(); ratio = torch.tensor([[r['change_rms']/r['signal_rms'] for r in scale['per_frequency']]], device='cuda', dtype=torch.float32)
        for p in P: p['obs']['ratio'] = ratio[0, torch.tensor(OPT.freq[p['options']], device='cuda')][None, :, None]
        torch.manual_seed(seed_of('test1', seed)); mc = ModelConfig(**{**MODEL, **(model or {})}); net = build_model(mc).cuda(); initialize_center_bias(net); truth = torch.stack([truth_maps(p['defects']) for p in P]); obs = {k: torch.cat([p['obs'][k] for p in P]) for k in ('signals', 'context', 'observed', 'thickness_mm')}
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); w = steps//20; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i+1)/w, .01+.99*.5*(1+np.cos(np.pi*max(0, i-w)/(steps-w))))); curve = []; t0 = time.time(); first = None
        for step in range(1, steps+1):
            net.train(); L, _ = loss_of(net, obs, truth); opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
            if step % 10 == 0: g.check()
            if step % 100 == 0 or step == steps:
                rows = [judge([net], p)[0] for p in P]; curve.append(dict(step=step, loss=float(L), seconds=time.time()-t0, found=[len(r['matched']) for r in rows], false=[r['facts'][2] for r in rows], dice=[1-r['errors'][1] for r in rows], all_targets=[r['met'] for r in rows])); first = first or (step if all(r['met'] for r in rows) else None)
                if step % 500 == 0: print(clean(curve[-1]), flush=True)
        net.eval(); res = dict(kind='MEMORIZATION OF 2 PHYSICS-SIMULATED PLATES', name=name, plates=[p['id'] for p in P], seed=seed, steps=steps, lr=lr, model_config=vars(mc), started=now(), first_step_with_all_targets_met=first, seconds=time.time()-t0, plates_result={}, diagnostics={}, curve=curve, status='completed'); keep = {}
        for p in P: r, m = judge([net], p); res['plates_result'][p['name']] = verdict(r); keep[p['name']] = {k: v[0].half().cpu() for k, v in m.items()}
        kinds = [('full signal only', 1), ("defect's change only", 1), ('healthy input', 1), ('35 recordings', 10), ('17 recordings', 10), ('3 recordings', 10)]
        for k, n in kinds:
            R = [judge([net], p, k, s) for p in P for s in range(n)]; res['diagnostics'][k] = {p['name']: dict(repeats=n, found_share=float(np.mean([len(r['matched'])/r['defects'] for r, _ in R if r['plate'] == p['name']])), false_alarms=float(np.mean([r['facts'][2] for r, _ in R if r['plate'] == p['name']])), dice=float(np.mean([1-r['errors'][1] for r, _ in R if r['plate'] == p['name']])), score=float(np.mean([r['score'] for r, _ in R if r['plate'] == p['name']]))) for p in P}; keep[k] = {p['name']: {q: v[0].half().cpu() for q, v in next(m for r, m in R if r['plate'] == p['name']).items()} for p in P}
        avg = truth[:, :2].mean(0); guess = dict(probability=avg[:1], loss=avg[1:2], depth=torch.where(avg[:1] > 0, avg[1:2]/avg[:1].clamp_min(1e-9), 0.), variance=avg[1:2]*0); res['diagnostics']['always the average training map'] = {}
        for p in P: J = Judge(p['defects']); r = J(guess); res['diagnostics']['always the average training map'][p['name']] = dict(found_share=1-r['facts'][1]/len(p['defects']), false_alarms=r['facts'][2], dice=1-r['errors'][1], score=float(combine(CFG, np.array(r['errors']))))
        save_torch(OUT/f'test1/{name}.pt', dict(diagnostic='memorization', model=net.state_dict(), model_config=vars(mc), scale=json.dumps(scale), provenance=json.dumps(dict(training_groups=res['plates'])))); save_torch(OUT/f'test1/{name}_maps.pt', keep); save_json(RESULTS/f'test1_{name}.json', clean(res)); print(json.dumps(clean({k: res[k] for k in ('plates_result', 'diagnostics', 'first_step_with_all_targets_met', 'seconds')}), indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('step', choices=('run',)); a.add_argument('--name', default='t1'); a.add_argument('--steps', type=int, default=3000); a.add_argument('--lr', type=float, default=1e-3); a.add_argument('--seed', type=int, default=0); v = a.parse_args(); main(lambda: run(v.name, v.steps, v.lr, v.seed))
