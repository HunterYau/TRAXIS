"""OPTIONAL, exploratory, after the final tests. Nothing here changes a frozen model or uses a final test plate again.

  python -B -m rehearsal.optional five                  1. MEMORIZATION of all 5 physics-simulated plates with P1's 35 recordings
  python -B -m rehearsal.optional seeds                 2. two more adaptive AI seeds from the same labels, on validation plates
  python -B -m rehearsal.optional fewer --plates 50     3. reconstruction with fewer training plates (also 100), on validation plates"""
import argparse
import json
import time

import numpy as np
import torch

from adaptive_ai.compare import interval
from reconstruction_ai.model import ModelConfig, build_model
from reconstruction_ai.objectives import initialize_center_bias

from .common import Guard, OPT, OUT, RESULTS, clean, main, now, save_json, save_torch, seed_of
from .pick import curve, fit, geometry, link_up, load_selector, scan
from .plates import Plates, truth_maps
from .recon import MODEL, judge_split, loss_of, shared_scale, table, train
from .test1 import judge, physics_plates, verdict


def five(steps=4000, lr=1e-3):
    """Separate from every normal check: this mode accepts more than 2 plates, but its model file is marked and never used elsewhere."""
    with Guard('optional: memorize 5 physics-simulated plates') as g:
        scale = shared_scale(None); P = physics_plates('train', scale)[0]+physics_plates('test', scale)[0]
        for p in P: keep = torch.tensor([i for i, o in enumerate(p['options']) if OPT.tx[o] == 0], device='cuda'); p['obs'] = {k: (v[:, keep] if k != 'thickness_mm' else v) for k, v in p['obs'].items()}; assert len(keep) == 35
        torch.manual_seed(seed_of('five')); net = build_model(ModelConfig(**MODEL)).cuda(); initialize_center_bias(net); truth = torch.stack([truth_maps(p['defects']) for p in P]); obs = {k: torch.cat([p['obs'][k] for p in P]) for k in P[0]['obs']}; opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); w = steps//20; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i+1)/w, .01+.99*.5*(1+np.cos(np.pi*max(0, i-w)/(steps-w))))); t0 = time.time(); c = []
        for step in range(1, steps+1):
            net.train(); L, _ = loss_of(net, obs, truth); opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step(); g.check()
            if step % 250 == 0: c.append(dict(step=step, loss=float(L)))
        net.eval(); res = {p['name']: verdict(judge([net], p)[0]) for p in P}; save_torch(OUT/'optional/five.pt', dict(diagnostic='MEMORIZATION of 5 plates - never use for other tests', model=net.state_dict()))
        save_json(RESULTS/'optional_five.json', clean(dict(kind='MEMORIZATION OF ALL 5 PHYSICS-SIMULATED PLATES, P1 only, 35 recordings each', made=now(), seconds=time.time()-t0, plates=res, curve=c))); print(json.dumps(clean({k: (v['found'], v['false_alarms'], round(v['dice'], 3), v['targets_met'], [(round(d['centre_error_mm'], 1), round(d['diameter_error_percent'], 1), round(d['depth_error_mm'], 2)) for d in v['defects']]) for k, v in res.items()}), indent=1))


def seeds():
    for s in (1, 2): fit(f't_noranking_s{s}', s, dict(lr=3e-4, dropout=.2, weight_decay=.1, epochs=30, evaluate_every=3, patience=5, ranking=0))
    from adaptive_ai.methods import Random, Rule
    with Guard('optional: adaptive AI seeds') as g:
        link = link_up(); geo = geometry(); V = Plates('pick_validation'); idx = [i for i, d in enumerate(V.defects) if len(d)]; from .connect import encode_plates; enc = encode_plates(link, V, idx, 'seeds'); out = {}
        run = lambda p, r=1: curve([x for k in range(r) for x in scan(link, V, idx, p, 'all', guard=g, cache=enc, draw='seeds', repeats=[k]*len(idx))]).mean(1)
        base = run(Random(OPT, False), 10); out['random without reverses'] = float(base.mean()); out['uncertainty rule'] = float(run(Rule(geo)).mean())
        for n in ('t_noranking', 't_noranking_s1', 't_noranking_s2'): v = run(load_selector(n, geo)); out[n] = dict(score=float(v.mean()), versus_random=interval(v-base))
        save_json(RESULTS/'optional_seeds.json', clean(dict(plates='artificial validation plates (used for tuning), new noise', results=out))); print(json.dumps(clean(out), indent=1))


def fewer(n):
    """The first plates of the training set with the same mix: a tenth healthy, the rest 1, 2 and 3 defects."""
    f = OUT/f'artificial/train_{n}.pt'
    if not f.exists():
        z = torch.load(OUT/'artificial/train.pt', weights_only=True); k = [len(d) for d in z['defects']]; pick = sorted(i for c, m in ((0, n//10), (1, (n-n//10)//3), (2, (n-n//10)//3), (3, n-n//10-2*((n-n//10)//3))) for i in [j for j, q in enumerate(k) if q == c][:m]); assert len(pick) == n
        save_torch(f, dict(z, ids=[z['ids'][i] for i in pick], defects=[z['defects'][i] for i in pick], pair=[z['pair'][i] for i in pick], change=z['change'][pick].clone()))
    train(f'fewer_{n}', 0, split=f'train_{n}')
    with Guard(f'optional: check {n} plates') as g:
        out = {}
        for name in (f'fewer_{n}', 'm0'): L = link_up([name]); out[name] = table(judge_split(L, Plates('validation'), (10, 35, 70), ('all',), repeats=3, guard=g))
        save_json(RESULTS/f'optional_fewer_{n}.json', clean(dict(plates='40 artificial validation plates', results=out))); print({k: [(r['count'], round(r['found_share'], 3), round(r['score'], 3), round(r['centre_mm'], 1), round(r['diameter_mm'], 1), round(r['depth_mm'], 3)) for r in v] for k, v in out.items()})


if __name__ == '__main__': a = argparse.ArgumentParser(); a.add_argument('step', choices=('five', 'seeds', 'fewer')); a.add_argument('--plates', type=int, default=50); v = a.parse_args(); main({'five': five, 'seeds': seeds, 'fewer': lambda: fewer(v.plates)}[v.step])
