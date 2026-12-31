"""Trains several models side by side on exactly the same batches (A and B of one seed; or the two trials of B). Settings, batches, corrections, loss, optimizer and learning plan are those of the main AI's programs (fit.py). Can be stopped at any time and continues."""
from . import safe  # noqa: F401, first: nothing can be written elsewhere
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from reconstruction_ai.large.core import Guard, digest, load_settings, now, save_json, save_torch, seed_of
from reconstruction_ai.large.examples import Batches
from reconstruction_ai.large.fit import fit_left, fit_scale, loss_of, more_often, optimizer_for
from reconstruction_ai.large.prepare import Prepare
from reconstruction_ai.large.retrain import condition
from reconstruction_ai.large.score import judge
from reconstruction_ai.large.store import Pool, Store, used_plates
from reconstruction_ai.objectives import initialize_center_bias

from .model import build, config_of, weights

HOURS = 8.; PLATES = safe.HOME/'TRAXIS-ai/plates'; SMALL = 'all small'; COUNTS = (10, 35, 70)


def guard(task): s = load_settings(safe.COPIES/'settings.json'); s['limits']['gpu_hours'] = HOURS; return Guard(s, task, safe.RESULTS/'gpu_ledger.jsonl')


def settings_for(steps, seed):
    """The frozen settings of the main AI, but a fresh start: no finished AI as the beginning, and the learning rate of its first training."""
    z = torch.load(safe.COPIES/'reconstruction_tuned.pt', map_location='cpu', weights_only=True); s = json.loads(z['settings']); own = load_settings(safe.COPIES/'settings.json'); s['limits'] = own['limits']; t = s['training']; t.pop('start_from'); t.update(steps=steps, lr=own['training']['lr'], seed=seed); return s, z['model_config']


def plates(S, n=48):
    """The 48 plates of the learning curves and the trials: from the 483 adaptive training plates, spread evenly."""
    from reconstruction_ai.large.adaptive import balanced
    a = S.part('adaptive_training'); return [a[i] for i in balanced([np.array(S.plates[i]['defects']).reshape(-1, 4) for i in a], n)]


def curve_point(nets, prep, V, s, g, ranges):
    out = {}
    for k, net in nets.items(): net.eval(); R = judge([net], prep, V, s, ('real life',), COUNTS, ('all',), 1, g, differences=condition(SMALL, ranges)); out[k] = dict(score=float(np.mean([r['score'] for r in R])), found=100*float(np.mean([f for r in R for f in r['found']])), false_per_100=100*float(np.mean([r['facts'][2] for r in R]))); net.train()
    return out


def train(g, folder, name, configs, steps, seed, check_every, folder_results, some=None):
    """configs {name of the model: its settings}. -> {name: file}. some: only a few plates (tiny test)."""
    files = {k: Path(folder)/f'{k}.pt' for k in configs}; live = Path(folder)/f'{name}.live.pt'
    if all(f.exists() for f in files.values()): print(name, 'is trained already', flush=True); return files
    S = Store(PLATES); a = S.part('reconstruction_training')[:some]; s, _ = settings_for(steps, seed); c = s['training']; held = plates(S)[:some]; assert not set(a) & set(held); stamp = digest(s, configs, used_plates(S, a), used_plates(S, held)); ranges = load_settings(safe.COPIES/'settings.json')['differences']
    P = Pool(S, a, c['plates_on_gpu'], seed=seed); V = Pool(S, held, len(held)); scale = fit_scale(P, s); P.show_more(more_often(S, a, s)); nets = {}
    for k, q in configs.items(): torch.manual_seed(seed_of('model', seed)); nets[k] = build(q).cuda(); initialize_center_bias(nets[k])
    O = {k: optimizer_for(n, s) for k, n in nets.items()}; rng = np.random.default_rng(seed_of('batches', seed)); gen = torch.Generator('cuda').manual_seed(seed_of('noise', seed)); step, curve, spent, t0 = 0, [], 0., time.time()
    if live.exists():
        z = torch.load(live, map_location='cpu', weights_only=False)
        if z['stamp'] != stamp: raise SystemExit(f'{live} was made with other settings')
        for k in nets: nets[k].load_state_dict(z['models'][k]); O[k][0].load_state_dict(z['opt'][k]); O[k][1].load_state_dict(z['sched'][k])
        P.resume(z['pool']); rng.bit_generator.state = z['rng']; gen.set_state(z['gen']); torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state(z['cuda']); scale, step, curve, spent = z['scale'], z['step'], z['curve'], z['spent']; print(name, 'continues at step', step, flush=True)
    prep = Prepare(scale, s, True); prep.limits = fit_left(P, s, prep); B = Batches(P, prep, s); total = {k: torch.zeros((), device='cuda') for k in nets}; took = {k: 0. for k in nets}; n = 0
    def keep(): save_torch(live, dict(stamp=stamp, models={k: v.state_dict() for k, v in nets.items()}, opt={k: v[0].state_dict() for k, v in O.items()}, sched={k: v[1].state_dict() for k, v in O.items()}, pool=P.state(), rng=rng.bit_generator.state, gen=gen.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), scale=scale, step=step, curve=curve, spent=spent+time.time()-t0))
    def report(status): save_json(Path(folder_results)/f'train_{name}.json', dict(name=name, status=status, steps=steps, steps_done=step, seed=seed, seconds=round(spent+time.time()-t0), weights={k: weights(v) for k, v in nets.items()}, configs=configs, training=c, plates=len(a), curve_plates=used_plates(S, held), curve=curve, made=now()))
    try:
        while step < steps:
            obs, maps = B(rng, gen, step/steps)
            for k, net in nets.items():
                L = loss_of(net, obs, maps)[0]; o, sched = O[k]; o.zero_grad(set_to_none=True); L.backward(); norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                if not torch.isfinite(norm): raise ArithmeticError(f'{k} broke at step {step}')
                o.step(); sched.step(); total[k] += L.detach()
            step += 1; n += 1; P.exchange(c['new_plates_per_step'])
            if step % 10 == 0: g.check()
            if step % check_every == 0 or step == steps:
                loss = {k: float(v/n) for k, v in total.items()}; [v.zero_() for v in total.values()]; n = 0; curve.append(dict(step=step, loss=loss, held=curve_point(nets, prep, V, s, g, ranges))); keep(); report('running'); print(name, step, {k: (round(loss[k], 3), {q: round(v, 3) for q, v in curve[-1]['held'][k].items()}) for k in nets}, f'{spent+time.time()-t0:.0f} s, GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB', flush=True)
        for k, net in nets.items(): save_torch(files[k], dict(model={q: v.cpu() for q, v in net.state_dict().items()}, model_config=configs[k], scale=json.dumps(scale), settings=json.dumps(s), left_over_limits=json.dumps(prep.limits), provenance=json.dumps(dict(name=k, seed=seed, steps=steps, fresh=True, trained_on=used_plates(S, a), made=now()))))
        report('completed'); return files
    except BaseException as e: keep(); report(f'{type(e).__name__}: {e}'); raise


def load(file, device='cuda'):
    """-> frozen model, preparation with its own signal scales, settings"""
    z = torch.load(file, map_location='cpu', weights_only=True); net = build(z['model_config']).to(device); net.load_state_dict(z['model']); s = json.loads(z['settings']); p = Prepare(json.loads(z['scale']), s, True, device); p.limits = json.loads(z['left_over_limits']) if 'left_over_limits' in z else json.loads(z['provenance']).get('left_over_limits', {}); return net.eval().requires_grad_(False), p, s
