"""Collect sample points in practice scans, label every option, and train the selector. Training plates only; validation plates
are used for early stopping (fixed subset) and choosing the final model (all of them).

  python -B -m adaptive_ai.train collect --round 0
  python -B -m adaptive_ai.train fit --rounds 0 --seed 0 --name first
  python -B -m adaptive_ai.train collect --round 1 --model first          (DAgger: scans the selector chose itself)
  python -B -m adaptive_ai.train fit --rounds 0 1 --seed 0 --name dagger
Rounds may also have names. Version 2 (followup.sh) uses them, with --splits, --start 0 (no fixed start), --no-reverses and --no-symmetry.
Finished parts are saved as they are made; run the same command again to continue after a stop."""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from .engine import Scans, overconfident, run
from .guard import Guard, Stop
from .methods import Random, Rule, load_design
from .options import OptionTester
from .rule import Geometry
from .score import SmoothTruth, Truth, combine
from .selector import Inputs, Net, Scale, Selector, load, save, standardize, summary, training_limits
from .setup import HERE, build_options, load_config, seed_of, symmetries
from .world import Bank, make_split, option_recordings, recordings

RUNS = HERE/'runs'; DESIGN = HERE/'results/design.json'
TRAIN = dict(epochs=60, batch=64, lr=1e-3, weight_decay=1e-2, dropout=.1, ranking=1., temperature=.5, tie=.1, evaluate_every=4, patience=4,
             # each of these can be switched off
             use_rotations=True, use_missing_sensors=True, behaviours=['random', 'start+random', 'rule', 'fixed list'], miscalibrated_uncertainty=False)


def tag(v): return int(v) if v.isdigit() else v


def atomic(obj, path): path.parent.mkdir(parents=True, exist_ok=True); torch.save(obj, path.with_suffix('.tmp')); os.replace(path.with_suffix('.tmp'), path)


def policy_for(name, opt, geo, start_length, model=None):
    start = load_design(opt, DESIGN, start_length)
    return {'random': lambda: Random(opt, reverses=True), 'start+random': lambda: Random(opt, start=start), 'rule': lambda: Rule(geo, start), 'fixed list': lambda: load_design(opt, DESIGN), 'selector': lambda: load_spec(model, opt, geo)[0]}[name]()


def load_spec(spec, opt, geo):
    """'NAME' or 'NAME+blocked' (the same selector, but it can't choose reverses). Uses the fixed start the selector was trained with."""
    name, _, flag = spec.partition('+'); s, meta = load(RUNS/f'models/{name}.pt', geo); s.start = load_design(opt, DESIGN, meta['start_length'])
    if flag not in ('', 'blocked'): raise ValueError(spec)
    if flag: s.reverses = 'blocked'
    return s, meta


def missing_for(rng, opt, b, on=True):
    """Some training scans have 1-2 missing sensors or a few missing recordings."""
    sensors = np.zeros((b, len(opt.sensors)), bool); av = np.ones((b, opt.n), bool)
    for i in range(b):
        if on and rng.random() < .3: sensors[i, rng.permutation(len(opt.sensors))[:1+(rng.random() < .25)]] = True
        lost = rng.permutation(opt.n)[:rng.integers(5, 40)] if on and rng.random() < .2 else []
        av[i] = opt.available(np.flatnonzero(sensors[i]), lost)
    return sensors, av


def collect(round_, model=None, start_length=2, seconds=None, splits=('train',)):
    cfg = load_config(); opt = build_options(cfg); names = ['selector', 'selector'] if model else TRAIN['behaviours']; folder = RUNS/f'states/{round_}'; draws = cfg['option_test']['noise_draws']; plates = [p for s in splits for p in make_split(cfg, opt, s)]; low = 1 if start_length else 0
    if any(not s.startswith('train') for s in splits): raise ValueError('only training plates')
    if all((folder/f'{r}-{j:04d}.pt').exists() for r in range(len(names)) for j in range(0, len(plates), 16)): print('already complete'); return True
    with Guard(cfg, f'collect round {round_}', reserve=1800) as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); inputs = Inputs(geo); T = OptionTester(bank); order = np.random.default_rng(seed_of('collect', round_)).permutation(len(plates)); done = 0
        for r, name in enumerate(names):
            for j in range(0, len(plates), 16):
                path = folder/f'{r}-{j:04d}.pt'
                if path.exists(): continue
                if seconds and g.elapsed() > seconds: print('time slice used; run again to continue', flush=True); return False
                group = [plates[i] for i in order[j:j+16]]; b = len(group); rng = np.random.default_rng(seed_of('collect', round_, r, j)); sensors, av = missing_for(rng, opt, b, TRAIN['use_missing_sensors']); pol = policy_for(name, opt, geo, start_length, model)
                points = sorted({int(rng.integers(a, z)) for a, z in ((low, 5), (5, 12), (12, 25), (25, 50))}); hidden = np.stack([recordings(cfg, opt, p, ('train', round_, r)) for p in group]); s = Scans(bank, group, hidden, av, sensors)
                if hasattr(pol, 'repeats'): pol.repeats = [seed_of(round_, r)]*b
                if hasattr(pol, 'reset'): pol.reset(group, [0]*b)
                smooth = [SmoothTruth(cfg, p.defects, 'cuda') for p in group]; parts = []
                for k in range(points[-1]+1):
                    g.check()
                    if k in points:
                        x = inputs(s.view(change=overconfident if TRAIN['miscalibrated_uncertainty'] and rng.random() < .3 else None)); gain, base, spread = [], [], []
                        for i, p in enumerate(group):
                            y = torch.tensor(option_recordings(cfg, opt, p, draws, (round_, r, k)), device='cuda'); d, now = T.improvements(s.logw[i], smooth[i].sums_of_atoms(bank), smooth[i], y, k); gain.append(d.mean(0)); base.append(now); g.check()
                        parts.append(dict(image=x['image'].half().cpu(), facts=x['facts'].cpu(), globals=x['globals'].cpu(), ok=x['ok'].cpu(), gain=torch.stack(gain).cpu(), base=torch.stack(base).cpu(), summary=summary(x).cpu(), count=torch.full((b,), k)))
                    if k < points[-1]: s.acquire(pol(s.view(getattr(pol, 'needs_maps', True))))
                atomic(dict({key: torch.cat([q[key] for q in parts]) for key in parts[0]}, plate=[p.id for p in group]*len(points), behaviour=name), path); done += 1; print(f'{name} {j}: {len(points)*b} sample points, {g.elapsed():.0f} s', flush=True)
    return True


def refresh_rule(geo, d):
    """Recomputes the rule's ranking inside the stored states with the current rule settings."""
    from .rule import combine_rule
    first = torch.tensor([int(np.flatnonzero(geo.opt.und == u)[0]) for u in range(140)])
    for i in range(0, len(d['count']), 512):
        u = d['image'][i:i+512, 3].float().to(geo.device).reshape(-1, 4096).clamp_min(0); over = torch.expm1(d['facts'][i:i+512, first, 1].to(geo.device)); r = combine_rule(geo, u**geo.cfg['rule']['focus'] @ geo.look.T, over).to(d['facts'].device); d['facts'][i:i+512, :, 0] = standardize(r, d['ok'][i:i+512])


def load_states(rounds, geo, no_reverses=False):
    """no_reverses: the reverse of a finished measurement counts as unavailable, so nothing is learned about it."""
    files = [f for r in rounds for f in sorted((RUNS/f'states/{r}').glob('*.pt'))]; keys = ('image', 'facts', 'globals', 'ok', 'gain', 'summary', 'count'); d = {}; at = 0; plates = []
    sizes = [len(torch.load(f, weights_only=True, mmap=True)['count']) for f in files]
    for f, n in zip(files, sizes):                       # filled in place, so nothing is held twice in RAM
        p = torch.load(f, weights_only=True, mmap=True); plates += p['plate']
        for k in keys: d.setdefault(k, torch.empty(sum(sizes), *p[k].shape[1:], dtype=p[k].dtype, device='cpu' if k in ('count', 'summary') else geo.device))[at:at+n] = p[k]
        at += n
    if no_reverses: d['ok'] &= d['facts'][..., 4] < .5
    d['plate'] = plates; refresh_rule(geo, d)
    bad = {i.split('-')[0] for i in d['plate']}-{'train', 'train_b', 'train_c'}
    if bad: raise ValueError(f'training states from other splits: {bad}')
    keep = (d['ok'].sum(1) >= 2).cpu()
    return d if keep.all() else {k: (v[keep.to(v.device)] if torch.is_tensor(v) else [i for i, t in zip(v, keep) if t]) for k, v in d.items()}


def loss_fn(pred, target, ok, cfg=TRAIN):
    """Huber loss on the improvement of each option plus a listwise ranking loss. Every sample point counts equally.

    Targets are signed. For the ranking, values closer than `tie` typical sizes are treated as equal."""
    n = ok.sum(1).clamp_min(1); huber = (torch.where(ok, F.huber_loss(pred, target, reduction='none'), 0.).sum(1)/n)
    t = torch.where(ok, torch.round(target/cfg['tie'])*cfg['tie'], -torch.inf)/cfg['temperature']; q = torch.softmax(t, 1); lp = torch.log_softmax(torch.where(ok, pred, -torch.inf)/cfg['temperature'], 1)
    rank = (torch.where(ok, q*(torch.log(q.clamp_min(1e-12))-torch.where(ok, lp, 0.)), 0.)).sum(1); return (huber+cfg['ranking']*rank).mean(), huber.mean(), rank.mean()



def fit(rounds, seed, name, start_length=2, settings=None, final=True, no_reverses=False):
    c = {**TRAIN, **(settings or {})}; cfg = load_config(); opt = build_options(cfg); t0 = time.time(); history = []
    with Guard(cfg, f'fit {name}', reserve=1500) as g:
        torch.manual_seed(seed_of('fit', seed)); bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); start = load_design(opt, DESIGN, start_length); d = load_states(rounds, geo, no_reverses); n = len(d['count']); sc = Scale.fit(d['count'], d['facts'][..., 0], d['gain'], d['ok']); limits = training_limits(d['summary'])
        base, sd = sc.base(d['count'].numpy(), d['facts'][..., 0]); target = d['gain']/sd; net = Net(geo, dropout=c['dropout']).cuda(); size = sum(p.numel() for p in net.parameters()); optim = torch.optim.AdamW(net.parameters(), c['lr'], weight_decay=c['weight_decay']); steps = (n+c['batch']-1)//c['batch']
        sched = torch.optim.lr_scheduler.OneCycleLR(optim, c['lr'], total_steps=c['epochs']*steps, pct_start=.1); sym = [(k, f, torch.tensor(p)) for k, f, p in symmetries(opt)]; fixed = Inputs(geo).fixed; rng = np.random.default_rng(seed_of('batches', seed))
        val = [p for p in make_split(cfg, opt, 'validation') if len(p.defects)]; part = [p for k in (1, 2, 3) for p in [q for q in val if len(q.defects) == k][:4]]; counts = list(range(1, 31)); best = (-1, None); bad = 0
        truths = {p.id: Truth(cfg, p.defects) for p in val}; print(f'{n} sample points from {len(set(d["plate"]))} plates, {size} weights', flush=True)
        def scans(nets, plates, draws=1):
            pol = Selector(geo, nets, sc, limits, start, reverses='untrained' if no_reverses else 'allowed'); groups = [plates[i:i+15] for i in range(0, len(plates), 15)]
            return float(np.concatenate([combine(cfg, run(cfg, bank, q, [truths[p.id] for p in q], [f'val-{k}']*len(q), pol, 30, counts, guard=g)['errors']).mean(1) for k in range(draws) for q in groups]).mean())
        first = scans([net], part); print(f'before training (= the rule): {first:.4f}', flush=True); history.append(dict(epoch=0, validation_part=first))
        for ep in range(1, c['epochs']+1):
            net.train(); order = torch.tensor(rng.permutation(n)); tot = np.zeros(3)
            for i in range(0, n, c['batch']):
                g.check(); ix = order[i:i+c['batch']]; k, flip, perm = sym[rng.integers(8)] if c['use_rotations'] else sym[0]; img = d['image'][ix.cuda()].float(); img = torch.rot90(img, k, (-2, -1)); img = img.flip(-1) if flip else img; inv = torch.argsort(perm)
                f, ok, tg, bs = d['facts'][ix][:, inv].cuda(), d['ok'][ix][:, inv].cuda(), target[ix][:, inv].cuda(), base[ix][:, inv].cuda(); pred = bs+net(img, f, d['globals'][ix].cuda(), fixed); L, h, r = loss_fn(pred, tg, ok, c)
                optim.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); optim.step(); sched.step(); tot += [float(L)*len(ix), float(h)*len(ix), float(r)*len(ix)]
            row = dict(epoch=ep, loss=tot[0]/n, huber=tot[1]/n, ranking=tot[2]/n)
            if ep % c['evaluate_every'] == 0:
                net.eval(); v = scans([net], part); row['validation_part'] = v
                if v > best[0]: best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}); bad = 0; atomic(dict(best=best[1], epoch=ep), RUNS/f'models/{name}.partial.pt')
                else: bad += 1
            history.append(row); print({k: round(v, 4) for k, v in row.items()}, flush=True)
            if bad >= c['patience']: break
        net.load_state_dict(best[1]); net.eval(); full = scans([net], val, 2) if final else None; meta = dict(name=name, seed=seed, rounds=list(rounds), settings=c, start_length=start_length, no_reverses=no_reverses, weights=size, sample_points=n, training_plates=sorted(set(d['plate'])), early_stopping_plates=[p.id for p in part], selection_plates=[p.id for p in val], best_validation_part=best[0], validation_all_damaged=full, untrained_validation_part=first, seconds=round(time.time()-t0, 1))
        RUNS.joinpath('models').mkdir(parents=True, exist_ok=True); save(RUNS/f'models/{name}.pt', [net], sc, limits, meta)
    (HERE/f'results/fit_{name}.json').write_text(json.dumps(dict(meta, history=history), indent=1)); print({k: meta[k] for k in ('best_validation_part', 'validation_all_damaged', 'untrained_validation_part', 'seconds')}); return meta


def average(names, name):
    """One selector that averages the corrections of several separately trained ones (same training states, so same scales)."""
    parts = [torch.load(RUNS/f'models/{n}.pt', map_location='cpu', weights_only=True) for n in names]; metas = [json.loads(p['meta']) for p in parts]
    if any(p['scale'] != parts[0]['scale'] or p['limits'] != parts[0]['limits'] for p in parts): raise ValueError('average only selectors trained on the same states')
    join = lambda k: sorted({i for m in metas for i in m[k]}); meta = dict(name=name, average_of=names, seeds=[m['seed'] for m in metas], start_length=metas[0]['start_length'], no_reverses=metas[0].get('no_reverses', False), **{k: join(k) for k in ('training_plates', 'early_stopping_plates', 'selection_plates')})
    atomic(dict(nets=[n for p in parts for n in p['nets']], scale=parts[0]['scale'], limits=parts[0]['limits'], meta=json.dumps(meta)), RUNS/f'models/{name}.pt'); (HERE/f'results/fit_{name}.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True); q = s.add_parser('collect'); q.add_argument('--round', type=tag, default=0); q.add_argument('--splits', nargs='+', default=['train']); q.add_argument('--model'); q.add_argument('--start', type=int, default=2); q.add_argument('--seconds', type=float)
    q = s.add_parser('fit'); q.add_argument('--rounds', type=tag, nargs='+', default=[0]); q.add_argument('--no-reverses', action='store_true'); q.add_argument('--no-symmetry', action='store_true'); q.add_argument('--no-final', action='store_true'); q.add_argument('--seed', type=int, default=0); q.add_argument('--name', required=True); q.add_argument('--start', type=int, default=2); q = s.add_parser('average'); q.add_argument('--of', nargs='+', required=True); q.add_argument('--name', required=True); v = a.parse_args()
    try: collect(v.round, v.model, v.start, v.seconds, v.splits) if v.cmd == 'collect' else average(v.of, v.name) if v.cmd == 'average' else fit(v.rounds, v.seed, v.name, v.start, dict(use_rotations=False) if v.no_symmetry else None, not v.no_final, v.no_reverses)
    except Stop as e: print('STOPPED:', e, '- finished parts are saved; run the same command again'); raise SystemExit(75)
