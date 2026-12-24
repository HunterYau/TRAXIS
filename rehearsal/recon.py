"""Trains and checks the small reconstruction model (reconstruction_ai's own model, losses and prediction code).

  python -B -m rehearsal.recon profile
  python -B -m rehearsal.recon train --name m0 --seed 0 [--set width=32 ...] [--steps N]     Test 2, artificial plates
  python -B -m rehearsal.recon test1 --name t1                                                Test 1, one-defect + two-defects
Every run saves settings, plate names, learning curve and a resumable checkpoint, also when it stops or fails."""
import argparse
import json
import math
import time

import numpy as np
import torch

from adaptive_ai.score import SmoothTruth, combine
from reconstruction_ai.model import ModelConfig, build_model, masked_loss
from reconstruction_ai.objectives import LossOptions, initialize_center_bias

from .common import CFG, Guard, HERE, KHZ, OPT, OUT, RESULTS, Stop, T, clean, main, now, plain, save_json, save_torch, scale_table, scaled, seed_of
from .connect import Judge, Linked, RealScans, encode_plates, load_models, start_map
from .plates import SYMMETRY, WORLD, Plates, fit_scales, truth_maps, turn

# temporal_bins: the encoder turns 2,000 points into 63 frames of 6.4 us. The original 8 bins of 50 us would blur away 75 mm of path.
MODEL = dict(output_size=128, width=32, embedding=256, heads=8, dropout=.1, temporal_bins=63, spatial_grid=16)
TRAIN = dict(steps=45000, batch=48, max_recordings=1200, lr=1e-3, warmup=.05, weight_decay=1e-2, hide_healthy=.15, senders=dict(all=.4, few=.2, P1=.2, P1P2=.2), most=70, rotations=True, validate_every=1500)
LOSS = LossOptions('gaussian_focal', 4., 'unbalanced', False); OPTIONS = {'all': np.ones(280, bool), 'P1': OPT.tx == 0, 'P1P2': OPT.tx <= 1}
COUNTS = (1, 3, 5, 10, 20, 35, 70)


def loss_of(model, obs, maps):
    valid = torch.ones_like(maps[:, :1], dtype=torch.bool); return masked_loss(model(obs), dict(footprint=(maps[:, :1], valid), depth_mm=(maps[:, 1:2], valid), center=(maps[:, 2:3], valid)), obs['thickness_mm'], options=LOSS, prepared=dict(center_heatmap=maps[:, 2:3]))


def allowed_senders(rng, mode):
    if mode != 'few': return OPTIONS[mode]
    return np.isin(OPT.tx, rng.permutation(8)[:rng.integers(2, 6)])


class Batches:
    """Random artificial training examples: fresh noise, sensor strengths, senders, recordings and one of the 8 plate symmetries every time."""

    def __init__(self, P, link, c, truths):
        self.P = P; self.link = link; self.c = c; self.truth = truths; self.sym = [(k, f, torch.tensor(np.argsort(p), device=P.dev)) for k, f, p in SYMMETRY]

    def __call__(self, rng, gen):
        c, P, d = self.c, self.P, self.P.dev; mode = rng.choice(list(c['senders']), p=list(c['senders'].values())); ok = allowed_senders(rng, mode); m = int(min(ok.sum(), round(math.exp(rng.uniform(0, math.log(c['most']+.49)))), c['most'])); b = min(c['batch'], max(2, c['max_recordings']//m))
        who = torch.tensor(rng.integers(0, len(P), b), device=d); k, flip, inv = self.sym[rng.integers(8)] if c['rotations'] else self.sym[0]; pick = torch.rand(b, 280, device=d, generator=gen).masked_fill(~torch.tensor(ok, device=d), -1).topk(m, 1).indices; src = inv[pick]
        z = torch.randn(2, b, 8, 2, device=d, generator=gen); lev = WORLD['noise_range'][0]+(WORLD['noise_range'][1]-WORLD['noise_range'][0])*torch.rand(b, device=d, generator=gen); r = lambda v: v.repeat_interleave(m, 0)
        raw, base = P.record(r(who), src.flatten(), r(1+z[0]*WORLD['gain_sd']), r(1+z[1]*WORLD['drift_sd']), r(lev), gen); x = self.link.inputs(raw, base, src.flatten()).reshape(b, m, 2, T); has = torch.rand(b, device=d, generator=gen) >= c['hide_healthy']; x[:, :, 1] *= has[:, None, None]
        obs = dict(signals=x, context=self.link.ctx[has.long()[:, None], pick], observed=torch.ones(b, m, dtype=torch.bool, device=d), thickness_mm=torch.full((b,), 3.175, device=d)); return obs, turn(self.truth[who], k, flip), m


def optimizer_for(model, c):
    o = torch.optim.AdamW(model.parameters(), c['lr'], weight_decay=c['weight_decay']); w = max(1, int(c['warmup']*c['steps'])); s = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min((i+1)/w, .01+.99*.5*(1+math.cos(math.pi*max(0, i-w)/max(1, c['steps']-w))))); return o, s


# ---------------------------------------------------------------- checking models
def recording_order(plate, mode, repeat=0): ids = np.flatnonzero(OPTIONS[mode]); return np.random.default_rng(seed_of('which recordings', plate, mode, repeat)).permutation(ids).tolist()


def judge_split(link, P, counts=COUNTS, modes=('all', 'P1', 'P1P2'), plates=None, repeats=1, guard=None, healthy=True, keep_maps=False, missing=(), **stress):
    """One row per plate, sender mode, count and repeat. Counts above the number of existing recordings are left out, never padded."""
    rows = []
    for i in plates if plates is not None else range(len(P)):
        J = Judge(P.defects[i]); S = SmoothTruth(CFG, P.defects[i], P.dev); enc, _ = encode_plates(link, P, [i], 0, healthy, **stress); jobs = []
        for mode in modes:
            for r in range(repeats):
                o = [q for q in recording_order(P.ids[i], mode, r) if OPT.tx[q] not in missing and OPT.rx[q] not in missing]; jobs += [(mode, r, n, o[:n]) for n in counts if n <= len(o)]
        for j in range(0, len(jobs), 32):
            q = jobs[j:j+32]; m = link.maps_of([s for *_, s in q], enc, [s for *_, s in q], [healthy]*len(q)); sm = S.score(S.sums_of_maps(m['probability'], m['loss']))
            for h, (mode, r, n, _) in enumerate(q): rows.append(dict(plate=P.ids[i], index=i, defects=len(P.defects[i]), senders=mode, repeat=r, count=n, smooth=float(sm[h]), **J(m, h), **details(J, m, h)))
        if guard: guard.check()
    return rows


def details(J, m, h):
    """Every matched defect: true and predicted position, diameter, depth, and the predicted depth spread."""
    from adaptive_ai.score import find_defects, match
    p, dep, l, v = (m[k][h].float().cpu().numpy().astype(float) for k in ('probability', 'depth', 'loss', 'variance')); f = find_defects(CFG, p, dep); pairs = match(CFG, f, J.truth); out = []
    for a, b in pairs:
        t, q = J.truth.defects[b], f[a]; c = q['cells']; d2 = (v[c]+l[c]**2)/np.maximum(p[c], 1e-6)                    # depth spread given a defect: E[d^2|defect] - E[d|defect]^2
        out.append(dict(true=t.tolist(), found=[q['x'], q['y'], q['diameter'], q['depth']], depth_sd=float(np.sqrt(np.maximum(d2-dep[c]**2, 0).mean()))))
    err = np.abs(l-J.truth.loss); return dict(matched=out, loss_map_error_mm=float(err.mean()), sd_map=float(np.sqrt(np.maximum(v, 0)).mean()))


def table(rows, group=('senders', 'count')):
    """Averages per group: repeats inside a plate first, then plates. Healthy plates separate."""
    out = []
    for key in sorted({tuple(r[g] for g in group) for r in rows}, key=str):
        R = [r for r in rows if tuple(r[g] for g in group) == key]; D, H = [r for r in R if r['defects']], [r for r in R if not r['defects']]
        def avg(f, S): v = {}; [v.setdefault(r['plate'], []).append(f(r)) for r in S if f(r) is not None]; return float(np.mean([np.mean(x) for x in v.values()])) if v else None
        q = lambda k: (lambda r: None if np.isnan(r['facts'][k]) else r['facts'][k]); M = [(d['true'], d['found']) for r in D for d in r['matched']]; n = sum(r['defects'] for r in D)
        out.append(dict(zip(group, key), plates=len({r['plate'] for r in D}), found_share=len(M)/n if n else None, false_alarms_per_plate=avg(lambda r: r['facts'][2], D), false_alarms_healthy=avg(lambda r: r['facts'][2], H), dice=avg(lambda r: 1-r['errors'][1], D), centre_mm=avg(q(3), D), diameter_mm=avg(q(4), D), diameter_percent=100*float(np.mean([abs(f[2]-t[2])/t[2] for t, f in M])) if M else None, depth_mm=avg(q(5), D),
                        score=avg(lambda r: float(combine(CFG, np.array(r['errors']))), D), smooth_score=avg(lambda r: r['smooth'], D), loss_map_error_mm=avg(lambda r: r['loss_map_error_mm'], D), all_targets_met=avg(lambda r: float(r['met']), D), share_centre_ok=np.mean([np.hypot(f[0]-t[0], f[1]-t[1]) <= 3 for t, f in M]) if M else None, share_diameter_ok=np.mean([abs(f[2]-t[2]) <= .1*t[2] for t, f in M]) if M else None, share_depth_ok=np.mean([abs(f[3]-t[3]) <= .2 for t, f in M]) if M else None))
    return clean(out)


def show(t):
    for r in t: print(' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items() if k in ('senders', 'count', 'case', 'found_share', 'false_alarms_per_plate', 'dice', 'centre_mm', 'diameter_mm', 'depth_mm', 'score', 'smooth_score')), flush=True)


# ---------------------------------------------------------------- training on artificial plates
def train(name, seed, model=None, settings=None, limit=None, init=None, extra=None, split='train', validation='validation'):
    """init: start from another model's weights (Test 4, second version). extra: function (rng, step) -> batch or None, mixed in."""
    c = {**TRAIN, **(settings or {})}; mc = ModelConfig(**{**MODEL, **(model or {})}); folder = OUT/'models'; path = folder/f'{name}.pt'; live = folder/f'{name}.live.pt'
    if path.exists(): print(name, 'already trained'); return
    with Guard(f'train {name}') as g:
        P = Plates(split); V = Plates(validation); assert not set(P.ids) & set(V.ids); scale = json.loads(torch.load(init, weights_only=True)['scale']) if init else shared_scale(P); torch.manual_seed(seed_of('model', seed)); net = build_model(mc).cuda()
        if init: net.load_state_dict(torch.load(init, weights_only=True)['model'])
        else: initialize_center_bias(net)
        start = start_map(P.defects); link = Linked([net], scale, start); B = Batches(P, link, c, torch.stack([truth_maps(d) for d in P.defects])); opt, sched = optimizer_for(net, c); rng = np.random.default_rng(seed_of('batches', seed)); gen = torch.Generator('cuda').manual_seed(seed_of('noise', seed)); step, best, curve, spent, t0 = 0, -1., [], 0., time.time()
        meta = dict(name=name, seed=seed, train_config=c, training_groups=P.ids, training_geometry_ids=P.ids, validation_groups=V.ids, validation_geometry_ids=V.ids, initialized_from=str(init) if init else None, weights=sum(p.numel() for p in net.parameters()), started=now(), plates='ARTIFICIAL - NOT REALISTIC')
        if live.exists():
            z = torch.load(live, map_location='cpu', weights_only=False)
            if (z['config'][0], ModelConfig(**z['config'][1])) != (c, mc): raise ValueError('settings changed: use a new name')
            net.load_state_dict(z['model']); opt.load_state_dict(z['opt']); sched.load_state_dict(z['sched']); rng.bit_generator.state = z['rng']; gen.set_state(z['gen']); torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state(z['cuda']); step, best, curve, spent = z['step'], z['best'], z['curve'], z['spent']; print('continuing at step', step, flush=True)
        keep = lambda: save_torch(live, dict(config=(c, vars(mc)), model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state, gen=gen.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), step=step, best=best, curve=curve, spent=spent+time.time()-t0))
        report = lambda status: save_json(RESULTS/f'train_{name}.json', clean(dict(meta, model_config=vars(mc), status=status, steps_done=step, seconds=spent+time.time()-t0, best_validation_score=best, curve=curve)))
        total = torch.zeros((), device='cuda'); parts = {}; n = 0
        try:
            while step < c['steps']:
                net.train(); batch = extra(rng, step) if extra else None; obs, maps, m = batch or B(rng, gen); L, p = loss_of(net, obs, maps)
                opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step(); step += 1; n += 1; total += L.detach()
                for k, v in p.items(): parts[k] = parts.get(k, 0)+v.detach()
                if step % 20 == 0: g.check()
                if step % c['validate_every'] == 0 or step == c['steps']:
                    net.eval(); rows = judge_split(link, V, (3, 10, 35, 70), guard=g); t = table(rows); v = float(np.mean([r['score'] for r in t])); curve.append(dict(step=step, loss=float(total/n), parts={k: float(x/n) for k, x in parts.items()}, validation_score=v, validation=[{k: r[k] for k in ('senders', 'count', 'found_share', 'false_alarms_per_plate', 'dice', 'centre_mm', 'diameter_mm', 'depth_mm', 'score', 'smooth_score')} for r in t])); total.zero_(); parts = {}; n = 0
                    a = next(r for r in t if r['senders'] == 'all' and r['count'] == 35); print(step, f"loss {curve[-1]['loss']:.3f} score {v:.3f} | all/35: found {a['found_share']:.2f} false {a['false_alarms_per_plate']:.2f} dice {a['dice']:.2f} centre {a['centre_mm']} diam {a['diameter_mm']} depth {a['depth_mm']} | {spent+time.time()-t0:.0f} s", flush=True)
                    if v > best: best = v; save_torch(folder/f'{name}.best.pt', dict(model={k: x.cpu() for k, x in net.state_dict().items()}, model_config=vars(mc), scale=json.dumps(scale), start=start, provenance=json.dumps(dict(meta, step=step, validation_score=v), default=plain)))
                    keep(); report('running')
                    if limit and spent+time.time()-t0 > limit: print('time limit for this run'); break
            (folder/f'{name}.best.pt').replace(path); report('completed'); live.unlink(missing_ok=True)
        except (Stop, KeyboardInterrupt): keep(); report('paused'); raise
        except Exception as e: report(f'failed: {type(e).__name__}: {e}'); raise


def shared_scale(P):
    """One set of signal scales for every model and for the adaptive AI."""
    f = RESULTS/'signal_scales.json'
    if not f.exists(): save_json(f, fit_scales(P))
    return json.loads(f.read_text())


def profile():
    with Guard('profile') as g:
        P = Plates('train'); net = build_model(ModelConfig(**MODEL)).cuda(); link = Linked([net], shared_scale(P), start_map(P.defects)); truth = torch.stack([truth_maps(d) for d in P.defects]); out = {}
        for m in (1, 10, 35, 70):
            c = dict(TRAIN, most=m); B = Batches(P, link, c, truth); o, s = optimizer_for(net, c); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0); rng_all = type('R', (), dict(choice=lambda s, *a, **k: 'all', uniform=lambda s, a, b: math.log(m), integers=rng.integers, permutation=rng.permutation))()
            for i in range(25):
                if i == 5: torch.cuda.synchronize(); t = time.perf_counter()
                obs, maps, _ = B(rng_all, gen); L, _ = loss_of(net, obs, maps); o.zero_grad(); L.backward(); o.step()
            torch.cuda.synchronize(); out[m] = dict(ms_per_step=round((time.perf_counter()-t)/20*1e3, 1), batch=len(maps), peak_mib=round(torch.cuda.max_memory_allocated()/2**20)); g.check(force=True)
        net.eval(); t = time.perf_counter(); judge_split(link, P, plates=range(5)); out['judging_ms_per_plate'] = round((time.perf_counter()-t)/5*1e3); out['weights'] = sum(p.numel() for p in net.parameters()); out['rss_mib'] = round(g.peak_rss); print(json.dumps(out, indent=1)); save_json(RESULTS/'profile.json', out)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('step', choices=('profile', 'train')); a.add_argument('--name'); a.add_argument('--seed', type=int, default=0); a.add_argument('--set', nargs='*', default=[]); a.add_argument('--steps', type=int); a.add_argument('--train', nargs='*', default=[]); a.add_argument('--limit', type=float); v = a.parse_args(); kv = lambda x: {k: json.loads(w) for k, w in (i.split('=') for i in x)}
    main(profile if v.step == 'profile' else lambda: train(v.name, v.seed, kv(v.set), {**kv(v.train), **({'steps': v.steps} if v.steps else {})}, v.limit))
