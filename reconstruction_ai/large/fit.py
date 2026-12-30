"""Trains the reconstruction AI. Stops safely at any time: run the same command again and it continues where it stopped, with exactly the same random numbers."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from reconstruction_ai.model import ModelConfig, build_model, masked_loss
from reconstruction_ai.objectives import LossOptions, initialize_center_bias

from .core import KHZ, RESULTS, Stop, clean, digest, give_back_memory, now, plain, save_json, save_torch, seed_of
from .examples import Batches, Effects, difficulty, fixed_scan, position_checks
from .bad import Check
from .prepare import Prepare
from .score import healthy_table, holes, judge, judge_healthy, missed_types, repeats, table
from .store import Pool, Store, used_plates

LOSS = LossOptions('gaussian_focal', 4., 'unbalanced', False)


def loss_of(model, obs, maps):
    return loss_from(model(obs), obs, maps)


def loss_from(p, obs, maps):
    valid = torch.ones_like(maps[:, :1], dtype=torch.bool); return masked_loss(p, dict(footprint=(maps[:, :1], valid), depth_mm=(maps[:, 1:2], valid), center=(maps[:, 2:3], valid)), obs['thickness_mm'], options=LOSS, prepared=dict(center_heatmap=maps[:, 2:3]))


def batch_loss(net, obs, maps, batches, extra=None):
    """extra: share of the penalty for wrong position and width (measure.py), training.measure in the settings; not there: the loss as always."""
    if not extra: return loss_of(net, obs, maps)[0]
    from .measure import holes_of, penalty
    p = net(obs); q = batches.last; return loss_from(p, obs, maps)[0]+extra*penalty(p['footprint'][:, 0], holes_of(batches.p, q['who'], *q['turned'], q['healthy']))


def model_settings(s): a, b = s['switches']['A'], s['switches']['B']; return ModelConfig(**{**s['model'], 'arrival_mixed': b, 'arrival_dropout': s['A']['lookup_dropout'] if a else 0.})


def optimizer_for(net, s):
    """AdamW; short warm-up, then slowly down to 1%."""
    c = s['training']; n = c['steps']; o = torch.optim.AdamW(net.parameters(), c['lr'], weight_decay=s['A']['weight_decay'] if s['switches']['A'] else c['weight_decay']); w = max(1, int(c['warmup']*n)); return o, torch.optim.lr_scheduler.LambdaLR(o, lambda i: min((i+1)/w, .01+.99*.5*(1+math.cos(math.pi*max(0, i-w)/max(1, n-w)))))


def digest_of(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def one_hides(d): v = sorted(q[2]**2*q[3] for q in d); return len(d) > 1 and v[0] < .5*v[-1]


def more_often(S, plates, settings):
    """training.more_often: {plate number: how often it is shown}. `as_before` of the examples are chosen evenly, as always; the rest shows plates with two holes, and plates with a hole that is small and shallow, so
    many times as often. shallow: the same for a hole of at most shallow_mm, however wide. hidden: the same for two holes of which one has less than half the material loss (width squared times depth) of the other, because its echo hides behind the stronger one. Not in the settings: every plate equally often."""
    c = settings['training'].get('more_often')
    if not c: return {}
    t = settings['trial']; hard = lambda D: any(d[2] <= t['small_mm'] and d[3] <= t['shallow_mm'] for d in D); D = [S.plates[i]['defects'] for i in plates]; v = np.array([(c['two_holes'] if len(d) > 1 else 1.)*(c['small_and_shallow'] if hard(d) else 1.)*(c.get('shallow', 1.) if any(q[3] <= t['shallow_mm'] for q in d) else 1.)*(c.get('hidden', 1.) if one_hides(d) else 1.) for d in D]); return dict(zip(plates, (c['as_before']+(1-c['as_before'])*v/v.mean()).tolist()))


def fit_scale(pool, settings, most=100):
    """Signal strength and strength of the change per frequency, from recordings of TRAINING plates only, without temperature and trigger differences (lining up removes these). Frozen with the model."""
    fx = Effects(settings, pool.unit); s = torch.zeros(5, 3, dtype=torch.float64, device=pool.d)
    for i in range(0, len(pool), max(1, len(pool)//most)): raw, base, have, *_ = fixed_scan(pool, i, fx, 'noise only', 'scale'); f = fx.freq[have]; s[:, 0].index_add_(0, f, raw[have].double().square().mean(1)); s[:, 1].index_add_(0, f, (raw-base)[have].double().square().mean(1)); s[:, 2].index_add_(0, f, torch.ones_like(f, dtype=torch.float64))
    s = s.cpu(); return dict(domain='traxis-simulation', observable='voltage_v', rms=float((s[:, 0]/s[:, 2]).mean().sqrt()), per_frequency=[dict(frequency_hz=k*1e3, signal_rms=float((s[i, 0]/s[i, 2]).sqrt()), change_rms=float((s[i, 1]/s[i, 2]).sqrt())) for i, k in enumerate(KHZ)], fitted_on=f'{len(pool)} training plates')


def fit_left(pool, settings, prep):
    """Limits for the warning "too much is left": measured on scans of TRAINING plates with defects and all real-life effects. {number of recordings: limit}"""
    c = settings['left_over']; out = {}
    if prep.mode == 'none': return out
    fx = Effects(settings, pool.unit); got = {n: [] for n in c['counts']}
    for k in range(c['scans']):
        i = k % len(pool); raw, base, have, x, rng, _ = fixed_scan(pool, i, fx, 'real life', f'left over {k}'); g, ph = fx.assumed(prep, pool.group[i:i+1], pool.phase[i:i+1], x); order = rng.permutation(have.nonzero()[:, 0].cpu().numpy())
        good = torch.ones(280, dtype=torch.bool, device=pool.d) if prep.version < 2 else Check(settings['bad_readings'], pool.usual_rms)(raw, base, torch.arange(280, device=pool.d)) == 0          # preparation 2: as in the tests
        for n in c['counts']:
            if n <= len(order): o = torch.tensor(order[:n], device=pool.d)[None]; m = good[o]; _, line = prep(raw[o], base[o], o, m, g, ph); got[n].append(float(prep.left_over(line, m)))
    return {str(n): float(np.quantile(v, c['share'])) for n, v in got.items() if v}


def start_map(all_defects, size=128):
    """The map before any measurement: the average training plate (needed by the adaptive AI)."""
    from adaptive_ai.score import Truth
    from .core import CFG
    p = torch.zeros(size, size, dtype=torch.float64); l, q = p.clone(), p.clone()
    for d in all_defects: t = Truth(CFG, d); m = torch.tensor(t.mask, dtype=torch.float64); z = torch.tensor(np.where(t.mask, t.loss/np.maximum(t.cover, 1e-9), 0.)); p += m; l += z; q += z*z
    n = len(all_defects); p, l, q = p/n, l/n, q/n; return dict(probability=p.float(), loss=l.float(), depth=torch.where(p > 0, l/p.clamp_min(1e-12), 0.).float(), variance=(q-l*l).clamp_min(0).float())


def load_model(path, settings=None, device='cuda'):
    """-> frozen model, Prepare with the model's own scales and settings, the whole file."""
    z = torch.load(path, map_location='cpu', weights_only=True); net = build_model(ModelConfig(**z['model_config'])).to(device); net.load_state_dict(z['model']); s = json.loads(z['settings']); prep = Prepare(json.loads(z['scale']), settings or s, z['model_config']['arrival_mixed'], device); prep.limits = json.loads(z['provenance']).get('left_over_limits', {}); return net.eval().requires_grad_(False), prep, dict(z, settings=s, provenance=json.loads(z['provenance']))


def save_model(path, net, scale, settings, start, meta):
    save_torch(path, dict(model={k: x.cpu() for k, x in net.state_dict().items()}, model_config=vars(net.config), scale=json.dumps(scale), start=start, settings=json.dumps(settings), provenance=json.dumps(meta, default=plain)))


def train(dataset, settings, name, folder, guard, parts=None, limit_steps=None, results=None):
    """parts: (training plates, checking plates) as plate numbers; default: the two reconstruction parts. limit_steps: stop early on purpose (tests)."""
    S = Store(dataset); c = settings['training']; path = Path(folder)/f'{name}.pt'; live, best_file = path.with_suffix('.live.pt'), path.with_suffix('.best.pt'); report_file = Path(results or RESULTS)/f'train_{name}.json'; limits = settings['trial']; a, b = parts or (S.part('reconstruction_training'), S.part('reconstruction_checking'))
    if path.exists(): print(name, 'is trained already'); return path
    if not a or not b: raise SystemExit('no training or checking plates; run check and split first')
    layouts = S.info; assert not set(a) & set(b); stamp = digest(settings, used_plates(S, a), used_plates(S, b), layouts); on = settings['switches']
    P = Pool(S, a, c['plates_on_gpu'], seed=c['seed']); order = np.random.default_rng(seed_of('checking plates')).permutation(b).tolist(); V = Pool(S, sorted(order[:c['checking_plates']]), c['checking_plates']); scale = fit_scale(P, settings); torch.manual_seed(seed_of('model', c['seed'])); mc = model_settings(settings); net = build_model(mc).cuda(); initialize_center_bias(net); opt, sched = optimizer_for(net, settings); start = start_map([S.plates[i]['defects'] for i in a]); P.show_more(more_often(S, a, settings)); old = c.get('start_from')
    if old:                                                          # fine-tuning: the weights, signal scales and start map of a finished AI, which stays unchanged
        if digest_of(old['file']) != old['sha256']: raise SystemExit(f"{old['file']} is not the AI this training was planned with")
        z = torch.load(old['file'], map_location='cpu', weights_only=True)
        if z['model_config'] != vars(mc): raise SystemExit('the finished AI has another size')
        if set(json.loads(z['provenance'])['training_groups']) & set(used_plates(S, b)): raise SystemExit('the finished AI was trained with a checking plate')
        net.load_state_dict(z['model']); scale, start = json.loads(z['scale']), z['start']; del z
    prep = Prepare(scale, settings, mc.arrival_mixed)
    rng = np.random.default_rng(seed_of('batches', c['seed'])); gen = torch.Generator('cuda').manual_seed(seed_of('noise', c['seed'])); step, best, curve, spent, t0 = 0, -1., [], 0., time.time()
    ids = lambda q: used_plates(S, q); meta = dict(name=name, dataset=str(dataset), plates_kind=S.info['label'], switches=on, settings_stamp=stamp, training_groups=ids(a), training_geometry_ids=ids(a), validation_groups=ids(b), validation_geometry_ids=ids(b), healthy_scan=settings['healthy_scan']['mode'], weights=sum(p.numel() for p in net.parameters()), preparation=prep.version, started=now())
    if live.exists():
        z = torch.load(live, map_location='cpu', weights_only=False)
        if z.get('preparation', 1) != prep.version: raise SystemExit(f"{live} was made with preparation {z.get('preparation', 1)}, now it is {prep.version}: an old training is never continued with other steps")
        if z['stamp'] != stamp: raise SystemExit(f'{live} was made with other settings or plates: use a new name')
        net.load_state_dict(z['model']); opt.load_state_dict(z['opt']); sched.load_state_dict(z['sched']); P.resume(z['pool']); rng.bit_generator.state = z['rng']; gen.set_state(z['gen']); torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state(z['cuda']); scale, step, best, curve, spent = z['scale'], z['step'], z['best'], z['curve'], z['spent']; prep = Prepare(scale, settings, mc.arrival_mixed); print('continuing at step', step, flush=True); del z
    prep.limits = meta['left_over_limits'] = fit_left(P, settings, prep)
    B = Batches(P, prep, settings); total = torch.zeros((), device='cuda'); n = 0; end = min(c['steps'], limit_steps or c['steps'])
    keep = lambda: save_torch(live, dict(stamp=stamp, preparation=prep.version, model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), pool=P.state(), rng=rng.bit_generator.state, gen=gen.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), scale=scale, step=step, best=best, curve=curve, spent=spent+time.time()-t0))
    report = lambda status: save_json(report_file, dict(meta, settings=settings, model_config=vars(mc), status=status, steps_done=step, seconds=round(spent+time.time()-t0), best_checking_score=best, curve=curve))
    cases = ('normal',)+(('real life',) if on['C'] else ())+(('one broken recording', 'one missing PZT') if on['D'] else ())
    try:
        give_back_memory()
        while step < end:
            net.train(); obs, maps = B(rng, gen, step/c['steps']); L = batch_loss(net, obs, maps, B, c.get('measure')); opt.zero_grad(set_to_none=True); L.backward(); norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(norm): raise ArithmeticError(f'training broke at step {step}')
            opt.step(); sched.step(); step += 1; n += 1; total += L.detach(); P.exchange(c['new_plates_per_step'])
            if step % 10 == 0: guard.check()
            if step % c['check_every'] == 0 or step == c['steps']:
                net.eval(); rows = judge([net], prep, V, settings, cases[:1], guard=guard); more = judge([net], prep, V, settings, cases[1:], (10, 35), ('all',), guard=guard) if cases[1:] else []; t = table(rows+more, limits); by = {k: float(np.mean([r['score'] for r in t if r['case'] == k])) for k in cases if any(r['case'] == k and r['score'] is not None for r in t)}; v = float(np.mean(list(by.values())))
                miss = missed_types(rows, limits); H = healthy_table(judge_healthy([net], prep, V, settings, 'checking', (10, 35), guard)); row = dict(step=step, loss=float(total/n), checking_score=v, by_case=by, missed_types=miss, difficulty=difficulty(settings, step/c['steps']), table=t, holes=holes(rows+more+(judge([net], prep, V, settings, position_checks(settings), (10, 35), ('all',), guard=guard) if step == c['steps'] else []), limits), healthy_scans=H); total.zero_(); n = 0; curve.append(row); q = next((r for r in t if r['case'] == 'normal' and r['senders'] == 'all' and r['count'] == 35), t[0]); print(step, f"loss {row['loss']:.3f} score {v:.3f} {({k: round(x, 3) for k, x in by.items()})} | 35 recordings: found {q['found']:.2f}, false alarms {q['false_alarms']:.2f}, Dice {q['dice']:.2f}; healthy scans with a false defect {({r['case']: round(r['share'], 2) for r in H if r['count'] == 35})} | {spent+time.time()-t0:.0f} s", flush=True)
                if on['E']: P.show_more(repeats([(i, S.plates[i]['defects']) for i in a], miss, limits, settings['E']['most_repeats_of_missed_types']))
                if v > best or c.get('use_last'): best = v; save_model(best_file, net, scale, settings, start, dict(meta, step=step, checking_score=v))
                keep(); report('running'); give_back_memory()
        if step < c['steps']: keep(); report('stopped on purpose'); return None
        best_file.replace(path); report('completed'); live.unlink(missing_ok=True); return path
    except (Stop, KeyboardInterrupt): keep(); report('paused'); raise
    except Exception as e: report(f'failed: {type(e).__name__}: {e}'); raise
