"""Improving the reconstruction AI. ARTIFICIAL PLATES ONLY - NOT REALISTIC. Own GPU budget: 8 hours.

  python -B -m rehearsal.improve plates                 the artificial plates again, recorded with slower and faster waves
  python -B -m rehearsal.improve why                    why does it miss defects on its own training plates?
  python -B -m rehearsal.improve probe                  how much timing detail is left inside the model?
  python -B -m rehearsal.improve lineup                 how well does lining up work? (training plates)
  python -B -m rehearsal.improve profile                seconds per training step of every design
  python -B -m rehearsal.improve fit --name x --design maps --steps 9000 [--speeds] [--seed 0] [--set width=48] [--train lr=3e-4]
  python -B -m rehearsal.improve check --names a b      validation plates, normal and with changed wave speeds
  python -B -m rehearsal.improve timing --names a b     the timing test on what every trained design hands over to its map part
  python -B -m rehearsal.improve compare --names a b    which design is best (after check)
  python -B -m rehearsal.improve imperfect --names a b  validation plates with imperfections (imperfect.py)
  python -B -m rehearsal.improve helps --names base a b which imperfections help in training
  python -B -m rehearsal.improve freeze --names new_a   writes down the final version and the plan for the last test
  python -B -m rehearsal.improve final                  the one test on 60 new plates, beside the current models (--dry a: tries the code on 4 validation plates)"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from adaptive_ai.compare import interval
from adaptive_ai.guard import Guard as _Guard
from adaptive_ai.score import combine
from reconstruction_ai.model import ModelConfig, build_model
from reconstruction_ai.objectives import initialize_center_bias

from . import imperfect, plates as plates_module
from .common import CFG, DT, Guard, KHZ, OPT, OUT, RESULTS, Stop, T, clean, main, now, plain, save_json, save_torch, seed_of
from .connect import Linked, load_models, start_map
from .feed import Feed, judge
from .pick import link_up, models_used
from .plates import SEED, SPLITS, SYMMETRY, WORLD, Plates, truth_maps, turn
from .recon import MODEL, TRAIN, Batches, allowed_senders, loss_of, optimizer_for, shared_scale, table

HERE = RESULTS/'improve'; STORE = OUT/'improve'; HOURS = 8; NEW = 'improve_test'; FREEZE = HERE/'frozen.json'; STEPS_SLOWER = (.001, .002, .005, .01)
SPLITS.setdefault(NEW, (6, 18, 18, 18, 8))                  # same mix as the Test 2 plates; made only after the freeze
DESIGNS = dict(current=dict(model={}, feed={}), arrivals=dict(model=dict(arrival_lookup=True), feed=dict(arrivals=True)), maps=dict(model=dict(physics_mode='both', physics_skip=True), feed=dict(maps=True)),
               accuracy=dict(model=dict(architecture='accuracy', accuracy_version=2, accuracy_width=44, accuracy_embedding=128, heads=4, accuracy_tokens=64, accuracy_local_tokens=128, accuracy_patch=16, accuracy_record_chunk=150, accuracy_checkpoint=True, roi_count=0, physics_mode='both', attention_query_chunk=1344), feed=dict(maps=True, accuracy=True), train=dict(batch=16, max_recordings=400)))     # needs more GPU memory: 16 plates and 400 recordings per step instead of 48 and 1,200


def give_back_memory():
    """Lets Windows take back the parts of this program's memory that are not in use (mostly start-up data)."""
    import ctypes
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]; k.SetProcessWorkingSetSize(k.GetCurrentProcess(), ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value)


class Budget(Guard):
    """Same limits as before, with this work's own 8-hour ledger. reserve = seconds kept for the final test."""

    def __init__(self, task, reserve=1500.):
        super().__init__(task); self.c = dict(self.c, gpu_seconds=HOURS*3600., threads=1, free_ram_mib=2000); self.ledger = HERE/'gpu_ledger.jsonl'; self.reserve = reserve

    def check(self, force=False):
        if self.device == 'cuda' and torch.cuda.memory_reserved() > 4.3*2**30: torch.cuda.empty_cache()      # give unused, scattered memory back
        super().check(force)


def bare(models=(), start=None):
    """Signal scales and sensor table without needing trained models."""
    return Linked(list(models) or [build_model(ModelConfig(**MODEL)).cuda().eval()], shared_scale(None), start)


# ---------------------------------------------------------------- plates with changed wave speeds
def slower_values(split, ids):
    """Training: 3 random speed changes per plate up to 1.2%. Checks: 0.1, 0.2, 0.5 and 1%, slower or faster at random."""
    rng = np.random.default_rng(seed_of(SEED, 'speed', split))
    return [[float(s*np.exp(rng.uniform(np.log(5e-4), np.log(.012)))) for s in rng.choice((-1, 1), 3)] if split == 'train' else [float(s*v) for s, v in zip(rng.choice((-1, 1), 4), STEPS_SLOWER)] for _ in ids]


def make_slower(split, g):
    from .signals import Maker, load_fit
    f = STORE/f'{split}_speeds.pt'
    if f.exists(): return
    P = Plates(split); S = slower_values(split, P.ids); D = torch.empty(len(P), len(S[0]), 140, T, dtype=torch.float16); t = time.time()
    for i in range(len(P)):
        for j, s in enumerate(S[i]): M = Maker(load_fit(), stretch=1+s); D[i, j] = ((M.healthy()+M.change(P.defects[i])).reshape(28, 5, T)/P.unit[None, :, None]).reshape(140, T).half().cpu(); g.check()
    save_torch(f, dict(label='ARTIFICIAL - NOT REALISTIC', slower=torch.tensor(S), signal=D, ids=P.ids)); print('made', split, round(time.time()-t), 's', flush=True)


def speeds_of(split, device='cuda'): z = torch.load(STORE/f'{split}_speeds.pt', weights_only=True, mmap=True); return z['slower'], z['signal'].to(device)


def make_plates():
    with Budget('make plates with changed wave speeds') as g:
        for s in ('validation', 'train'): make_slower(s, g)


# ---------------------------------------------------------------- training
class SpeedBatches(Batches):
    """recon.Batches with any feed, and a share of recordings made while waves ran slower or faster than in the healthy recording."""

    def __init__(self, P, feed, c, truths, slower=None, off=None):
        super().__init__(P, feed.link, c, truths); self.feed = feed; self.changes, self.slower = (None, None) if slower is None else (slower[0].to(P.dev), slower[1]); self.off = off; self.kinds = tuple(c.get('imperfect', ()))

    def __call__(self, rng, gen):
        c, P, d = self.c, self.P, self.P.dev; mode = rng.choice(list(c['senders']), p=list(c['senders'].values())); ok = allowed_senders(rng, mode); m = int(min(ok.sum(), round(np.exp(rng.uniform(0, np.log(c['most']+.49)))), c['most'])); b = min(c['batch'], max(2, c['max_recordings']//m))
        who = torch.tensor(rng.integers(0, len(P), b), device=d); k, flip, inv = self.sym[rng.integers(8)] if c['rotations'] else self.sym[0]; pick = torch.rand(b, 280, device=d, generator=gen).masked_fill(~torch.tensor(ok, device=d), -1).topk(m, 1).indices; src = inv[pick].flatten()
        z = torch.randn(2, b, 8, 2, device=d, generator=gen); lev = WORLD['noise_range'][0]+(WORLD['noise_range'][1]-WORLD['noise_range'][0])*torch.rand(b, device=d, generator=gen); r = lambda v: v.repeat_interleave(m, 0); gain, drift = 1+z[0]*WORLD['gain_sd'], 1+z[1]*WORLD['drift_sd']
        near = None
        if self.slower is None: raw, base = P.record(r(who), src, r(gain), r(drift), r(lev), gen)
        else:                                                   # same steps as Plates.record, with another signal for the plates whose waves changed speed
            j = torch.tensor(rng.integers(0, self.slower.shape[1], b), device=d); use = torch.tensor(rng.random(b) < c['speed_share'], device=d); u = P.und[src]; G = r(gain)[torch.arange(b*m, device=d), P.tx[src], 0]*r(gain)[torch.arange(b*m, device=d), P.rx[src], 1]; h = r(drift)[torch.arange(b*m, device=d), P.tx[src], 0]*r(drift)[torch.arange(b*m, device=d), P.rx[src], 1]; H = P.H[u]; n = P.noise((b*m, 2), gen)*(WORLD['noise']*r(lev))[:, None, None]
            new = torch.where(r(use)[:, None], self.slower[r(who), r(j), u].float(), H+P.D[r(who), u].float()); near = torch.where(use, self.changes[who, j], 0.)
            if self.kinds: bad = torch.tensor(rng.random(b) < c['imperfect_share'], device=d); j = torch.tensor(rng.integers(0, 2, b), device=d); B = r(bad)[:, None]
            if self.off: H, new = (torch.where(B, self.off[k][r(who), r(j), u].float(), y) for k, y in (('healthy', H), ('new', new))); near = torch.where(bad, self.off['warmer'][who, j].float(), near)
            if 'glue' in self.kinds: v = r(imperfect.glue_values((b,), gen, d)*bad[:, None, None, None]); H, new = (imperfect.glued(y, v, P.tx[src], P.rx[src]) for y in (H, new))
            raw, base = P.volts(G[:, None]*new+n[:, 0], src), P.volts((G*h)[:, None]*H+n[:, 1], src)
            if 'scope' in self.kinds: lo, hi = imperfect.SIZE['scope_room']; q = imperfect.rounded(raw, base, lo+(hi-lo)*torch.rand(b*m, device=d, generator=gen)); raw, base = (torch.where(B, x, y) for x, y in zip(q, (raw, base)))
        o = pick.flatten(); x, di = self.feed.signals(raw, base, o, b, near); has = torch.rand(b, device=d, generator=gen) >= c['hide_healthy']; x = x.reshape(b, m, 2, T); x[:, :, 1] *= has[:, None, None]; mask = torch.ones(b, m, dtype=torch.bool, device=d)
        obs = dict(signals=x, context=self.link.ctx[has.long()[:, None], pick], observed=mask, thickness_mm=torch.full((b,), 3.175, device=d))
        obs.update(self.feed.observe(x, None if di is None else di.reshape(b, m), pick, mask, has, self.feed.slower))
        return obs, turn(self.truth[who], k, flip), m


def score_of(t): return float(np.mean([r['score'] for r in t]))


def fit(name, design, seed=0, model=None, settings=None, speeds=False, reserve=1500., kinds=(), init=None):
    """Same plates, noise, senders, loss and checkpoint rule as the current model; only the design and (with speeds) the changed wave speeds differ."""
    c = {**TRAIN, 'speed_share': .5, 'speeds': speeds, 'design': design, **DESIGNS[design].get('train', {}), 'feed': dict(DESIGNS[design]['feed'], lined_up=True), **(dict(imperfect=list(kinds), imperfect_share=.5) if kinds else {}), **(dict(start_from=init) if init else {}), **(settings or {})}; mc = ModelConfig(**{**MODEL, **DESIGNS[design]['model'], **(model or {})}); path = STORE/f'models/{name}.pt'; live = path.with_suffix('.live.pt'); best_file = path.with_suffix('.best.pt')
    if path.exists(): print(name, 'already trained'); return
    if kinds and not speeds: raise ValueError('imperfect plates are trained together with speed changes')
    with Budget(f'fit {name}', reserve) as g:
        P, V = Plates('train'), Plates('validation'); assert not set(P.ids) & set(V.ids); scale = shared_scale(None); torch.manual_seed(seed_of('model', seed)); net = build_model(mc).cuda(); initialize_center_bias(net); start = start_map(P.defects)
        if init: net.load_state_dict(torch.load(STORE/f'models/{init}.pt', weights_only=True)['model'])
        if kinds: [imperfect.make(s, kinds, g) for s in ('train', 'validation')]; bad_of = imperfect_source(V, kinds)
        link = Linked([net], scale, start) if mc.physics_mode == 'none' else bare(start=start); feed = Feed(link, **c['feed'])
        B = SpeedBatches(P, feed, c, torch.stack([truth_maps(d) for d in P.defects]), speeds_of('train') if speeds else None, imperfect.load('train', kinds)); VS = speeds_of('validation')[1] if speeds else None; opt, sched = optimizer_for(net, c); rng = np.random.default_rng(seed_of('batches', seed)); gen = torch.Generator('cuda').manual_seed(seed_of('noise', seed)); step, best, curve, spent, t0 = 0, -1., [], 0., time.time()
        meta = dict(name=name, design=design, feed=c['feed'], seed=seed, train_config=c, training_groups=P.ids, training_geometry_ids=P.ids, validation_groups=V.ids, validation_geometry_ids=V.ids, weights=sum(p.numel() for p in net.parameters()), started=now(), plates='ARTIFICIAL - NOT REALISTIC')
        if live.exists():
            z = torch.load(live, map_location='cpu', weights_only=False)
            if (z['config'][0], ModelConfig(**z['config'][1])) != (c, mc): raise ValueError('settings changed: use a new name')
            net.load_state_dict(z['model']); opt.load_state_dict(z['opt']); sched.load_state_dict(z['sched']); rng.bit_generator.state = z['rng']; gen.set_state(z['gen']); torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state(z['cuda']); step, best, curve, spent = z['step'], z['best'], z['curve'], z['spent']; print('continuing at step', step, flush=True)
        keep = lambda: save_torch(live, dict(config=(c, vars(mc)), model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state, gen=gen.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), step=step, best=best, curve=curve, spent=spent+time.time()-t0))
        report = lambda status: save_json(HERE/f'train_{name}.json', clean(dict(meta, model_config=vars(mc), status=status, steps_done=step, seconds=spent+time.time()-t0, best_validation_score=best, curve=curve))); total = torch.zeros((), device='cuda'); n = 0
        try:
            give_back_memory()
            while step < c['steps']:
                net.train(); obs, maps, _ = B(rng, gen); L, _ = loss_of(net, obs, maps); opt.zero_grad(set_to_none=True); L.backward(); norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                if not torch.isfinite(norm): raise ArithmeticError(f'training broke at step {step}')
                opt.step(); sched.step(); step += 1; n += 1; total += L.detach()
                if step % (1 if design == 'accuracy' else 10) == 0: g.check(force=design == 'accuracy')
                if step % c['validate_every'] == 0 or step == c['steps']:
                    net.eval(); t = table(judge([net], feed, V, guard=g)); v = score_of(t); row = dict(step=step, loss=float(total/n), validation_score=v, validation=t); total.zero_(); n = 0
                    if speeds:
                        q = [score_of(table(judge([net], feed, V, (10, 35), ('all',), guard=g, slower=VS[:, k]))) for k in (1, 3)]; row['score_all_senders_10_35'] = dict(normal=score_of([r for r in t if r['senders'] == 'all' and r['count'] in (10, 35)]), **{'0.2% speed change': q[0], '1% speed change': q[1]})
                        if kinds: q.append(score_of(table(judge([net], feed, V, (10, 35), ('all',), guard=g, source=bad_of)))); row['score_all_senders_10_35']['imperfect'] = q[-1]
                        v = float(np.mean([v, *q]))
                    row['selection_score'] = v; curve.append(row); a = next(r for r in t if r['senders'] == 'all' and r['count'] == 35); print(step, f"loss {row['loss']:.3f} score {row['validation_score']:.3f} | all/35: found {a['found_share']:.2f} false {a['false_alarms_per_plate']:.2f} dice {a['dice']:.2f} centre {a['centre_mm']} diam {a['diameter_mm']} depth {a['depth_mm']} | {row.get('score_all_senders_10_35', '')} | {spent+time.time()-t0:.0f} s", flush=True)
                    if v > best: best = v; save_torch(best_file, dict(model={k: x.cpu() for k, x in net.state_dict().items()}, model_config=vars(mc), scale=json.dumps(scale), start=start, provenance=json.dumps(dict(meta, step=step, selection_score=v), default=plain)))
                    keep(); report('running'); give_back_memory()
            best_file.replace(path); report('completed'); live.unlink(missing_ok=True)
        except (Stop, KeyboardInterrupt): keep(); report('paused'); raise
        except Exception as e: report(f'failed: {type(e).__name__}: {e}'); raise


def profile():
    with Budget('profile designs') as g:
        P = Plates('train'); truth = torch.stack([truth_maps(d) for d in P.defects]); out = {}; changed = speeds_of('train'); give_back_memory()
        for name, D in DESIGNS.items():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); net = build_model(ModelConfig(**{**MODEL, **D['model']})).cuda(); initialize_center_bias(net); feed = Feed(bare(), **D['feed'], lined_up=True); B = SpeedBatches(P, feed, dict(TRAIN, speed_share=.5, **D.get('train', {})), truth, changed); opt, _ = optimizer_for(net, TRAIN); rng = np.random.default_rng(0); gen = torch.Generator('cuda').manual_seed(0); net.train(); ts = []
            for i in range(60): g.check(force=True); torch.cuda.synchronize(); t = time.perf_counter(); obs, maps, _ = B(rng, gen); L, _ = loss_of(net, obs, maps); opt.zero_grad(); L.backward(); opt.step(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t)
            out[name] = dict(ms_per_step=float(np.mean(ts[10:])*1e3), slowest_ms=float(max(ts[10:])*1e3), peak_mib=torch.cuda.max_memory_allocated()/2**20, weights=sum(p.numel() for p in net.parameters())); print(name, clean(out[name]), flush=True); del net, opt, B, feed, L, obs, maps
        save_json(HERE/'profile.json', clean(out))


# ---------------------------------------------------------------- checks
def imperfect_source(P, kinds, warmer=0): z = imperfect.load(P.split, kinds); return lambda i: imperfect.fixed(P, i, kinds, z, warmer)


def imperfect_check(names):
    """Validation plates with all four imperfections, with each one alone, and with all four plus a 0.5% speed change."""
    with Budget('imperfect check '+' '.join(names)) as g:
        V = Plates('validation'); [imperfect.make('validation', k, g) for k in (('positions',), ('speeds',), imperfect.KINDS)]
        for n in names:
            models, link, f, prov = load([n]); F = Feed(link, **{**f, 'lined_up': True}); out, rows = {}, []
            for case, kinds, w, counts, modes in (('normal', None, 0, (3, 10, 35, 70), ('all', 'P1', 'P1P2')), ('all four', imperfect.KINDS, 0, (3, 10, 35, 70), ('all', 'P1', 'P1P2')), ('all four, 0.5% speed change', imperfect.KINDS, 1, (10, 35), ('all',)), *((k, (k,), 0, (3, 10, 35, 70), ('all',)) for k in imperfect.KINDS)):
                R = judge(models, F, V, counts, modes, repeats=2, guard=g, source=imperfect_source(V, kinds, w) if kinds else None); out[case] = table(R); rows += [dict(r, case=case) for r in R]
            (STORE/f'imperfect_rows_{n}.jsonl').write_text('\n'.join(json.dumps(clean(r)) for r in rows)); save_json(HERE/f'imperfect_{n}.json', clean(dict(made=now(), model=n, plates='40 ARTIFICIAL validation plates', sizes=imperfect.SIZE, cases=out))); print(n, {k: round(score_of(t), 3) for k, t in out.items()}, flush=True)


def helps(base, names):
    """Rule, fixed before the results. Every model started from the same weights and saw the same number of extra steps; `base` without imperfections, the others with one or all.
    An imperfection is kept if training with it raises the average map score on validation plates with that imperfection by at least 0.01, does not lower the score on plates with all
    four (average not below), and does not clearly hurt normal plates (95% interval of the paired difference not completely below 0)."""
    def per(n): by = {}; [by.setdefault(r['case'], {}).setdefault(r['plate'], []).append(float(combine(CFG, np.array(r['errors'])))) for r in map(json.loads, (STORE/f'imperfect_rows_{n}.jsonl').read_text().splitlines()) if r['defects']]; return {c: {p: float(np.mean(v)) for p, v in q.items()} for c, q in by.items()}
    B = per(base); out = {}
    for n in names:
        q = per(n); d = {c: interval([q[c][p]-B[c][p] for p in sorted(B[c])]) for c in B}; kinds = json.loads(torch.load(STORE/f'models/{n}.pt', weights_only=True, mmap=True)['provenance'])['train_config'].get('imperfect', []); out[n] = dict(kinds=kinds, scores={c: float(np.mean(list(v.values()))) for c, v in q.items()}, minus_without=d)
    save_json(HERE/'imperfect_helps.json', clean(dict(rule=helps.__doc__, without=dict(name=base, scores={c: float(np.mean(list(v.values()))) for c, v in B.items()}), trained_with=out))); print(json.dumps(clean(out), indent=1))


def load(names, folder=None):
    """Models with the inputs they were trained with. Names of the current models (m0 ...) are found in the old folder."""
    paths = [(STORE/f'models/{n}.pt') if (STORE/f'models/{n}.pt').exists() else OUT/f'models/{n}.pt' for n in names]; models, scale, start, prov = load_models(paths); feeds = [p.get('feed', {}) for p in prov]
    if any(f != feeds[0] for f in feeds): raise ValueError('these models need different inputs')
    link = Linked(models, scale, start) if all(m.config.physics_mode == 'none' for m in models) else bare(start=start); return models, link, feeds[0], prov


def brief(t): return {f"{r['senders']} {r['count']}": {k: round(r[k], 3) if r[k] is not None else None for k in ('found_share', 'false_alarms_per_plate', 'dice', 'centre_mm', 'diameter_mm', 'depth_mm', 'score')} for r in t}


def speed_table(models, feed, P, VS, g, counts=(10, 35), repeats=1): return {f'{100*s:g}%': table(judge(models, feed, P, counts, ('all',), repeats, g, slower=VS[:, k])) for k, s in enumerate(STEPS_SLOWER)}


def check(names, together=False):
    """Every named model alone (or all together as one ensemble) on validation plates. Models without lining up are also tried with it, to separate the two effects."""
    with Budget('check '+' '.join(names)) as g:
        V = Plates('validation'); VS = speeds_of('validation')[1]
        for group in [names] if together else [[n] for n in names]:
            models, link, f, prov = load(group); out = dict(made=now(), models=group, plates='40 ARTIFICIAL validation plates', feed=f, variants={}); rows = judge(models, Feed(link, **f), V, (3, 10, 35, 70), repeats=3, guard=g); out['normal'] = table(rows); (STORE/f"check_rows_{'+'.join(group)}.jsonl").write_text('\n'.join(json.dumps(clean(r)) for r in rows))
            kinds = {'as trained': {}} if f.get('lined_up') else {'as trained': {}, 'healthy recordings lined up first': dict(lined_up=True)}
            for k, extra in kinds.items(): F = Feed(link, **{**f, **extra}); out['variants'][k] = dict(no_change=table(judge(models, F, V, (10, 35), ('all',), guard=g)), **speed_table(models, F, V, VS, g)); print(group, k, {s: [round(r['score'], 3) for r in t] for s, t in out['variants'][k].items()}, flush=True)
            out['validation_score'] = score_of(out['normal']); save_json(HERE/f"check_{'+'.join(group)}.json", clean(out)); print(group, 'score', round(out['validation_score'], 3), json.dumps(brief([r for r in out['normal'] if r['count'] in (10, 35)])), flush=True)


def lineup():
    """Left-over difference after subtracting, on TRAINING plates, against the true change caused by the defects, with 1, 5 and 35 recordings per scan."""
    from .feed import estimate, line_up
    with Budget('check lining up') as g:
        P = Plates('train'); S, D = speeds_of('train'); rows = []; healthy = [i for i, d in enumerate(P.defects) if not len(d)]; rng = np.random.default_rng(0); size = lambda v: float(v.square().mean().sqrt())
        for i in [*healthy, *[i for i, d in enumerate(P.defects) if len(d)][:60]]:
            for j in range(-1, 3):
                s = 0. if j < 0 else float(S[i, j]); raw, base = P.fixed(i) if j < 0 else P.fixed(i, stretched=(D[i, j].float(), 0.));
                for n in (1, 5, 35): o = torch.tensor(rng.permutation(280)[:n], device='cuda'); u = P.unit[P.freq[o]][:, None]; e = estimate(raw[o], base[o], P.freq[o]); R = dict(defects=len(P.defects[i]), slower=s, count=n, true=size(P.D[i, P.und[o]].float()), plain=size((raw[o]-base[o])/u), lined_up=size((raw[o]-line_up(raw[o], base[o], P.freq[o], e.expand(n)))/u), error=float((e-s).abs())); rows.append(R)
            g.check()
        out = {}
        for lo, hi in ((-1, 1e-9), (1e-9, .0015), (.0015, .003), (.003, .0075), (.0075, .02)):
            for h in (True, False):
                for n in (1, 5, 35): R = [r for r in rows if lo < abs(r['slower']) <= hi and (r['defects'] == 0) == h and r['count'] == n]; out[f"{'healthy' if h else 'damaged'} plates, {max(lo, 0)*100:.2f}-{hi*100:.2f}%, {n} recordings"] = {k: float(np.median([r[k] for r in R])) for k in ('true', 'plain', 'lined_up', 'error')} | dict(error_worst_tenth=float(np.quantile([r['error'] for r in R], .9)), cases=len(R))
        save_json(HERE/'lineup.json', clean(dict(unit='strength relative to the healthy signal; noise alone gives about 0.03', results=out))); [print(k, clean(v), flush=True) for k, v in out.items()]


# ---------------------------------------------------------------- why are training defects missed?
def why():
    """Free checks with models that already exist, on their own TRAINING plates and on validation plates."""
    from .signals import Maker, load_fit
    with Budget('why defects are missed') as g:
        P, V = Plates('train'), Plates('validation'); out = dict(made=now(), models={}); M = Maker(load_fit()); power = []
        for i, d in enumerate(P.defects):                       # strength of every defect's own change, in units of the noise of the difference
            for q in d: c = (M.change([q]).reshape(28, 5, T)/P.unit[None, :, None]).square().mean(-1).flatten(); power.append((i, *q, float(c[P.und.cpu().to(c.device)].mean().sqrt())/(WORLD['noise']*2**.5)))
            g.check()
        W = np.array(power); own = {}
        for name in ('pilot_a', 'pilot_b', 'pilot_c', 'm0', 'fewer_50', 'fewer_100'):
            if not (OUT/f'models/{name}.pt').exists(): continue
            models, link, f, prov = load([name]); F = Feed(link, **f); Q = P if not name.startswith('fewer') else Plates('train_'+name.split('_')[1]); a = judge(models, F, Q, (35, 70), ('all',), guard=g); b = judge(models, F, V, (35, 70), ('all',), guard=g); cfg = models[0].config; steps = prov[0].get('train_config', {}).get('steps'); out['models'][name] = dict(training_plates=len(Q), steps=steps, width=cfg.width, embedding=cfg.embedding, spatial_grid=cfg.spatial_grid, own_training_plates=table(a), validation=table(b)); own[name] = a; print(name, steps, 'training', brief(table(a)), 'validation', brief(table(b)), flush=True)
        R = [r for r in own['m0'] if r['count'] == 35 and r['defects']]; got = {(r['index'], *np.round(m['true'], 3)) for r in R for m in r['matched']}; F = [(tuple(w), (int(w[0]), *np.round(w[1:5], 3)) in got) for w in W]; rel = {i: max(w[5] for w in W if w[0] == i) for i in set(W[:, 0])}; many = {i: sum(w[0] == i for w in W) for i in set(W[:, 0])}
        def groups(value, edges): return {f'{a:g} to {b:g}': dict(defects=len(q), found=float(np.mean(q)) if q else None) for a, b in zip(edges[:-1], edges[1:]) for q in [[ok for w, ok in F if a <= value(w) < b]]}
        far = lambda w: float(np.hypot(*(OPT.sensors-np.array(w[1:3])).T).min()); out['m0_on_its_training_plates_35_recordings'] = dict(by_strength_over_noise=groups(lambda w: w[5], [0, 1, 2, 4, 8, 100]), by_strength_relative_to_strongest_defect_on_the_plate=groups(lambda w: w[5]/rel[w[0]], [0, .25, .5, .75, .9999, 1.1]), by_number_of_defects=groups(lambda w: many[w[0]], [1, 2, 3, 4]), by_diameter_mm=groups(lambda w: w[3], [10, 20, 30, 40.1]), by_depth_mm=groups(lambda w: w[4], [.5, 1, 1.5, 2.1]), by_distance_to_nearest_sensor_mm=groups(far, [0, 60, 100, 150, 400])); save_json(HERE/'why.json', clean(out)); print(json.dumps(clean(out['m0_on_its_training_plates_35_recordings']), indent=1))


def echoes_in(P, gen):
    """Healthy recordings with one or two added weak echoes of known arrival time: volts, healthy volts, option numbers, times (us)."""
    def batch(n, echoes):
        o = torch.randint(0, 280, (n,), device='cuda', generator=gen); f = P.freq[o]; t = torch.rand(n, echoes, device='cuda', generator=gen)*220+60; a = torch.rand(n, echoes, device='cuda', generator=gen)*.15+.05
        x = (torch.arange(T, device='cuda')*.2)[None, None]-t[..., None]; hz = torch.tensor(KHZ, device='cuda')[f][:, None, None]*1e-3; d = 5/hz; w = torch.where((x >= 0) & (x <= d), torch.sin(torch.pi*x/d)**2*torch.sin(2*torch.pi*hz*x), 0.); n2 = P.noise((n, 2), gen)*WORLD['noise']; H = P.H[P.und[o]]; return P.volts(H+(w*a[..., None]).sum(1)+n2[:, 0], o), P.volts(H+n2[:, 1], o), o, t
    return batch


def study(features, batch, link, g, train=(), echoes=1, steps=2500):
    """A small network learns to read the echo times from `features`. Its error on new recordings shows how much timing detail is left there."""
    def take(n): raw, base, o, t = batch(n, echoes); return link.inputs(raw, base, o), t.sort(1).values, link.ctx[1, o, 4:5]
    with torch.no_grad(): size = features(take(4)[0]).shape[1]
    body = torch.nn.Sequential(torch.nn.LayerNorm(size+1), torch.nn.Linear(size+1, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU()).cuda(); head = torch.nn.Linear(512, echoes).cuda(); ps = [*body.parameters(), *head.parameters(), *train]; opt = torch.optim.AdamW(ps, 1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps)
    def read(x, f):
        with torch.set_grad_enabled(bool(train) and torch.is_grad_enabled()): z = features(x)
        return head(body(torch.cat([z, f], 1)))*110+170
    for _ in range(steps): x, t, f = take(512); L = torch.nn.functional.smooth_l1_loss(read(x, f), t, beta=2.); opt.zero_grad(); L.backward(); opt.step(); sch.step(); g.check()
    with torch.no_grad(): e = torch.cat([(read(x, f)-t).abs().flatten() for x, t, f in [take(512) for _ in range(8)]])
    return dict(median_error_us=float(e.median()), worst_tenth_us=float(e.quantile(.9)), median_error_as_path_mm=float(e.median())*3.)


class Early(torch.nn.Module):
    def __init__(s, net, k): super().__init__(); s.net = net[:k]
    def forward(s, x): return s.net(x).flatten(1)


def probe():
    """One echo of known arrival time is added to healthy recordings. A small network reads the time back, from different places inside the model.

    If the time can be read well before the squeeze to one list of 256 numbers but not after it, detail is lost there."""
    with Budget('timing probe') as g:
        P = Plates('train', data=None); models, link, _, _ = load(['m0']); m = models[0]; batch = echoes_in(P, torch.Generator('cuda').manual_seed(5)); out = {}; torch.manual_seed(1); fresh = {f'trained only for reading times, final list, steps of {q*.2:.1f} us': ModelConfig(**{**MODEL, **k}) for q, k in ((32, {}), (16, dict(temporal_stride=16, temporal_bins=125)))}
        places = {'the final list of 256 numbers (current model)': lambda x: m.encoder(x), 'just before it: 63 time steps of 6.4 us (current model)': Early(m.encoder.temporal, 4)}
        def note(name, echoes, r): out[f'{name} | {echoes} echo{"es" if echoes > 1 else ""}'] = r; print(name, echoes, clean(r), flush=True)
        for echoes in (1, 2):
            for name, f in places.items(): note(name, echoes, study(f, batch, link, g, echoes=echoes))
            for name, q in fresh.items(): e = build_model(q).cuda().encoder; note(name, echoes, study(e, batch, link, g, tuple(e.parameters()), echoes))
        save_json(HERE/'probe.json', clean(dict(task='read the arrival time of 1 or 2 weak echoes (5-20% of the healthy signal) in noise', path='1 us is about 3 mm of path for the slower wave type', results=out)))


def handed_over(m):
    """What the part of the model that makes the map gets from every recording."""
    c = m.config; q = {}
    if c.architecture == 'accuracy': q['64 time steps'] = lambda x: m.encoder(x)[0].flatten(1); return q
    q['list of 256 numbers'] = lambda x: m.encoder(x)
    if c.arrival_lookup: q['time steps used for the lookup'] = lambda x: m.arrivals.steps(m.encoder.temporal[0](x)).flatten(1)
    return q


def timing(names):
    """The timing test for trained models, on what each design hands over to its map part. Same echoes and same reading network for all."""
    with Budget('timing test '+' '.join(names)) as g:
        P = Plates('train', data=None); f = HERE/'timing.json'; out = json.loads(f.read_text()) if f.exists() else {}
        for n in names:
            models, link, _, _ = load([n]); out[n] = {}
            for place, q in handed_over(models[0]).items():
                for echoes in (1, 2): torch.manual_seed(1); r = study(q, echoes_in(P, torch.Generator('cuda').manual_seed(5)), link, g, echoes=echoes); out[n][f'{place} | {echoes} echo{"es" if echoes > 1 else ""}'] = r; print(n, '|', place, echoes, clean(r), flush=True)
            save_json(f, clean(out))


def compare(names):
    """Which design is best on validation plates? Rule, fixed before the results: highest map score. Designs whose paired 95% interval against the best one includes 0
    are "about equally good"; among them the one with most defects found within 3 mm wins."""
    R = {n: [json.loads(l) for l in (STORE/f'check_rows_{n}.jsonl').read_text().splitlines()] for n in names}; R = {n: [r for r in v if r['defects']] for n, v in R.items()}; out = {}
    def per(rows, f): by = {}; [by.setdefault(r['plate'], []).append(f(r)) for r in rows]; return {p: float(np.mean(v)) for p, v in by.items()}
    score = {n: per(v, lambda r: float(combine(CFG, np.array(r['errors'])))) for n, v in R.items()}; far = lambda m: float(np.hypot(m['found'][0]-m['true'][0], m['found'][1]-m['true'][1])); best = max(names, key=lambda n: np.mean(list(score[n].values())))
    key = lambda r, m: (r['plate'], r['senders'], r['repeat'], r['count'], *np.round(m['true'], 3)); found = {n: {key(r, m): far(m) for r in v for m in r['matched']} for n, v in R.items()}; common = set.intersection(*[set(v) for v in found.values()])
    for n in names: total = sum(r['defects'] for r in R[n]); d = list(found[n].values()); out[n] = dict(score=float(np.mean(list(score[n].values()))), minus_best=interval([score[n][p]-score[best][p] for p in sorted(score[n])]) if n != best else None, found_share=len(d)/total, found_within_3_mm=sum(v <= 3 for v in d)/total, median_centre_error_mm=float(np.median(d)) if d else None, median_centre_error_same_defects_mm=float(np.median([found[n][k] for k in common])) if common else None)
    save_json(HERE/f"compare_{'+'.join(names)}.json", clean(dict(rule=compare.__doc__, best_score=best, defects_found_by_all=len(common), designs=out))); print('best score:', best); [print(n, clean(v), flush=True) for n, v in out.items()]


# ---------------------------------------------------------------- the last test
def digest(paths): h = hashlib.sha256(); [h.update(p.read_bytes()) for p in paths]; return h.hexdigest()[:16]


def code(): root = HERE.parents[2]; return digest(sorted(p for d in ('rehearsal', 'adaptive_ai', 'reconstruction_ai', 'plate_recordings', 'traxis') for p in (root/d).glob('*.py') if p.name not in ('plots.py', 'optional.py', 'improve_plots.py')))


def freeze(names):
    if FREEZE.exists(): raise SystemExit('already frozen')
    cur = models_used(); files = lambda n: [(STORE/f'models/{k}.pt') if (STORE/f'models/{k}.pt').exists() else OUT/f'models/{k}.pt' for k in n]
    save_json(FREEZE, dict(frozen=now(), new=names, current=cur, new_hash=digest(files(names)), current_hash=digest(files(cur)), code=code(), plates=f'60 new ARTIFICIAL plates (split {NEW}, mix {SPLITS[NEW]}), made after this file', main_result='map score with 35 recordings from all senders on the damaged plates, new version minus current 3 models together, paired 95% interval', also='all counts and senders, defects found, targets, sizes, wave-speed changes of 0.1, 0.2, 0.5 and 1% with the same recordings; the same plates with all four imperfections (imperfect.py), without and with a 0.5% speed change; the first current model alone for a one-against-one comparison', repeats=3)); print(FREEZE.read_text())


def final(dry=None):
    """dry = model names: only tries this code on 4 validation plates. Nothing is saved and the new plates are not made."""
    files = lambda n: [(STORE/f'models/{k}.pt') if (STORE/f'models/{k}.pt').exists() else OUT/f'models/{k}.pt' for k in n]; split, reps = ('validation', 1) if dry else (NEW, 3)
    if dry: z = dict(new=dry, current=models_used(), plates='4 validation plates, only to try the code')
    else:
        z = json.loads(FREEZE.read_text())
        if (HERE/'final.json').exists(): raise SystemExit('the new plates were already used once')
        if (z['code'], z['new_hash'], z['current_hash']) != (code(), digest(files(z['new'])), digest(files(z['current']))): raise SystemExit('something changed after the freeze')
    from .signals import Maker, load_fit
    from .test2 import by_size, pairs, uncertainty
    with Budget('final test, dry run' if dry else 'final test on new plates', 0.) as g:
        f = OUT/f'artificial/{NEW}.pt'
        if not dry and not f.exists(): save_torch(f, plates_module.make(NEW, Maker(load_fit()), g))
        make_slower(split, g); imperfect.make(split, imperfect.KINDS, g); P = Plates(split); some = [i for i, d in enumerate(P.defects) if len(d)][:4] if dry else None
        if not dry:
            key = lambda d: json.dumps(np.round(d, 2).tolist()); old = {key(d) for s in SPLITS if s != NEW for d in Plates(s, 'cpu').defects if len(d)}
            if any(key(d) in old for d in P.defects if len(d)): raise SystemExit('a new plate repeats an old layout')
        VS = speeds_of(split)[1]; out = dict(made=now(), plates=z['plates'], kind='ARTIFICIAL - NOT REALISTIC', versions={}); sc, saved = {}, {}
        for name, group in {'current (3 models)': z['current'], 'current (1 model)': z['current'][:1], 'new': z['new'], **({'new (1 model)': z['new'][:1]} if len(z['new']) > 1 else {})}.items():
            models, link, fd, prov = load(group); t0 = time.time()
            if not dry and any(set(P.ids) & set(p['training_groups']+p['validation_groups']) for p in prov): raise SystemExit('a model knows a test plate')
            keep = {}; F = Feed(link, **fd); go = lambda counts, modes=('all', 'P1', 'P1P2'), **k: judge(models, F, P, counts, modes, reps, g, plates=some, **k); rows = go((1, 3, 5, 10, 20, 35, 70), keep=keep)
            extra = {f'{100*s:g}% speed change': go((10, 35), ('all',), slower=VS[:, k]) for k, s in enumerate(STEPS_SLOWER)} | {'imperfect': go((10, 35), source=imperfect_source(P, imperfect.KINDS)), 'imperfect, 0.5% speed change': go((10, 35), ('all',), source=imperfect_source(P, imperfect.KINDS, 1))}
            saved[name] = keep
            if not dry: (STORE/f"final_rows_{name.replace(' ', '_')}.jsonl").write_text('\n'.join(json.dumps(clean(r)) for r in rows+[dict(r, case=s) for s, q in extra.items() for r in q]))
            def per(R, v, mode='all', n=35): by = {}; [by.setdefault(r['plate'], []).append(v(r)) for r in R if r['defects'] and r['senders'] == mode and r['count'] == n]; return {p: float(np.mean(q)) for p, q in by.items()}
            val = dict(score=lambda r: float(combine(CFG, np.array(r['errors']))), found=lambda r: len(r['matched'])/r['defects'], within_3_mm=lambda r: sum(np.hypot(m['found'][0]-m['true'][0], m['found'][1]-m['true'][1]) <= 3 for m in r['matched'])/r['defects'], dice=lambda r: 1-r['errors'][1]); sc[name] = {k: per(rows, v) for k, v in val.items()} | {f'score {s}': per(q, val['score']) for s, q in extra.items()} | {f'found {s}': per(q, val['found']) for s, q in extra.items()} | {f'score {m}': per(rows, val['score'], m) for m in ('P1', 'P1P2')}
            out['versions'][name] = dict(models=group, averages={k: float(np.mean(list(v.values()))) for k, v in sc[name].items()}, results=table(rows), by_defects={k: table([r for r in rows if r['defects'] == k and r['senders'] == 'all']) for k in (1, 2, 3) if any(r['defects'] == k for r in rows)}, by_size=by_size(rows, P), uncertainty=uncertainty(rows), hard_pairs=pairs(rows, P), other_cases={s: table(q) for s, q in extra.items()}); print(name, f'{time.time()-t0:.0f} s', json.dumps(brief([r for r in out['versions'][name]['results'] if r['count'] in (10, 35, 70)])), {k: round(v, 3) for k, v in out['versions'][name]['averages'].items()}, flush=True)
        diff = lambda a, b: {k: interval([sc[a][k][p]-sc[b][k][p] for p in sorted(sc[a][k])]) for k in sc[a]}; out['new_minus_current'] = diff('new', 'current (3 models)'); out['new_minus_current_one_model'] = diff('new (1 model)' if 'new (1 model)' in sc else 'new', 'current (1 model)')
        if not dry: save_torch(STORE/'final_maps.pt', saved); save_json(HERE/'final.json', clean(out))
        json.dumps(clean(out)); print(json.dumps(clean(dict(against_3=out['new_minus_current'], one_against_one=out['new_minus_current_one_model'])), indent=1))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('step', choices=('plates', 'why', 'probe', 'lineup', 'profile', 'fit', 'check', 'timing', 'compare', 'imperfect', 'helps', 'freeze', 'final')); a.add_argument('--name'); a.add_argument('--names', nargs='+'); a.add_argument('--design', choices=tuple(DESIGNS)); a.add_argument('--steps', type=int); a.add_argument('--seed', type=int, default=0); a.add_argument('--speeds', action='store_true'); a.add_argument('--together', action='store_true'); a.add_argument('--imperfect', nargs='+', default=[], choices=imperfect.KINDS); a.add_argument('--init'); a.add_argument('--dry', nargs='+'); a.add_argument('--set', nargs='*', default=[]); a.add_argument('--train', nargs='*', default=[]); v = a.parse_args(); kv = lambda x: {k: json.loads(w) for k, w in (i.split('=') for i in x)}
    main({'plates': make_plates, 'why': why, 'probe': probe, 'lineup': lineup, 'profile': profile, 'fit': lambda: fit(v.name, v.design, v.seed, kv(v.set), {**kv(v.train), **({'steps': v.steps} if v.steps else {})}, v.speeds, kinds=tuple(k for k in imperfect.KINDS if k in v.imperfect), init=v.init), 'check': lambda: check(v.names, v.together), 'timing': lambda: timing(v.names), 'compare': lambda: compare(v.names), 'imperfect': lambda: imperfect_check(v.names), 'helps': lambda: helps(v.names[0], v.names[1:]), 'freeze': lambda: freeze(v.names), 'final': lambda: final(v.dry)}[v.step])
