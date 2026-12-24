"""TEST 3: the adaptive AI on the reconstruction AI's own maps. The missing training loop for real maps, and the fair comparison.

  python -B -m rehearsal.pick rule          sensitivity table, then tune the uncertainty rule on validation plates and freeze it
  python -B -m rehearsal.pick lists         fixed lists chosen on validation plates
  python -B -m rehearsal.pick time          how long does label making take?
  python -B -m rehearsal.pick labels        make the labels once (training plates only); continues after a stop
  python -B -m rehearsal.pick fit --name s0 --seed 0
  python -B -m rehearsal.pick compare --split pick_validation --name val --selector s0
Reused from adaptive_ai unchanged: inputs, network, scale, loss, rule, methods, score, matching, statistics."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from adaptive_ai import selector as S
from adaptive_ai.adapter import check_unseen
from adaptive_ai.compare import interval, summarize
from adaptive_ai.methods import FixedList, Random, Rule, unsure
from adaptive_ai.options import subset_for_real_models
from adaptive_ai.rule import Geometry, rule_score
from adaptive_ai.score import SmoothTruth, combine
from adaptive_ai.setup import symmetries
from adaptive_ai.train import TRAIN as BASE, loss_fn

from .common import CFG, Guard, HERE, KHZ, OPT, OUT, RESULTS, clean, main, now, save_json, save_torch, seed_of
from .connect import Judge, Linked, RealScans, encode_plates, load_models
from .plates import WORLD, Plates
from .recon import OPTIONS, allowed_senders

MODELS = ('m0', 'm1', 'm2'); FOLDER = OUT/'pick'; STEPS = 30; MODES = ('all', 'P1', 'P1P2'); RULE = RESULTS/'rule.json'; LISTS = RESULTS/'fixed_lists.json'
LABELS = dict(passes=8, behaviours=['random', 'rule', 'fixed list'], points=((0, 2), (2, 6), (6, 13), (13, 30)), random=32, promising=16, senders=dict(all=.55, few=.15, P1=.15, P1P2=.15), hide_healthy=.1)


def digest(paths): h = hashlib.sha256(); [h.update(Path(p).read_bytes()) for p in paths]; return h.hexdigest()[:16]


def models_used():
    f = RESULTS/'models_used.json'; return json.loads(f.read_text())['models'] if f.exists() else list(MODELS)


def link_up(names=None, folder='models'):
    paths = [OUT/f'{folder}/{n}.pt' for n in names or models_used()]; m, scale, start, prov = load_models(paths); L = Linked(m, scale, start); L.change_level = torch.tensor(change_level(L), device='cuda'); L.source = digest(paths); L.provenance = prov; return L


def change_level(link):
    """Typical strength of the scaled change per frequency on artificial TRAINING plates; stands in when no healthy recording exists."""
    f = RESULTS/'change_level.json'
    if not f.exists():
        P = Plates('train'); e = torch.stack([(lambda a, b: link.inputs(a, b)[:, 1].square().mean(1).sqrt())(*P.fixed(i)) for i in range(0, 300, 3)]).mean(0); save_json(f, [float(e[OPT.freq == k].mean()) for k in range(5)])
    return json.loads(f.read_text())


def check_new(link, P):
    """Refuses plates the reconstruction models were trained or selected on, by name and by layout."""
    check_unseen([(i, i) for i in P.ids], link.provenance, P.split)
    old = {json.dumps(np.round(d, 2).tolist()) for s in ('train', 'validation') for d in Plates(s, 'cpu').defects if len(d)}
    if any(json.dumps(np.round(d, 2).tolist()) in old for d in P.defects if len(d)): raise ValueError('same layout as a reconstruction plate')


def sensitivity():
    """[140] signal-to-noise of defects per path and frequency, measured on artificial TRAINING plates with one defect."""
    P = Plates('train'); one = [i for i, d in enumerate(P.defects) if len(d) == 1]; s = P.D[one].float().square().mean(-1).mean(0).sqrt()/WORLD['noise']; return (s/s.mean()).cpu().numpy()


def geometry(rule=None):
    c = copy.deepcopy(CFG); c['rule'].update(rule if rule is not None else json.loads(RULE.read_text())['chosen']); return Geometry(c, OPT, 'cuda', sensitivity())


# ---------------------------------------------------------------- running scans
def scan(link, P, plates, policy, mode='all', steps=STEPS, draw=0, repeats=None, guard=None, name='', cache=None, healthy=True, available=None):
    """Runs one policy on several plates and scores the map after every measurement with the strict score."""
    enc = cache or encode_plates(link, P, plates, draw, healthy); av = np.stack([OPTIONS[mode] if available is None else available]*len(plates)); s = RealScans(link, *enc, range(len(plates)), [healthy]*len(plates), av); J = [Judge(P.defects[i]) for i in plates]; who = [SimpleNamespace(id=P.ids[i], defects=P.defects[i]) for i in plates]
    if hasattr(policy, 'repeats'): policy.repeats = repeats or [0]*len(plates)
    if hasattr(policy, 'reset'): policy.reset(who, [draw]*len(plates))
    E = np.full((len(plates), steps, 7), np.nan); F = E.copy(); M = np.zeros((len(plates), steps), bool); t = time.perf_counter()
    for k in range(steps):
        s.acquire(policy(s.view(policy.needs_maps))); m = {q: v.float().cpu() for q, v in s.maps().items()}
        for i, j in enumerate(J): r = j(m, i); E[i, k], F[i, k], M[i, k] = r['errors'], r['facts'], r['met']
        if guard: guard.check()
    log = getattr(policy, 'log', None); t = time.perf_counter()-t
    return [dict(method=name, view='normal', senders=mode, plate=P.ids[p], draw=draw, repeat=(repeats or [0]*len(plates))[i], options=np.array(s.history[i]), errors=E[i], facts=F[i], met=M[i], fallbacks=len(log[i]) if log else 0, seconds=t/len(plates)) for i, p in enumerate(plates)]


def curve(runs, damaged=True):
    """[plates, steps] score, repeats averaged inside a plate first."""
    by = {}; [by.setdefault(r['plate'], []).append(combine(CFG, r['errors'])) for r in runs if np.isnan(r['errors'][0, 0]) != damaged]; return np.stack([np.mean(by[k], 0) for k in sorted(by)])


def make_methods(geo, mode, selectors=()):
    L = json.loads(LISTS.read_text())['lists']; m = {'random': Random(OPT, True), 'random without reverses': Random(OPT, False), 'fixed list': FixedList(OPT, [[o] for o in L[mode]]), 'uncertainty rule': Rule(geo)}
    for s in selectors: m[f'adaptive AI {s}' if len(selectors) > 1 else 'adaptive AI'] = load_selector(s, geo)
    return m


def load_selector(name, geo): return S.load(FOLDER/f'{name}.pt', geo)[0]


# ---------------------------------------------------------------- tuning the rule and choosing the fixed lists
def tune_rule():
    if RULE.exists(): print('rule already frozen'); return
    with Guard('tune rule') as g:
        link = link_up(); P = Plates('pick_validation'); check_new(link, P); idx = [i for i, d in enumerate(P.defects) if len(d)]; enc = encode_plates(link, P, idx); d = CFG['rule']; rows = []
        base = {k: d[k] for k in ('look_mm', 'focus', 'novelty', 'novelty_power')}; tries = [base]; rng = np.random.default_rng(seed_of('rule search'))
        while len(tries) < 20: t = dict(look_mm=float(rng.choice([20, 40, 70, 120])), focus=float(rng.choice([1, 2, 4])), novelty=float(rng.choice([.5, 1, 2, 4, 8])), novelty_power=float(rng.choice([.5, 1, 2, 4]))); tries += [t] if t not in tries else []
        rng = np.random.default_rng(seed_of('rule search, wider'))                        # the best of the first 20 was at the edge, so 20 more beyond it
        while len(tries) < 40: t = dict(look_mm=float(rng.choice([100, 150, 250])), focus=float(rng.choice([2, 4, 6])), novelty=float(rng.choice([2, 4, 8, 16])), novelty_power=float(rng.choice([2, 4, 6, 8]))); tries += [t] if t not in tries else []
        for t in tries:
            geo = geometry(t); v = [float(curve(scan(link, P, idx, Rule(geo), m, guard=g, cache=enc)).mean()) for m in ('all', 'P1P2')]; rows.append(dict(t, score_all=v[0], score_P1P2=v[1])); print(clean(rows[-1]), flush=True)
        best = max(rows, key=lambda r: r['score_all']); save_json(RULE, clean(dict(chosen={k: best[k] for k in base}, tried=rows, plates='artificial pick_validation, damaged only', models=models_used(), models_hash=link.source, sensitivity=sensitivity(), frozen=now())))


def make_lists():
    """Greedy: at each step the measurement that improves the average smooth score of the validation plates most. One list per sender group, no reverses."""
    if LISTS.exists(): print('fixed lists already chosen'); return
    with Guard('fixed lists') as g:
        link = link_up(); P = Plates('pick_validation'); idx = [i for i, d in enumerate(P.defects) if len(d)]; enc, en = encode_plates(link, P, idx); truth = [SmoothTruth(CFG, P.defects[i], 'cuda') for i in idx]; out, scores = {}, {}
        for mode in MODES:
            s = RealScans(link, enc, en, range(len(idx)), available=np.stack([OPTIONS[mode]]*len(idx))); chosen = []; sc = []
            for k in range(STEPS):
                ok = OPTIONS[mode].copy(); ok[chosen] = False; ok[OPT.reverse[chosen]] = False; o = np.flatnonzero(ok if mode != 'all' else ok & (OPT.tx < OPT.rx)); gain = torch.stack([s.what_if(i, o, t)[0] for i, t in enumerate(truth)]).mean(0); chosen.append(int(o[int(gain.argmax())])); s.acquire([chosen[-1]]*len(idx)); sc.append(float(gain.max())); g.check()
            out[mode] = chosen; scores[mode] = sc; print(mode, [OPT.name(o) for o in chosen], round(g.elapsed()), 's', flush=True)
        save_json(LISTS, dict(lists=out, gains=scores, plates='artificial pick_validation, damaged only', models_hash=link.source, made=now()))


# ---------------------------------------------------------------- labels
def label_batch(link, P, geo, inputs, group, name, key, c, g, lists):
    """One batch of practice scans with one behaviour. At each sample point: network inputs, and the true improvement of the tested options."""
    rng = np.random.default_rng(seed_of('labels', *key)); mode = rng.choice(list(c['senders']), p=list(c['senders'].values())); av = allowed_senders(rng, mode); healthy = rng.random() >= c['hide_healthy']; enc = encode_plates(link, P, group, f'labels-{key[0]}', healthy); b = len(group); s = RealScans(link, *enc, range(b), [healthy]*b, np.stack([av]*b)); truth = [SmoothTruth(CFG, P.defects[i], 'cuda') for i in group]
    pol = {'random': lambda: Random(OPT, True), 'rule': lambda: Rule(geo), 'fixed list': lambda: FixedList(OPT, [[o] for o in lists[mode if mode in lists else 'all']])}[name](); most = min(STEPS, len({frozenset((int(OPT.und[o]),)) for o in np.flatnonzero(av)})); points = sorted({int(rng.integers(a, min(z, most))) for a, z in c['points'] if a < most}); parts = []
    if hasattr(pol, 'reset'): pol.repeats = [seed_of(*key) % 10**6]*b; pol.reset([SimpleNamespace(id=P.ids[i]) for i in group], [0]*b)
    for k in range(points[-1]+1):
        if k in points:
            v = s.view(); x = inputs(v); rule = x['rule'].cpu().numpy(); rem = v.remaining.cpu().numpy(); gain = torch.zeros(b, OPT.n); tested = torch.zeros(b, OPT.n, dtype=torch.bool); base = []
            for i in range(b): o = subset_for_real_models(rng, rem[i], rule[i], c['random'], c['promising']); d, now_ = s.what_if(i, o, truth[i]); gain[i, o] = d.float().cpu(); tested[i, o] = True; base.append(float(now_)); g.check()
            parts.append(dict(image=x['image'].half().cpu(), facts=x['facts'].cpu(), globals=x['globals'].cpu(), ok=x['ok'].cpu(), tested=tested, gain=gain, base=torch.tensor(base), summary=S.summary(x).cpu(), count=torch.full((b,), k)))
        if k < points[-1]: s.acquire(pol(s.view(pol.needs_maps)))
    return dict({q: torch.cat([p[q] for p in parts]) for q in parts[0]}, plate=[P.ids[i] for i in group]*len(points), behaviour=name, senders=str(mode), healthy=bool(healthy))


def label_setup(link, geo): return digest([RULE, LISTS, RESULTS/'signal_scales.json', HERE/'signals.py', HERE/'plates.py'])+link.source


def make_labels(seconds=None):
    """seconds: only measure the speed."""
    c = LABELS; folder = FOLDER/'labels'
    with Guard('time labels' if seconds else 'make labels') as g:
        link = link_up(); geo = geometry(); inputs = S.Inputs(geo); P = Plates('pick_train'); check_new(link, P); lists = json.loads(LISTS.read_text())['lists']; stamp = label_setup(link, geo); info = folder/'made_with.json'
        if not seconds:
            if info.exists() and json.loads(info.read_text())['stamp'] != stamp: raise ValueError('models, signals, noise, scales, rule or score changed: move the old labels away and make new ones')
            save_json(info, dict(stamp=stamp, settings=c, plates=P.ids))
        n = states = 0
        for r in range(c['passes']):
            for h, name in enumerate(c['behaviours']):
                order = np.random.default_rng(seed_of('label order', r, h)).permutation(len(P)).tolist()
                for j in range(0, len(P), 11):
                    f = folder/f'{r}-{h}-{j:03d}.pt'
                    if f.exists() and not seconds: continue
                    d = label_batch(link, P, geo, inputs, order[j:j+11], name, (r, h, j), c, g, lists); n += int(d['tested'].sum()); states += len(d['count'])
                    if not seconds: save_torch(f, d)
                    if seconds and g.elapsed() > seconds: print(json.dumps(dict(states=states, tested_options=n, seconds=round(g.elapsed(), 1), options_per_second=round(n/g.elapsed())))); return
            print('pass', r, 'done', round(g.elapsed()), 's', states, 'sample points', n, 'tested options', flush=True)


# ---------------------------------------------------------------- training the selector
def fit(name, seed, settings=None):
    """The simple recipe: frozen rule + learned correction, no practice with its own choices (DAgger), no fixed start."""
    c = {**BASE, **(settings or {})}; path = FOLDER/f'{name}.pt'
    if path.exists(): print(name, 'exists'); return
    with Guard(f'fit adaptive AI {name}') as g:
        torch.manual_seed(seed_of('selector', seed)); link = link_up(); geo = geometry(); stamp = json.loads((FOLDER/'labels/made_with.json').read_text())
        if stamp['stamp'] != label_setup(link, geo): raise ValueError('labels were made with something else')
        files = sorted((FOLDER/'labels').glob('*.pt')); d = {}; plates = []; sizes = [len(torch.load(f, weights_only=True, mmap=True)['count']) for f in files]; at = 0
        for f, k in zip(files, sizes):                                                    # filled in place, pictures straight on the GPU, so nothing is held twice in RAM
            z = torch.load(f, weights_only=True); plates += z['plate']; [d.setdefault(q, torch.empty(sum(sizes), *v.shape[1:], dtype=v.dtype, device='cuda' if q == 'image' else 'cpu')).__setitem__(slice(at, at+k), v) for q, v in z.items() if torch.is_tensor(v)]; at += k
        if not set(plates) <= set(Plates('pick_train', 'cpu').ids): raise ValueError('labels from other plates')
        n = len(d['count']); ok = d['tested'] & d['ok']; sc = S.Scale.fit(d['count'], d['facts'][..., 0], d['gain'], ok); limits = S.training_limits(d['summary']); base, sd = sc.base(d['count'].numpy(), d['facts'][..., 0]); target = d['gain']/sd
        net = S.Net(geo, dropout=c['dropout']).cuda(); optim = torch.optim.AdamW(net.parameters(), c['lr'], weight_decay=c['weight_decay']); steps = (n+c['batch']-1)//c['batch']; sched = torch.optim.lr_scheduler.OneCycleLR(optim, c['lr'], total_steps=c['epochs']*steps, pct_start=.1); sym = [(k, f, torch.tensor(np.argsort(p))) for k, f, p in symmetries(OPT)]; fixed = S.Inputs(geo).fixed; rng = np.random.default_rng(seed_of('selector batches', seed)); V = Plates('pick_validation'); check_new(link, V); idx = [i for i, q in enumerate(V.defects) if len(q)]; enc = encode_plates(link, V, idx); hist = []
        def value(): net.eval(); p = S.Selector(geo, [net], sc, limits); return {m: float(curve(scan(link, V, idx, p, m, guard=g, cache=enc)).mean()) for m in ('all', 'P1P2')}
        first = value(); print(f'{n} sample points, {int(ok.sum())} tested options; before training (= the rule): {first}', flush=True); hist.append(dict(epoch=0, validation=first)); best, bad = (-1, None), 0
        for ep in range(1, c['epochs']+1):
            net.train(); order = torch.tensor(rng.permutation(n)); tot = np.zeros(3)
            for i in range(0, n, c['batch']):
                g.check(); ix = order[i:i+c['batch']]; k, flip, inv = sym[rng.integers(8)]; img = torch.rot90(d['image'][ix.cuda()].float(), k, (-2, -1)); img = img.flip(-1) if flip else img; q = lambda t: t[ix][:, inv].cuda(); L, h, r = loss_fn(q(base)+net(img, q(d['facts']), d['globals'][ix].cuda(), fixed), q(target), q(ok), c)
                optim.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); optim.step(); sched.step(); tot += np.array([float(L), float(h), float(r)])*len(ix)
            row = dict(epoch=ep, loss=tot[0]/n, huber=tot[1]/n, ranking=tot[2]/n)
            if ep % c['evaluate_every'] == 0:
                row['validation'] = value(); v = row['validation']['all']; print(clean(row), flush=True)
                if v > best[0]: best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}); bad = 0
                else: bad += 1
            hist.append(row)
            if bad >= c['patience']: break
        net.load_state_dict(best[1]); meta = dict(name=name, seed=seed, settings=c, sample_points=n, training_plates=sorted(set(plates)), selection_plates=[V.ids[i] for i in idx], early_stopping_plates=[V.ids[i] for i in idx], models_hash=link.source, before_training=first, best_validation=best[0], seconds=g.elapsed(), made=now()); S.save(path, [net], sc, limits, meta); save_json(RESULTS/f'selector_{name}.json', clean(dict(meta, history=hist)))


def strengths(names, tries=(0., .15, .3, .5, .75, 1.)):
    """How much should the learned correction count? Validation plates, two noise draws. 0 = only the rule. Saved as new selectors NAME_x0.5."""
    with Guard('correction strength') as g:
        link = link_up(); geo = geometry(); V = Plates('pick_validation'); idx = [i for i, q in enumerate(V.defects) if len(q)]; enc = [encode_plates(link, V, idx, k) for k in (0, 1)]; f = RESULTS/'correction_strength.json'; out = json.loads(f.read_text()) if f.exists() else {}
        for n in names:
            for a in tries:
                key = f'{n}_x{a:g}'
                if key in out: continue
                z = torch.load(FOLDER/f'{n}.pt', weights_only=True)
                for w in z['nets']: w['scorer.5.weight'] = w['scorer.5.weight']*a; w['scorer.5.bias'] = w['scorer.5.bias']*a
                m = json.loads(z['meta']); m.update(name=key, correction_strength=a); z['meta'] = json.dumps(m); save_torch(FOLDER/f'{key}.pt', z); pol = load_selector(key, geo); out[key] = {q: float(np.mean([curve(scan(link, V, idx, pol, q, guard=g, cache=e, draw=k)).mean() for k, e in enumerate(enc)])) for q in MODES}; print(key, {k: round(v, 3) for k, v in out[key].items()}, flush=True); save_json(f, clean(out))


# ---------------------------------------------------------------- comparison
def compare(split, name, selectors, repeats=10, modes=MODES, guard_name=None):
    """Same plates, recordings, noise and models for every method. Finished parts are kept."""
    folder = FOLDER/f'compare/{name}'
    with Guard(guard_name or f'compare {name}') as g:
        link = link_up(); geo = geometry(); P = Plates(split); check_new(link, P); idx = list(range(len(P)))
        for mode in modes:
            for m, pol in make_methods(geo, mode, selectors).items():
                for j in range(0, len(idx), 10):
                    f = folder/f"{mode}-{m.replace(' ', '_')}-{j:02d}.pt"
                    if f.exists(): continue
                    q = idx[j:j+10]; rep = repeats if m.startswith('random') else 1; enc, en = encode_plates(link, P, q); R = []
                    for r in range(0, rep, 5):                                    # up to 5 repeats of 10 plates together
                        k = min(5, rep-r); R += scan_many(link, P, q, pol, mode, k, r, g, m, (enc, en))
                    save_torch(f, R)
                print(mode, m, round(g.elapsed()), 's', flush=True)
    return summary_of(split, name, modes)


def scan_many(link, P, q, pol, mode, k, first, g, name, cache):
    """k repeats at once: the plates are listed k times and share their encodings."""
    enc, en = cache; many = [i for _ in range(k) for i in q]; reps = [first+a for a in range(k) for _ in q]; n = len(q); s = Repeated(link, enc, en, [i for _ in range(k) for i in range(n)], mode)
    return scan_with(s, P, many, pol, mode, reps, g, name)


def Repeated(link, enc, en, at, mode): return RealScans(link, enc, en, at, available=np.stack([OPTIONS[mode]]*len(at)))


def scan_with(s, P, plates, policy, mode, reps, g, name):
    J = {i: Judge(P.defects[i]) for i in set(plates)}; who = [SimpleNamespace(id=P.ids[i], defects=P.defects[i]) for i in plates]
    if hasattr(policy, 'repeats'): policy.repeats = reps
    if hasattr(policy, 'reset'): policy.reset(who, [0]*len(plates))
    b = len(plates); E = np.full((b, STEPS, 7), np.nan); F = E.copy(); M = np.zeros((b, STEPS), bool); t = time.perf_counter()
    for k in range(STEPS):
        s.acquire(policy(s.view(policy.needs_maps))); m = {q: v.float().cpu() for q, v in s.maps().items()}; g.check()
        for i, p in enumerate(plates): r = J[p](m, i); E[i, k], F[i, k], M[i, k] = r['errors'], r['facts'], r['met']
    log = getattr(policy, 'log', None); t = (time.perf_counter()-t)/b
    return [dict(method=name, view='normal', senders=mode, plate=P.ids[p], draw=0, repeat=reps[i], options=np.array(s.history[i]), errors=E[i], facts=F[i], met=M[i], fallbacks=len(log[i]) if log else 0, seconds=t) for i, p in enumerate(plates)]


def read(name, mode): return [r for f in sorted((FOLDER/f'compare/{name}').glob(f'{mode}-*.pt')) for r in torch.load(f, weights_only=False)]


def summary_of(split, name, modes=MODES, levels=None):
    P = Plates(split, 'cpu'); plates = [SimpleNamespace(id=i, defects=d) for i, d in zip(P.ids, P.defects)]; out = dict(plates=split, kind='ARTIFICIAL - NOT REALISTIC', name=name, made=now(), senders={})
    for mode in modes:
        R = read(name, mode)
        if not R: continue
        t = summarize(CFG, OPT, R, plates)
        if levels:
            for m, r in t['damaged'].items(): r['measurements_to_reach'] = {str(v): next((k+1 for k, x in enumerate(r['curve']) if x >= v), None) for v in levels}
        out['senders'][mode] = t
    save_json(RESULTS/f'compare_{name}.json', clean(out))
    with (RESULTS/f'compare_{name}_plates.jsonl').open('w') as f:
        for mode in modes:
            for r in read(name, mode): f.write(json.dumps(clean(dict(senders=mode, method=r['method'], plate=r['plate'], repeat=r['repeat'], options=r['options'], score=np.round(combine(CFG, r['errors']), 3), targets_met=''.join('1' if v else '0' for v in r['met']))))+'\n')
    for mode, t in out['senders'].items():
        for m, r in t['damaged'].items(): v = r.get('versus', {}).get('random without reverses', {}); print(f"{mode:5s} {m:26s} {r['main']:.3f}  at {r['at']}  vs random w/o reverses {v.get('difference')} ({v.get('low')} to {v.get('high')})")
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('step', choices=('rule', 'lists', 'time', 'labels', 'fit', 'strengths', 'compare')); a.add_argument('--name', default='s0'); a.add_argument('--seed', type=int, default=0); a.add_argument('--split', default='pick_validation'); a.add_argument('--selector', nargs='*', default=['s0']); a.add_argument('--repeats', type=int, default=10); a.add_argument('--modes', nargs='*', default=list(MODES)); a.add_argument('--set', nargs='*', default=[], help='training settings, e.g. lr=3e-4'); v = a.parse_args()
    if v.split == 'pick_test': raise SystemExit('the test plates are used once, by rehearsal.final')
    main({'rule': tune_rule, 'lists': make_lists, 'time': lambda: make_labels(60), 'labels': make_labels, 'fit': lambda: fit(v.name, v.seed, {k: json.loads(w) for k, w in (i.split('=') for i in v.set)}), 'strengths': lambda: strengths(v.selector), 'compare': lambda: compare(v.split, v.name, v.selector, v.repeats, v.modes)}[v.step])
