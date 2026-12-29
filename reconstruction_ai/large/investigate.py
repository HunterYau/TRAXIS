"""How could the adaptive AI get better? Analysis only, asked for by the user on 2026-12-28: no training, no final test, never the 52 checking plates.

  python -B -u -m reconstruction_ai.large.investigate            (in tmux; given again, it continues)
  python -B -m reconstruction_ai.large.investigate report        (only the numbers and graphs again, no graphics card)

Plates: 60 balanced adaptive TRAINING plates (about 20 with two holes), full real-life effects, new random draws, all senders, 1 to 30 recordings. They are taken from the plates that did NOT choose the fixed list and
the rule, so these two are judged fairly. The adaptive AI trained on all of them: its own score here may be too good, so the room left may look too small.

Everything below was fixed before the run.
1. LIMIT. cheater: knows the true holes and all recordings, takes the one that improves the smooth map score most. It also profits from the noise of each recording, which nobody can know. cheater without the noise: the
   cheater's order of the same plate from ANOTHER draw; it knows the holes, not the noise. Neither is an exact upper limit: they only look one recording ahead. all recordings: the map from everything the plate has.
   combined: the three trained seeds together, average of their scores.
2. TWO HOLES. Why a true hole is missing: merged (one found hole covers both), wrong position (a false hole within WRONG mm), found before and lost again, seen too weakly (highest probability in the hole so far at least
   SEEN), never seen. A recording is near a hole if its straight path passes within NEAR mm of the centre. First hole: the one found first.
3. STOPPING. Only the AI's own map: change of the map between two recordings, uncertain area (probability 10 to 90%), the holes it found, the highest probability elsewhere. No rule stops before a hole was found or before
   recording 4; at 30 it always stops. Limits are chosen on one half of the plates, over all methods together: the fewest recordings with not more missed plus false holes than always 20. They are tested on the other half,
   and the other way round."""
import csv
import itertools
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from .benchmarks import goals
from .core import CFG, OPT, save_json

LIMIT, TASK, STEPS, PLATES, DRAWS, CHEATS = 1., 'investigate the adaptive AI', 30, 60, 5, 3; WRONG, SEEN, NEAR = 60., .1, 40.; CELL = 500/CFG['map_size']
AI = 'adaptive AI'; REAL = ('random', 'old fixed list', 'uncertainty rule', AI, 'combined'); STYLE = {'random': ('#666666', (0, (1, 1.2)), 'o'), 'old fixed list': ('#b0489e', (0, (3, 1.5)), 'v'), 'uncertainty rule': ('#f47230', (0, (6, 2, 1, 2)), '^'), AI: ('#257de0', '-', 'D'), 'cheater without the noise': ('#8a6d00', (0, (8, 2)), 'P'), 'cheater': ('#191919', '-', '*')}


# ---------------------------------------------------------------- one map
def look(maps, judge, before):
    """own: what the AI can see itself. truth: only for the analysis."""
    import torch
    from scipy import ndimage

    from adaptive_ai.score import find_defects, match
    p, depth = maps['probability'], maps['depth']; T = judge.truth; F = find_defects(CFG, p, depth); M = {j: i for i, j in match(CFG, F, T)}; mask = np.zeros(p.shape, bool); [mask.__setitem__(f['cells'], True) for f in F]; away = ndimage.distance_transform_edt(~mask)*CELL > 20 if F else np.ones(p.shape, bool); q = judge({k: torch.from_numpy(np.asarray(v))[None] for k, v in maps.items()}); holes = []
    for j, d in enumerate(T.defects):
        part = T.parts[j] >= .5; merged = j not in M and any(part[F[i]['cells']].sum() >= .1*part.sum() for i in M.values()); near = [float(np.hypot(f['x']-d[0], f['y']-d[1])) for i, f in enumerate(F) if i not in M.values()]; holes.append(dict(found=j in M, peak=float(p[part].max()), merged=bool(merged), nearest_false=min(near, default=None)))
    return dict(own=dict(found=[[f['x'], f['y'], f['diameter'], f['depth']] for f in F], unsure=float(((p >= .1) & (p <= .9)).sum()*CELL**2), elsewhere=float(p[away].max()) if away.any() else 0., change=None if before is None else float(np.abs(p-before).sum()*CELL**2)), score=q['score'], each=q['each'], false=int(q['facts'][2]), holes=holes)


# ---------------------------------------------------------------- the runs
class PerPlate:
    """An own order for every plate."""
    needs_maps = False

    def __init__(self, orders): self.orders = orders

    def reset(self, plates, draws): self.now = [self.orders[p.id] for p in plates]

    def __call__(self, view): return [o[view.count] for o in self.now]


class Combined:
    """The seeds decide together: average of their scores (each is an expected improvement in units of the usual size)."""
    needs_maps = True

    def __init__(self, members): self.m = members

    def __call__(self, view):
        import torch
        from adaptive_ai.rule import choose
        from adaptive_ai.selector import unusual
        S = [m.scores(view) for m in self.m]; x = S[0][0]; odd = torch.stack([unusual(x, m.limits) for m in self.m]).any(0); a = self.m[0]; return torch.where(odd, choose(x['rule'], view.remaining, a.geo.tie), choose(torch.stack([s for _, s, _ in S]).mean(0), view.remaining, a.geo.tie)).tolist()


def scan(bench, at, policy, name, draw, guard, truth=None, watch=False):
    """Scans of some plates; like adaptive.run, but keeps what `look` sees. policy None: the cheater. watch: also tests all options along the way of the policy."""
    from .adaptive import Scans
    from .score import Judge, senders_for
    s = Scans(bench, at, np.stack([senders_for('all', bench.have[p].cpu().numpy()) for p in at])); J = [Judge(bench.defects[p]) for p in at]; who = [SimpleNamespace(id=bench.ids[p], defects=bench.defects[p]) for p in at]; out = [[] for _ in at]; last = [None]*len(at); tests = [[] for _ in at]
    if hasattr(policy, 'repeats'): policy.repeats = [draw]*len(at)
    if hasattr(policy, 'reset'): policy.reset(who, [0]*len(at))
    for _ in range(STEPS):
        pick = policy(s.view(policy.needs_maps)) if policy else None
        if policy is None or watch:
            left = (s.allowed & ~s.acquired).cpu().numpy(); best = []
            for i, p in enumerate(at):
                o = np.flatnonzero(left[i]); g = s.what_if(i, o, truth[p])[0].float().cpu().numpy(); best.append(int(o[g.argmax()]))
                if watch: k = int(np.flatnonzero(o == pick[i])[0]); tests[i].append(dict(best=float(g.max()), taken=float(g[k]), average=float(g.mean()), better=float((g > g[k]).mean()), best_option=best[-1]))
            pick = pick or best
        s.acquire(pick); m = {k: v.float().cpu().numpy() for k, v in s.maps().items()}
        for i in range(len(at)): one = {k: v[i] for k, v in m.items()}; out[i].append(look(one, J[i], last[i])); last[i] = one['probability']
        guard.check()
    return [dict(plate=bench.ids[p], method=name, draw=draw, defects=np.asarray(bench.defects[p]).tolist(), recordings=[int(o) for o in s.history[i]], steps=out[i], tests=tests[i]) for i, p in enumerate(at)]


def everything(bench, at, draw):
    """One map from all recordings a plate has."""
    from .adaptive import Scans
    from .score import Judge
    out = []
    for p in at:
        s = Scans(bench, [p]); s.good = [np.flatnonzero(bench.have[p].cpu().numpy()).tolist()]; m = {k: v[0].float().cpu().numpy() for k, v in s.maps().items()}; out.append(dict(plate=bench.ids[p], method='all recordings', draw=draw, defects=np.asarray(bench.defects[p]).tolist(), recordings=s.good[0], steps=[look(m, Judge(bench.defects[p]), None)]))
    return out


def main(dataset=None, W=None, old='adaptive', new='adaptive_real_life', settings=None, model=None, results=None, plates=PLATES, draws=DRAWS, cheats=CHEATS, seeds=(0, 1, 2)):
    from . import adaptive as ad
    from .core import Guard, load_settings, places
    from .fit import load_model
    from .longer import spent as _spent
    s = settings or load_settings(); at = places(s); W = Path(W or at['work']/'plates-work'); results = Path(results or at['work']/'results'); R = results/new/'investigation'; K = W/new/'investigation'; K.mkdir(parents=True, exist_ok=True); ledger = results/'gpu_ledger.jsonl'; model = model or W/'reconstruction.pt'; before = _spent(ledger, TASK); t0 = time.time(); hours = lambda: before+(time.time()-t0)/3600
    with Guard(s, TASK, ledger) as g:
        used = load_model(model)[2]['settings']; used['limits'] = s['limits']; up = lambda folder, case: ad.Setup(dataset or at['dataset'], [model], dict(used, adaptive=dict(s['adaptive'], conditions=case)), W/folder, g, results); L1 = up(old, 'normal').load()[0]; u = up(new, 'real life'); L2 = u.load()[0]; M = ad.policies(u); A = u.pool('adaptive_training'); not_ = set(L1['plates']) | set(L2['plates']); most = int(A.available.sum(1).max()); can = [i for i, d in enumerate(A.defects) if len(d) and A.ids[i] not in not_ and int(A.available[i].sum()) == most]; idx = [can[j] for j in ad.balanced([A.defects[i] for i in can], plates)]; full = list(range(len(idx))); truth = [ad.SmoothTruth(ad.CFG, A.defects[i], 'cuda') for i in idx]; benches = {}; bench = lambda d: benches.setdefault(d, ad.Bench(u.link, A, idx, case=u.main, draw=f'investigation {d}')); G = [full[j:j+10] for j in range(0, len(full), 10)]
        save_json(K/'plates.json', dict(plates=[A.ids[i] for i in idx], two_holes=sum(len(A.defects[i]) == 2 for i in idx), without_holes_in_this_part=sum(not len(d) for d in A.defects), chosen_from=len(can))); print(f'{len(idx)} of {len(can)} free adaptive training plates, {sum(len(A.defects[i]) == 2 for i in idx)} with two holes', flush=True)
        def do(name, d, make, need=0.):
            f = K/f'{name.replace(" ", "_")}-draw_{d}.json'
            if f.exists(): return json.loads(f.read_text())
            if hours()+need > LIMIT-.02: print(f'LEFT OUT, no time: {name}, draw {d} ({hours():.2f} hours used, needs {need:.2f})', flush=True); return None
            t1 = time.time(); r = make(); save_json(f, r); print(f'{name}, draw {d}: {time.time()-t1:.0f} s, {hours():.2f} of {LIMIT:g} hours', flush=True); took[name] = (time.time()-t1)/3600; return r
        took = {}; N = {'random': M['random'], 'old fixed list': ad.FixedList(ad.OPT, [[o] for o in L1['fixed_list']]), 'uncertainty rule': M['uncertainty rule'], AI: M['adaptive AI'], 'combined': Combined([ad.policies(u, ad.name_of(k))['adaptive AI'] for k in seeds])}; play = lambda n, d, p, **k: [r for q in G for r in scan(bench(d), q, p, n, d, g, truth, **k)]; rows = []
        for d in range(draws):
            for n, p in N.items(): rows += do(n, d, lambda: play(n, d, p)) or []
        for d in range(cheats): rows += do('all recordings', d, lambda: everything(bench(d), full, d)) or []
        C = {}
        for d in range(cheats): C[d] = do('cheater', d, lambda: play('cheater', d, None), took.get('cheater', .2)); rows += C[d] or []
        have = [d for d in C if C[d]]
        for a, d in enumerate(have):
            if len(have) > 1: other = {r['plate']: r['recordings'] for r in C[have[(a+1) % len(have)]]}; rows += do('cheater without the noise', d, lambda: play('cheater without the noise', d, PerPlate(other)), .01) or []
        rows += do('adaptive AI, all options tested', 0, lambda: play('adaptive AI, all options tested', 0, N[AI], watch=True), took.get('cheater', .2)) or []
    R.mkdir(parents=True, exist_ok=True); save_json(R/'plates.json', json.loads((K/'plates.json').read_text())); report(rows, R); print(f'ALL DONE, {_spent(ledger, TASK):.2f} of {LIMIT:g} GPU hours', flush=True); return rows


# ---------------------------------------------------------------- 1. limit
def table(rows, method, key, draws=None):
    """[plates, 30] for one method, averaged over its draws, and the plates."""
    by = {}
    for r in rows:
        if r['method'] == method and (draws is None or r['draw'] in draws): by.setdefault(r['plate'], []).append([value(s, key) for s in r['steps']])
    ids = sorted(by); return ids, np.array([np.mean(by[i], 0) for i in ids])


def value(s, key):
    if key == 'score': return s['score']
    if key == 'found': return 100*float(np.mean([h['found'] for h in s['holes']]))*len(s['holes'])
    if key == 'false': return 100.*s['false']
    return 100.*goals(s['each'], s['false'])[key == 'good']


def boot(v, size=None, draws=5000):
    """Average over plates (weights: size) with a 95% band from resampling whole plates."""
    v = np.asarray(v, float); size = np.ones(len(v)) if size is None else np.asarray(size, float); rng = np.random.default_rng(0); w = np.stack([np.bincount(rng.integers(0, len(v), len(v)), minlength=len(v)) for _ in range(draws)]).astype(float); w /= (w @ size)[:, None]; return v.sum(0)/size.sum(), *np.quantile(w @ v, (.025, .975), 0)


def limit(rows):
    cheat = {r['draw'] for r in rows if r['method'] == 'cheater'}; names = [m for m in (*REAL, 'cheater without the noise', 'cheater') if any(r['method'] == m for r in rows)]; n = {r['plate']: len(r['defects']) for r in rows}; out = {}
    for group, want in (('all', (1, 2)), ('one hole', (1,)), ('two holes', (2,))):
        o = out[group] = {}
        for key in ('score', 'found', 'false', 'goal1', 'good'):
            V = {m: table([r for r in rows if n[r['plate']] in want], m, key, cheat or None) for m in names}; ids = V[AI][0]
            if not ids: continue
            size = [n[i] for i in ids] if key == 'found' else None; o[key] = dict(methods={m: [x.tolist() for x in boot(v, size)] for m, (_, v) in V.items()}, room={m: [x.tolist() for x in boot(V[m][1]-V[AI][1], size)] for m in names if m != AI}, average_over_30={m: [float(x[0]) for x in boot(v.mean(1, keepdims=True), size)] for m, (_, v) in V.items()}, average_room={m: [float(x[0]) for x in boot((V[m][1]-V[AI][1]).mean(1, keepdims=True), size)] for m in names if m != AI})
            a = [r for r in rows if r['method'] == 'all recordings' and n[r['plate']] in want]
            if a: o[key]['all recordings'] = float(np.sum([value(r['steps'][0], key) for r in a])/sum(n[r['plate']] if key == 'found' else 1 for r in a))
        o['plates'] = len(ids)
    T = [r for r in rows if r.get('tests')]          # 'all recordings' tests nothing
    if T: f = lambda k: np.mean([[t[k] for t in r['tests']] for r in T], 0).tolist(); out['one step ahead'] = {k: f(k) for k in ('best', 'taken', 'average', 'better')}
    return out


# ---------------------------------------------------------------- 2. two holes
def why_missing(steps, k, j):
    """Why hole j is missing after k recordings."""
    h = steps[k-1]['holes'][j]
    if h['found']: return None
    if h['merged']: return 'merged with the other hole'
    if h['nearest_false'] is not None and h['nearest_false'] <= WRONG: return 'wrong position'
    if any(s['holes'][j]['found'] for s in steps[:k]): return 'found before, lost again'
    return 'seen too weakly' if max(s['holes'][j]['peak'] for s in steps[:k]) >= SEEN else 'never seen'


def distance(o, xy):
    """Distance of a point to the straight path of a recording."""
    a, b, p = OPT.sensors[OPT.tx[o]], OPT.sensors[OPT.rx[o]], np.asarray(xy, float)[:2]; t = np.clip((p-a) @ (b-a)/((b-a) @ (b-a)), 0, 1); return float(np.linalg.norm(a+t*(b-a)-p))


def two_holes(rows):
    out = {}; pair = [r for r in rows if len(r['defects']) == 2 and r['method'] != 'all recordings' and not r['tests']]; chance = {}
    for m in dict.fromkeys(r['method'] for r in pair):
        X = [r for r in pair if r['method'] == m]; o = out[m] = dict(scans=len(X))
        for k in (10, 20, 30):
            why = {}; fail = near = 0; short = dict(position=0, width=0, depth=0, false_hole=0, hole_missing=0, good=0)
            for r in X:
                s = r['steps'][k-1]; miss = [w for j in range(2) if (w := why_missing(r['steps'], k, j))]; false = s['false']; fail += bool(miss or false)
                for w in miss: why[w] = why.get(w, 0)+1
                if not miss and false: why['all found, but a false hole'] = why.get('all found, but a false hole', 0)+1
                if miss: short['hole_missing'] += 1
                elif false: short['false_hole'] += 1
                else: e = np.max(s['each'], 0); bad = [n for n, v, t in zip(('position', 'width', 'depth'), e, (5, 5, .2)) if v > t+1e-9]; short['good'] += not bad; [short.__setitem__(n, short[n]+1) for n in bad]
            o[k] = dict(failed=fail, both_missing=sum(not any(h['found'] for h in r['steps'][k-1]['holes']) for r in X), why=why, good_map_or_what_is_wrong=short)
        first = second = steps = neither = 0; at = []; used = 0
        for r in X:
            f = [next((k for k in range(STEPS) if r['steps'][k]['holes'][j]['found']), None) for j in range(2)]; seen = [v for v in f if v is not None]
            if not seen or f[0] == f[1]: continue
            a = f.index(min(seen)); b = 1-a; end = f[b] if f[b] is not None else STEPS-1; used += 1; at.append([min(seen)+1, None if f[b] is None else f[b]+1])
            for o_ in r['recordings'][min(seen)+1:end+1]: A, B = (distance(o_, r['defects'][q]) <= NEAR for q in (a, b)); first += A; second += B; neither += not (A or B); steps += 1
        o['between_first_and_second_hole'] = dict(scans=used, recordings=steps, near_first=first/max(steps, 1), near_second=second/max(steps, 1), near_neither=neither/max(steps, 1), median_first=float(np.median([v[0] for v in at])) if at else None, median_second=float(np.median([v[1] or 99 for v in at])) if at else None, second_never=sum(v[1] is None for v in at))
    if pair: P = {r['plate']: r['defects'] for r in pair}; q = [[distance(o, d) <= NEAR for d in D] for D in P.values() for o in range(OPT.n)]; chance = dict(near_a_given_hole=float(np.mean(q)), near_neither=float(np.mean([not any(v) for v in q])))
    worst = {}
    for r in pair:
        if r['method'] == AI: D = np.array(r['defects']); s = r['steps'][-1]; worst.setdefault(r['plate'], dict(holes=r['defects'], apart_mm=float(np.linalg.norm(D[0, :2]-D[1, :2])), found_at_30=[0, 0], draws=0)); w = worst[r['plate']]; w['draws'] += 1; w['found_at_30'] = [a+h['found'] for a, h in zip(w['found_at_30'], s['holes'])]
    every = [r for r in rows if r['method'] == 'all recordings' and len(r['defects']) == 2]; out['any path, by chance'] = chance; out['plates of the adaptive AI'] = worst; out['all recordings'] = dict(scans=len(every), holes_missing=sum(not h['found'] for r in every for h in r['steps'][0]['holes']), false_holes=sum(r['steps'][0]['false'] for r in every), good=sum(goals(r['steps'][0]['each'], r['steps'][0]['false'])[1] for r in every)); return out


# ---------------------------------------------------------------- 3. stopping
RULES = {'map steady': ('change',), 'map steady, little uncertain': ('change', 'unsure'), 'same holes 3 times': ('moves',), 'same holes 3 times, nothing elsewhere': ('moves', 'elsewhere'), 'same holes, map steady, little uncertain': ('moves', 'change', 'unsure'), 'all four': ('moves', 'change', 'unsure', 'elsewhere')}
GRID = dict(change=(20, 40, 80, 160, 320), unsure=(100, 200, 400, 800, 1600), moves=(3., 6., 12.), elsewhere=(.05, .1, .2, .3))


def signals(steps):
    """Per number of recordings: the worst value over the last 3 recordings, from the AI's own map only."""
    out = {k: [np.inf]*len(steps) for k in GRID}
    for k in range(3, len(steps)):
        q = [s['own'] for s in steps[k-3:k+1]]; F = [s['found'] for s in q]
        if not F[-1]: continue
        out['change'][k] = max(s['change'] for s in q[1:]); out['unsure'][k] = q[-1]['unsure']; out['elsewhere'][k] = q[-1]['elsewhere']
        if len({len(f) for f in F}) == 1: a = np.array(F[-1])[:, :2]; out['moves'][k] = max(float(np.linalg.norm(a[:, None]-np.array(f)[None, :, :2], axis=2).min(1).max()) for f in F[:-1])
    return {k: np.array(v) for k, v in out.items()}


def stops(sig, limits):
    """Number of recordings at which the rule stops."""
    ok = np.logical_and.reduce([sig[k] <= v for k, v in limits.items()]); return int(np.flatnonzero(ok)[0])+1 if ok.any() else len(ok)


def outcome(rows, at): S = [r['steps'][k-1] for r, k in zip(rows, at)]; h = sum(len(s['holes']) for s in S); return np.array([np.mean(at), 100*sum(not q['found'] for s in S for q in s['holes'])/h, 100*np.mean([s['false'] for s in S]), 100*np.mean([goals(s['each'], s['false'])[0] for s in S]), np.mean([s['score'] for s in S])])


def stopping(rows, methods=REAL):
    rows = [r for r in rows if r['method'] in methods]; ids = sorted({(len(r['defects']), r['plate']) for r in rows}); half = {p: i % 2 for i, (_, p) in enumerate(ids)}; sig = [signals(r['steps']) for r in rows]; side = np.array([half[r['plate']] for r in rows]); bad = lambda I, at: sum(sum(not h['found'] for h in rows[i]['steps'][k-1]['holes'])+rows[i]['steps'][k-1]['false'] for i, k in zip(I, at)); names = ('recordings', 'missed_percent', 'false_per_100', 'goal1_percent', 'score'); out = dict(fixed={m: {k: dict(zip(names, outcome(X, [k]*len(X)).tolist())) for k in range(3, STEPS+1)} for m in methods if (X := [r for r in rows if r['method'] == m])}, rules={}); pack = lambda v: dict(zip(names, v.tolist()))
    for rule, parts in RULES.items():
        at = np.zeros(len(rows), int); chosen = {}
        for test in (0, 1):
            I = np.flatnonzero(side != test); most = bad(I, [20]*len(I)); best = None
            for v in itertools.product(*(GRID[p] for p in parts)):
                L = dict(zip(parts, v)); k = [stops(sig[i], L) for i in I]; b = bad(I, k)
                if b <= most and (best is None or np.mean(k) < best[0]): best = (float(np.mean(k)), L)
            if best is None: chosen[test] = None; at[side == test] = STEPS; continue
            chosen[test] = best[1]
            for i in np.flatnonzero(side == test): at[i] = stops(sig[i], best[1])
        o = out['rules'][rule] = dict(limits=chosen, methods={})
        for m in out['fixed']:
            I = [i for i, r in enumerate(rows) if r['method'] == m]; X = [rows[i] for i in I]; k = at[I]; mean = float(np.mean(k)); a, b = int(np.floor(mean)), int(np.ceil(mean)); lo, hi = (np.array(list(out['fixed'][m][max(3, q)].values())) for q in (a, b)); same = lo+(hi-lo)*(mean-a); by = {}; plates = sorted({r['plate'] for r in X}); err = lambda r, q: sum(not h['found'] for h in r['steps'][q-1]['holes'])+r['steps'][q-1]['false']
            for r, q in zip(X, k): w = mean-a; by.setdefault(r['plate'], []).append([q-20, err(r, q)-err(r, 20), err(r, q)-(1-w)*err(r, max(3, a))-w*err(r, max(3, b))])
            v = np.array([np.mean(by[p], 0) for p in plates]); mid, l, h = boot(v); o['methods'][m] = dict(pack(outcome(X, k)), same_number_for_all_plates=pack(same), quarter_to_three_quarters=[float(np.quantile(k, .25)), float(np.quantile(k, .75))], never_stopped_percent=float(100*np.mean(k == STEPS)), wrong_holes_per_100_scans_minus_always_20=[float(100*q[1]) for q in (mid, l, h)], wrong_holes_per_100_scans_minus_same_number=[float(100*q[2]) for q in (mid, l, h)], recordings_minus_20=[float(q[0]) for q in (mid, l, h)])
    return out


# ---------------------------------------------------------------- report
def report(rows, folder):
    folder = Path(folder); a, b, c = limit(rows), two_holes(rows), stopping(rows); save_json(folder/'limit.json', a); save_json(folder/'two_holes.json', b); save_json(folder/'stopping.json', c); pictures(a, c, folder); return a, b, c


def pictures(a, c, folder):
    from .longer import INK, SOFT, style
    p = style(); x = np.arange(1, STEPS+1); foot = 'The adaptive AI trained on these plates, so its line may be too high. Shaded: 95% band from resampling whole plates.'; out = []
    g, A = p.subplots(2, 3, figsize=(21, 13))
    def clean(ax, y, title): ax.set_title(title, fontsize=16.5, fontweight='bold', loc='left', color=INK); ax.set_xlim(1, STEPS); ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_xlabel('number of recordings'); ax.set_ylabel(y); ax.grid(color='#e8e8e8'); ax.set_axisbelow(True); ax.tick_params(length=0); [ax.spines[q].set_visible(False) for q in ('top', 'right', 'left')]
    for col, group in enumerate(('all', 'one hole', 'two holes')):
        if 'score' not in a[group]: continue
        for m, (y, lo, hi) in a[group]['score']['methods'].items():
            if m in STYLE: s = STYLE[m]; A[0, col].fill_between(x, lo, hi, color=s[0], alpha=.09, lw=0); A[0, col].plot(x, y, color=s[0], ls=s[1], marker=s[2], markevery=[0, *range(4, 30, 5)], ms=8, mec='white', lw=2.6, label=m)
        if 'all recordings' in a[group]['score']: A[0, col].axhline(a[group]['score']['all recordings'], color='#1b7f4d', lw=1.6, ls=(0, (4, 3)), label='all recordings of the plate')
        for m in ('cheater', 'cheater without the noise'):
            if m in a[group]['score']['room']: s = STYLE[m]; y, lo, hi = a[group]['score']['room'][m]; A[1, col].fill_between(x, lo, hi, color=s[0], alpha=.12, lw=0); A[1, col].plot(x, y, color=s[0], ls=s[1], lw=2.6); k = int(np.argmax(y)); A[1, col].plot([k+1], [y[k]], 'D', ms=9, mfc='white', mec=INK, mew=2); A[1, col].annotate(f'{y[k]:+.2f} at {k+1}', (k+1, y[k]), xytext=(9, 7), textcoords='offset points', fontsize=13, bbox=dict(fc='white', ec='none', alpha=.8, pad=1), zorder=6)
        A[1, col].axhline(0, color=INK, lw=1.2); A[0, col].set_ylim(0, 1); clean(A[0, col], 'map score', f"{'All plates' if group == 'all' else group.capitalize()+' plates' if group == 'one hole' else 'Two-hole plates'} ({a[group]['plates']})".replace('One hole plates', 'One-hole plates')); clean(A[1, col], 'room left (cheater minus adaptive AI)', 'Room left')
    g.suptitle('How much better could the choice of recordings be?', x=.02, y=.985, ha='left', fontsize=22, fontweight='bold'); g.text(.02, .94, 'Adaptive training plates, simulated, full real-life effects, all senders; the same 3 random draws for all methods', fontsize=15, color=SOFT); h, l = A[0, 0].get_legend_handles_labels(); g.legend(h, l, loc='upper left', bbox_to_anchor=(.015, .932), ncol=7, frameon=False, fontsize=14.5, columnspacing=1.2); g.text(.02, .012, foot, fontsize=12, color=SOFT); g.subplots_adjust(left=.05, right=.985, top=.855, bottom=.08, wspace=.16, hspace=.27); [g.savefig(folder/f'limit.{e}', dpi=150, facecolor='white') for e in ('png', 'pdf')]; p.close(g)
    g, A = p.subplots(1, 2, figsize=(19, 8.6), sharey=False); marks = dict(zip(RULES, 'osv^PX'))
    for ax, m in zip(A, ('old fixed list', AI)):
        if m not in c['fixed']: continue
        f = c['fixed'][m]; ks = [int(k) for k in f]; wrong = lambda d: d['missed_percent']+d['false_per_100']; ax.plot(ks, [f[k]['missed_percent'] for k in f], color=STYLE[m][0], lw=2.6, label='always the same number'); [ax.plot(d['methods'][m]['recordings'], d['methods'][m]['missed_percent'], marks[n], ms=13, mec=INK, mfc='#ffd166', mew=1.4, label=n) for n, d in c['rules'].items()]; clean(ax, 'holes missed (%)', m[0].upper()+m[1:]); ax.set_ylim(0); ax.legend(frameon=False, fontsize=13)
    g.suptitle('Stopping by the own map, against always the same number of recordings', x=.02, y=.985, ha='left', fontsize=20, fontweight='bold'); g.text(.02, .02, 'Marks: average number of recordings of a stopping rule, limits chosen on the other half of the plates. Below the line is better.', fontsize=12, color=SOFT); g.subplots_adjust(left=.05, right=.985, top=.87, bottom=.14, wspace=.13); [g.savefig(folder/f'stopping.{e}', dpi=150, facecolor='white') for e in ('png', 'pdf')]; p.close(g)
    for group in ('all', 'one hole', 'two holes'):
        for key, v in a[group].items():
            if key != 'plates': out += [dict(plates=group, number_of_plates=a[group]['plates'], what=key, method=m, recordings=k+1, value=round(y[k], 5), low_95=round(lo[k], 5), high_95=round(hi[k], 5)) for m, (y, lo, hi) in v['methods'].items() for k in range(STEPS)]
    with open(folder/'limit.csv', 'w', newline='') as h: w = csv.DictWriter(h, list(out[0])); w.writeheader(); w.writerows(out)
    s = [dict(rule=f'always {k}', method=m, **f[k]) for m, f in c['fixed'].items() for k in (10, 20, 30)]+[dict(rule=n, method=m, **{k: v for k, v in o.items() if not isinstance(v, (list, dict))}) for n, d in c['rules'].items() for m, o in d['methods'].items()]
    with open(folder/'stopping.csv', 'w', newline='') as h: w = csv.DictWriter(h, list(s[-1])); w.writeheader(); w.writerows(s)


if __name__ == '__main__':
    if sys.argv[1:] == ['report']:
        from .core import load_settings, places
        W = places(load_settings())['work']; report([r for f in sorted((W/'plates-work/adaptive_real_life/investigation').glob('*-draw_*.json')) for r in json.loads(f.read_text())], W/'results/adaptive_real_life/investigation')
    else: main()
