"""Benchmarks for the adaptive AI: random, fixed list, uncertainty rule and adaptive AI on the same plates. Rules of the user, 2026-12-27, fixed before any adaptive training or result; the same for the
adaptive checking plates and for the final test. Only arithmetic on finished scans, no graphics card. The curves and pictures are in graphs.py.

  main number   average map score over the first 30 recordings, adaptive AI minus fixed list, plate by plate, with a 95% interval (adaptive.compare, unchanged)
  goal 1        holes found: all holes of the plate found and no false hole
  goal 2        good map: goal 1, and for every hole position within 5 mm, width within 5 mm, depth within 0.2 mm
  reached       a plate reaches a goal at the first recording from which it holds for 3 recordings in a row. The scan ends after 30, so the last possible one is 28
  recordings needed   the first recording at which 80% of the plates have reached goal 1 (50% for goal 2); if that never happens: "more than 30"
  verdict       against the fixed list, all senders, all plates with holes. Clear success: the interval is above 0 and at least 20% fewer recordings for goal 1. Small gain: the interval is above 0,
                but less than 20% fewer. Otherwise: no proven benefit. If the fixed list needs "more than 30", only what is certain counts: it needs at least 29. If the adaptive AI itself needs "more than
                30", fewer recordings are not proven

Random is repeated; its repeats are averaged inside each plate first. The groups 20x0.75 and 0.75 mm deep are the plates that have such a hole; for "holes found" only those holes count."""
import numpy as np

from adaptive_ai.compare import interval

RULES = dict(recordings=30, in_a_row=3, goal2_mm=dict(position=5., width=5., depth=.2), share_goal1=.8, share_goal2=.5, fewer=.2)
METHODS = ('random', 'fixed list', 'uncertainty rule', 'adaptive AI'); SECOND = 'second fixed list'; MORE = f'more than {RULES["recordings"]}'; EPS = 1e-9
shallow = lambda d: d[3] <= .8; hardest = lambda d: shallow(d) and abs(d[2]-20) < .5                       # as in score.holes
GROUPS = {'all plates': (lambda D: True, lambda d: True), 'one-hole plates': (lambda D: len(D) == 1, lambda d: True), 'two-hole plates': (lambda D: len(D) == 2, lambda d: True), '20x0.75': (lambda D: any(map(hardest, D)), hardest), '0.75 mm deep': (lambda D: any(map(shallow, D)), shallow)}          # which plates, which of their holes


def goals(each, false):
    """One map. each: per hole None or [position, width, depth error in mm]; false: number of false holes. -> (goal 1, goal 2)"""
    g = RULES['goal2_mm']; one = bool(all(e is not None for e in each) and not false); return one, bool(one and all(e[0] <= g['position']+EPS and e[1] <= g['width']+EPS and e[2] <= g['depth']+EPS for e in each))


def reached(holds):
    """First recording (1, 2, ...) from which it holds 3 times in a row; None: never."""
    n = RULES['in_a_row']; return next((i+1 for i in range(len(holds)-n+1) if all(holds[i:i+n])), None)


def tidy(rows):
    """{method: {plate: dict of arrays [repeats, 30] or [repeats, 30, holes]}} from the rows of adaptive.run. A scan that ends early (a plate with few recordings) keeps its last map."""
    n = RULES['recordings']; out = {}; T = {}
    for r in rows:
        if not r['damaged']: continue
        k = len(r['score'])
        if not k or len(r['steps']) != k: raise ValueError(f"{r['plate']}, {r['method']}: no results after every recording")
        i = [min(j, k-1) for j in range(n)]; S = [r['steps'][j] for j in i]; G = [goals(s['each'], s['false']) for s in S]; T.setdefault(r['plate'], r['defects']); a = [reached([g[q] for g in G]) for q in (0, 1)]; strict = [bool(s['met']) for s in S]; by = lambda v: [v is not None and j+1 >= v for j in range(n)]
        if T[r['plate']] != r['defects']: raise ValueError(f"{r['plate']}: different holes in two scans")
        out.setdefault(r['method'], {}).setdefault(r['plate'], []).append(dict(score=[r['score'][j] for j in i], false=[s['false'] for s in S], found=[[e is not None for e in s['each']] for s in S], good=[g[1] for g in G], goal1=by(a[0]), goal2=by(a[1]), strict=strict, strict_reached=by(reached(strict)), ended_early=k < n))
    plates = {m: set(v) for m, v in out.items()}
    if len({frozenset(v) for v in plates.values()}) > 1: raise ValueError('the methods were not run on the same plates')
    return {m: {p: {k: np.array([q[k] for q in v], float) for k in v[0]} for p, v in sorted(t.items())} for m, t in out.items()}, T


def share_curve(t, ids, key): return np.mean([t[p][key].mean(0) for p in ids], 0)                    # repeats inside each plate first, then plates


def needed(curve, share): k = np.flatnonzero(curve >= share-EPS); return int(k[0])+1 if len(k) else MORE


def fewer(new, old):
    """Share of recordings saved that is certain; None if nothing can be said."""
    if new == MORE: return None
    return 1-new/(old if old != MORE else RULES['recordings']-RULES['in_a_row']+2)                        # "more than 30" means: not reached by recording 28, the last one that can be judged, so at least 29


def verdict(interval_, new, old):
    if not interval_['low'] > 0: return 'no proven benefit'
    f = fewer(new, old); return 'clear success' if f is not None and f >= RULES['fewer']-EPS else 'small gain'


def report(rows):
    """Everything about one choice of senders."""
    X, T = tidy(rows); out = dict(rules=RULES, groups={})
    for g, (which, _) in GROUPS.items():
        ids = [p for p in T if which(T[p])]
        if not ids: continue
        M = {}
        for m in sorted(X, key=lambda m: METHODS.index(m) if m in METHODS else 9):
            t = X[m]; c = {k: share_curve(t, ids, k) for k in ('goal1', 'goal2', 'good', 'strict', 'strict_reached')}
            each = [t[p]['score'].mean() for p in ids]; around = interval(each) if len(ids) > 1 else {}; M[m] = dict(average_score=float(np.mean(each)), average_score_95=[around.get('low'), around.get('high')], recordings_until_80_percent_reached_goal_1=needed(c['goal1'], RULES['share_goal1']), recordings_until_50_percent_reached_goal_2=needed(c['goal2'], RULES['share_goal2']), reached_after_30=dict(goal_1=float(c['goal1'][-1]), goal_2=float(c['goal2'][-1])),
                        original_strict_targets=dict(what='all holes found, no false hole, position 3 mm, width 10%, depth 0.2 mm, Dice 0.80', met_after={str(k): float(c['strict'][k-1]) for k in (5, 10, 20, 30)}, reached_after_30=float(c['strict_reached'][-1]), recordings_until_50_percent_reached=needed(c['strict_reached'], .5)))
        r = dict(plates=len(ids), holes=sum(len(T[p]) for p in ids), methods=M)
        if 'adaptive AI' in X and 'fixed list' in X and len(ids) > 1:
            a, b = (M[m]['recordings_until_80_percent_reached_goal_1'] for m in ('adaptive AI', 'fixed list')); d = interval([X['adaptive AI'][p]['score'].mean()-X['fixed list'][p]['score'].mean() for p in ids]); r['adaptive_AI_minus_fixed_list'] = d; r['fewer_recordings_for_goal_1_at_least'] = fewer(a, b)
            if g == 'all plates': out['verdict'] = verdict(d, a, b)
        if 'adaptive AI' in X and 'uncertainty rule' in X and len(ids) > 1: r['adaptive_AI_minus_uncertainty_rule'] = interval([X['adaptive AI'][p]['score'].mean()-X['uncertainty rule'][p]['score'].mean() for p in ids])          # how much the training adds to the rule; not part of the verdict
        if 'adaptive AI' in X and SECOND in X and len(ids) > 1: r['adaptive_AI_minus_second_fixed_list'] = interval([X['adaptive AI'][p]['score'].mean()-X[SECOND][p]['score'].mean() for p in ids])          # the second opponent; not part of the verdict
        out['groups'][g] = r
    out['scans_that_ended_early'] = int(sum(q['ended_early'].sum() for t in X.values() for q in t.values())); return out


def show(b, title=''):
    print(f'{title}\n{"plates":22s}{"method":18s}{"score":>7s}{"goal 1: 80% at":>16s}{"goal 2: 50% at":>16s}{"goal 1 at 30":>14s}{"goal 2 at 30":>14s}{"strict at 30":>14s}')
    for g, r in b['groups'].items():
        for m, v in r['methods'].items(): print(f'{g+f" ({r["plates"]})":22s}{m:18s}{v["average_score"]:7.3f}{v["recordings_until_80_percent_reached_goal_1"]!s:>16s}{v["recordings_until_50_percent_reached_goal_2"]!s:>16s}{v["reached_after_30"]["goal_1"]:14.0%}{v["reached_after_30"]["goal_2"]:14.0%}{v["original_strict_targets"]["met_after"]["30"]:14.0%}')
    d = b['groups']['all plates'].get('adaptive_AI_minus_fixed_list')
    if d: print(f'adaptive AI minus fixed list: {d["difference"]:+.4f} ({d["low"]:+.4f} to {d["high"]:+.4f}); verdict: {b["verdict"]}')
    d = b['groups']['all plates'].get('adaptive_AI_minus_uncertainty_rule')
    if d: print(f'adaptive AI minus uncertainty rule: {d["difference"]:+.4f} ({d["low"]:+.4f} to {d["high"]:+.4f})')
    d = b['groups']['all plates'].get('adaptive_AI_minus_second_fixed_list')
    if d: print(f'adaptive AI minus second fixed list: {d["difference"]:+.4f} ({d["low"]:+.4f} to {d["high"]:+.4f}); not part of the verdict')
