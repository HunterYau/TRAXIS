"""Scores maps against the true defects: the adaptive AI's own score, the agreed targets, and the check cases of the trial."""
import numpy as np
import torch

from adaptive_ai.engine import FACTS
from adaptive_ai.score import SmoothTruth, TERMS, Truth, combine, find_defects, match, strict

from .bad import Check
from .core import CFG, OPT, seed_of
from .examples import BROKEN, CASES, HEALTHY_CASES, LARGER, Effects, fixed_scan, healthy_scan
from .positions import LEFT_OUT
from .prepare import maps_of

MODES = {'all': np.ones(280, bool), 'P1': OPT.tx == 0, 'P1P2': OPT.tx <= 1}; COUNTS = (3, 10, 35, 70)


def is_new(d, shapes, within):
    """Does this defect [x, y, diameter, depth] have one of the shapes that only the final test may see?"""
    return any(abs(d[2]-a) <= within[0] and abs(d[3]-b) <= within[1] for a, b in shapes)


class Judge:
    """Strict errors, facts and the targets: all defects found, no false alarm, centre 3 mm, diameter 10%, depth 0.2 mm, Dice 0.80."""

    def __init__(self, defects): self.truth = Truth(CFG, defects)

    def __call__(self, maps, i=0):
        p, l, d, v = (maps[k][i].float().cpu().numpy().astype(float) for k in ('probability', 'loss', 'depth', 'variance')); e, f, ok = strict(CFG, p, l, d, self.truth); n = len(self.truth.defects); F = find_defects(CFG, p, d); T = self.truth.defects; each = [None]*n
        for a, b in match(CFG, F, self.truth): each[b] = [float(np.hypot(F[a]['x']-T[b][0], F[a]['y']-T[b][1])), abs(F[a]['diameter']-T[b][2]), abs(F[a]['depth']-T[b][3])]
        errors = [e[t] for t in TERMS]
        return dict(errors=errors, facts=[f[t] for t in FACTS], met=bool(ok and (not n or 1-e['outline'] >= .8)), score=float(combine(CFG, np.array(errors))), found=[v is not None for v in each], each=each)


def senders_for(mode, have):
    """Recording numbers of a sender choice. A plate without P1 (or P2) uses its own first one (or two) senders instead."""
    if mode == 'all': return have
    tx = sorted(set(OPT.tx[have].tolist())); want = [0] if mode == 'P1' else [0, 1]; use = want if set(want) <= set(tx) else tx[:len(want)]; return have & np.isin(OPT.tx, use)


def order_of(plate, mode, have, repeat=0): return np.random.default_rng(seed_of('which recordings', plate, mode, repeat)).permutation(np.flatnonzero(senders_for(mode, have))).tolist()


def used(use, recordings):
    """How many of these recordings are good. use [280]: False = refused by the check; None: no check."""
    return len(recordings) if use is None else int(use[torch.as_tensor(recordings, dtype=torch.long, device=use.device)].sum())


def judge(models, prep, pool, settings, cases, counts=COUNTS, modes=('all', 'P1', 'P1P2'), draws=1, guard=None, healthy=True, plates=None, skip_bad=True, measured=None, differences='settings', keep=None):
    """One row per plate, case, senders, count and draw. Always the same recordings for the same plate, so models can be compared plate by plate.
    measured: function (plate, draw) -> measured difference in thickness between tested and healthy plate and its error, mm. differences: real-world differences between the two plates (varied.py): 'settings', None, or a function (1, generator, (plate, draw)) -> values. draws: how many, or a list of their numbers.
    keep: function (plate, case, draw, jobs, maps) that is shown every map, for example to save it."""
    healthy = healthy and prep.mode != 'none'; fx = Effects(settings, pool.unit); fx.varied = fx.varied if differences == 'settings' else differences; check = Check(settings['bad_readings'], pool.usual_rms); rows = []
    for i in plates if plates is not None else range(len(pool)):
        J = Judge(pool.defects[i]); name = pool.ids[i]
        for case in cases:
            for r in range(draws) if isinstance(draws, int) else draws:
                raw, base, have, x, rng, gen = fixed_scan(pool, i, fx, case, r); g, ph = fx.assumed(prep, pool.group[i:i+1], pool.phase[i:i+1], x, None if healthy else torch.zeros(1, dtype=torch.bool, device=pool.d)); ok = have.cpu().numpy(); jobs = []
                for mode in modes if case in ('normal', 'real life') else ('all',): o = order_of(name, mode, ok, r); jobs += [(mode, n, o[:n]) for n in counts if n <= len(o)]
                if not jobs: continue
                if case == 'one broken recording': j = torch.tensor(jobs[0][2][:1], device=pool.d); raw[j] = fx.broken(raw[j], torch.tensor([int(rng.integers(len(BROKEN)))], device=pool.d), gen)       # the first one, so it is part of every set
                use = (check(raw, base if healthy else None, torch.arange(280, device=pool.d)) == 0) if skip_bad else None; m = maps_of(models, prep, raw, base if healthy else None, g[0], ph[0], [s for *_, s in jobs], use, thickness=None if measured is None else measured(name, r))
                rows += [dict(plate=name, case=case, senders=mode, count=n, draw=r, defects=pool.defects[i].tolist(), skipped=n-used(use, s), left_over=float(m['left'][h]), warned=prep.too_much(m['left'][h], used(use, s)), **J(m, h)) for h, (mode, n, s) in enumerate(jobs)]
                if keep: keep(name, case, r, jobs, m)
        if guard: guard.check()
    return rows


def judge_healthy(models, prep, pool, settings, which, counts=COUNTS, guard=None, cases=HEALTHY_CASES, differences='settings'):
    """How often does the AI draw a defect that isn't there? Scans of the simulated healthy plate with new noise and effects. which: 'checking' or 'final_test'."""
    fx = Effects(settings, pool.unit); fx.varied = fx.varied if differences == 'settings' else differences; check = Check(settings['bad_readings'], pool.usual_rms); J = Judge([]); rows = []; there = prep.mode != 'none'
    for k in range(settings['healthy_scans'][which]):
        name = f'healthy {which} {k}'
        for case in cases:
            raw, base, have, g, ph, x = healthy_scan(pool, which, k, fx, case); g, ph = fx.assumed(prep, g, ph, x, None if there else torch.zeros(1, dtype=torch.bool, device=pool.d)); o = order_of(name, 'all', have.cpu().numpy()); C = [n for n in counts if n <= len(o)]; b = base if there else None; use = check(raw, b, torch.arange(280, device=pool.d)) == 0; m = maps_of(models, prep, raw, b, g[0], ph[0], [o[:n] for n in C], use)
            rows += [dict(plate=name, case=case, count=n, skipped=n-used(use, o[:n]), false_defects=int(J(m, h)['facts'][2]), highest_probability=float(m['probability'][h].max()), warned=prep.too_much(m['left'][h], used(use, o[:n]))) for h, n in enumerate(C)]
        if guard: guard.check()
    return rows


def healthy_table(rows):
    """Per case and number of recordings: share of healthy scans with a drawn defect. at_most: the true share is not higher than this (95% sure), as far as these scans can tell."""
    from scipy.stats import beta
    out = []
    for case in dict.fromkeys(r['case'] for r in rows):
        for n in sorted({r['count'] for r in rows}):
            R = [r for r in rows if r['case'] == case and r['count'] == n]; k = sum(r['false_defects'] > 0 for r in R)
            if R: out.append(dict(case=case, count=n, scans=len(R), scans_with_false_defect=k, share=k/len(R), at_most=1. if k == len(R) else float(beta.ppf(.95, k+1, len(R)-k)), false_defects_per_scan=float(np.mean([r['false_defects'] for r in R])), highest_probability=float(np.median([r['highest_probability'] for r in R])), warned=float(np.mean([r['warned'] for r in R]))))
    return out


def shape_table(rows, shapes, within, limits):
    """Known and new defect shapes apart. plates: the usual table for plates with only known shapes and for plates with a new one. defects: every single defect counted by its own shape."""
    new = lambda d: is_new(d, shapes, within); part = lambda r: 'with a new shape' if any(map(new, r['defects'])) else 'known shapes only'; D = [dict(r, shapes=part(r)) for r in rows if r['defects']]; out = dict(new_shapes_mm=[list(s) for s in shapes], plates=table(D, limits, ('shapes', 'case', 'senders', 'count')), defects=[], by_shape=[])
    def line(E, **key): got = [e for _, e in E if e is not None]; mean = lambda k: float(np.mean([e[k] for e in got])) if got else None; return dict(key, defects_times_scans=len(E), found=len(got)/len(E), centre_mm=mean(0), diameter_mm=mean(1), depth_mm=mean(2))
    for key in sorted({(r['case'], r['senders'], r['count']) for r in D}, key=str):
        every = [(d, e) for r in D if (r['case'], r['senders'], r['count']) == key for d, e in zip(r['defects'], r['each'])]
        for name, want in (('known', False), ('new', True)):
            E = [q for q in every if new(q[0]) == want]
            if E: out['defects'].append(line(E, shapes=name, **dict(zip(('case', 'senders', 'count'), key))))
        if key[0] in ('normal', 'real life') and key[1:] == ('all', 35):
            size = lambda d: (round(d[2], 1), round(d[3], 2)); S = sorted({size(d) for d, _ in every})
            if len(S) <= 30: out['by_shape'] += [line([q for q in every if size(q[0]) == s], case=key[0], diameter_true_mm=s[0], depth_true_mm=s[1], new=new((0, 0, *s))) for s in S]
    return out


def holes(rows, limits):
    """The report per hole. For every case, sender choice and number of recordings: all holes, the hardest ones (20 mm wide, 0.75 mm deep), all
    0.75 mm deep ones, and all deeper ones. Every hole counts once per scan. note: what a check leaves out.
    false_holes: per scan of a damaged plate (for the hole groups: scans of plates that have such a hole). Errors only of holes that were found; diameter_percent is against the true width."""
    shallow = lambda d: d[3] <= .8; out = []
    for key in sorted({(r['case'], r['senders'], r['count']) for r in rows if r['defects']}, key=str):
        R = [r for r in rows if r['defects'] and (r['case'], r['senders'], r['count']) == key]
        for name, want in (('all', lambda d: True), ('20x0.75', lambda d: shallow(d) and abs(d[2]-20) < .5), ('0.75 deep', shallow), ('deeper', lambda d: not shallow(d))):
            E = [(d, e) for r in R for d, e in zip(r['defects'], r['each']) if want(d)]; got = [(d, e) for d, e in E if e is not None]; mean = lambda f: float(np.mean([f(d, e) for d, e in got])) if got else None
            if E: Q = [r for r in R if any(map(want, r['defects']))]; out.append(dict(zip(('case', 'senders', 'count'), key), holes=name, number=len(E), found=len(got)/len(E), false_holes=float(np.mean([r['facts'][2] for r in Q])), position_mm=mean(lambda d, e: e[0]), width_mm=mean(lambda d, e: e[1]), width_percent=mean(lambda d, e: 100*e[1]/d[2]), depth_mm=mean(lambda d, e: e[2]), warned=float(np.mean([r['warned'] for r in Q])), **(dict(note=LEFT_OUT) if key[0] == LARGER else {})))
    return out


def show_holes(rows, title=''):
    f = lambda v, n=2: '  -  ' if v is None else f'{v:.{n}f}'; print(f"{title}\n{'case':24s}{'senders':8s}{'rec.':>5s}  {'holes':18s}{'found':>6s}{'false':>7s}{'place mm':>10s}{'width mm':>10s}{'depth mm':>10s}{'warned':>8s}")
    for r in rows: print(f"{r['case']:24s}{r['senders']:8s}{r['count']:5d}  {r['holes']:18s}{f(r['found']):>6s}{f(r['false_holes']):>7s}{f(r['position_mm'], 1):>10s}{f(r['width_mm'], 1):>10s}{f(r['depth_mm']):>10s}{f(r['warned']):>8s}", flush=True)
    if any(r['case'] == LARGER for r in rows): print(f'{LARGER}: {LEFT_OUT}', flush=True)


def average(rows, value):
    """Repeats inside a plate first, then plates."""
    by = {}; [by.setdefault(r['plate'], []).append(value(r)) for r in rows if value(r) is not None]; return float(np.mean([np.mean(v) for v in by.values()])) if by else None


def kind_of(d, limits): return ('small' if d[2] <= limits['small_mm'] else 'large')+(', shallow' if d[3] <= limits['shallow_mm'] else ', deep')


def table(rows, limits, group=('case', 'senders', 'count')):
    out = []
    for key in sorted({tuple(r[g] for g in group) for r in rows}, key=str):
        R = [r for r in rows if tuple(r[g] for g in group) == key]; D, H = [r for r in R if r['defects']], [r for r in R if not r['defects']]; q = lambda k: (lambda r: None if np.isnan(r['facts'][k]) else r['facts'][k]); every = [(kind_of(d, limits), f) for r in D for d, f in zip(r['defects'], r['found'])]
        out.append(dict(zip(group, key), plates=len({r['plate'] for r in D}), score=average(D, lambda r: r['score']), found=np.mean([f for _, f in every]) if every else None, found_small_shallow=np.mean([f for k, f in every if k == 'small, shallow']) if any(k == 'small, shallow' for k, _ in every) else None,
                        false_alarms=average(D, lambda r: r['facts'][2]), false_alarms_healthy=average(H, lambda r: r['facts'][2]), dice=average(D, lambda r: 1-r['errors'][1]), centre_mm=average(D, q(3)), diameter_mm=average(D, q(4)), depth_mm=average(D, q(5)), targets=average(D, lambda r: float(r['met'])), skipped=float(np.mean([r['skipped'] for r in R]))))
    return out


def missed_types(rows, limits):
    """Share of missed defects per type (small or large, shallow or deep), with a cautious start value for rare types."""
    n = {}
    for r in rows:
        for d, f in zip(r['defects'], r['found']): a = n.setdefault(kind_of(d, limits), [0, 0]); a[0] += not f; a[1] += 1
    return {k: (a+2)/(b+4) for k, (a, b) in n.items()}


def repeats(plates, missed, limits, most):
    """{plate number: how often it is shown, 1 to `most`}: a plate counts as its most often missed defect type. plates [(number, defects)]"""
    if not missed: return {}
    lo, hi = min(missed.values()), max(missed.values()); part = lambda d: max((missed.get(kind_of(q, limits), lo) for q in d), default=lo); return {i: 1+(most-1)*(part(d)-lo)/max(hi-lo, .1) for i, d in plates}


def smooth_truth(defects, device='cuda'): return SmoothTruth(CFG, defects, device)
