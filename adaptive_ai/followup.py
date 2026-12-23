"""Version 2 analysis on validation plates only.

  python -B -m adaptive_ai.followup reverses      (do reverses ever help? uses the GPU)
  python -B -m adaptive_ai.followup summary       (all candidates: every seed, their mean, the averaged selector; CPU)"""
import json
import sys

import numpy as np
import torch

from .compare import VALIDATION2, interval, read
from .engine import Scans
from .guard import Guard, Stop
from .options import OptionTester
from .rule import Geometry
from .score import SmoothTruth, combine
from .setup import HERE, build_options, load_config
from .train import RUNS, load_spec
from .world import Bank, make_split, option_recordings, recordings

FAMILIES = {'original (version 1)': ('d2', ''), 'original, reverses blocked': ('d2', ' blocked'), 'clean recipe': ('base', ''), 'clean recipe, reverses blocked': ('base', ' blocked'), 'retrained without reverses': ('norev', ''), 'no DAgger': ('nodagger', ''), 'no DAgger, same number of points': ('nodagger big', ''),
            'one DAgger round': ('dagger1', ''), 'no symmetry': ('nosym', ''), 'no fixed start': ('nostart', ''), '2x plates': ('plates2x', ''), '4x plates': ('plates4x', '')}
SIMPLE = ('uncertainty rule', 'fixed list', 'same start, then random', 'random without reverses', 'random', 'oracle')
LATE = (5, 10, 15, 20, 30, 40, 49)
PAIRS = (('one DAgger round', 'no DAgger'), ('clean recipe', 'one DAgger round'), ('no DAgger, same number of points', 'no DAgger'), ('2x plates', 'clean recipe'), ('4x plates', '2x plates'), ('4x plates', 'no DAgger, same number of points'), ('2x plates', 'no DAgger, same number of points'))


def validation_plates(cfg, opt, damaged=True): return [p for s in VALIDATION2 for p in make_split(cfg, opt, s) if len(p.defects) or not damaged]


def reverses(models=('d2_s0', 'base_s0'), draws=16):
    """Two questions, both answered with possible new recordings that the choice itself never saw (smooth score, 16 noise draws).
    1. Whenever the selector picks a reverse: how much does it help, compared with its own best choice that is not a reverse?
    2. At fixed counts: is the best reverse ever better than the best other option? Chosen with 8 draws, judged with the other 8."""
    cfg = load_config(); opt = build_options(cfg); plates = validation_plates(cfg, opt); out = {}
    with Guard(cfg, 'reverse check') as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); T = OptionTester(bank)
        for name in models:
            sel, _ = load_spec(name, opt, geo); picked, fixed = [], []
            for j in range(0, len(plates), 15):
                group = plates[j:j+15]; s = Scans(bank, group, np.stack([recordings(cfg, opt, p, 'val-0') for p in group])); smooth = [SmoothTruth(cfg, p.defects, 'cuda') for p in group]; sel.reset(group, None)
                for k in range(50):
                    g.check(); v = s.view(); pick = sel(v); rev = v.acquired[:, geo.rev]; sel.reverses = 'blocked'; other = sel(v); sel.reverses = 'allowed'
                    for i, p in enumerate(group):
                        chose = bool(rev[i, pick[i]]); look = k in LATE
                        if not chose and not look: continue
                        y = torch.tensor(option_recordings(cfg, opt, p, draws, ('reverse check', k)), device='cuda'); a = smooth[i].sums_of_atoms(bank); d = torch.cat([T.improvements(s.logw[i], a, smooth[i], q, k)[0] for q in y.split(4)])
                        if chose: picked.append([k, float(d[:, pick[i]].mean()), float(d[:, other[i]].mean()), j+i])
                        if look:
                            e, f = d[:8].mean(0), d[8:].mean(0); ok = v.remaining[i]; A, B = (int(torch.where(m, e, -torch.inf).argmax()) for m in (ok & rev[i], ok & ~rev[i])); fixed.append([k, float(f[A]), float(f[B]), j+i])
                    s.acquire(pick)
                print(name, j+len(group), f'{g.elapsed():.0f} s', flush=True)
            P, F = np.array(picked), np.array(fixed); part = lambda M, lo, hi: M[(M[:, 0] >= lo) & (M[:, 0] < hi)]
            def row(M):
                if not len(M): return None
                per = [M[M[:, 3] == q, 1].mean()-M[M[:, 3] == q, 2].mean() for q in np.unique(M[:, 3])]; return dict(cases=len(M), gain_of_reverse=round(float(M[:, 1].mean()), 5), gain_of_other=round(float(M[:, 2].mean()), 5), reverse_was_better=round(float((M[:, 1] > M[:, 2]).mean()), 3), reverse_helped_at_all=round(float((M[:, 1] > 0).mean()), 3), reverse_minus_other=interval(per))
            out[name] = dict(when_the_selector_picks_a_reverse={f'{a+1}-{b}': row(part(P, a, b)) for a, b in ((0, 10), (10, 20), (20, 30), (30, 50), (0, 50))}, best_reverse_against_best_other={f'after {k}': row(part(F, k, k+1)) for k in LATE})
    (HERE/'results/followup_reverses.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def summary():
    cfg = load_config(); opt = build_options(cfg); plates = validation_plates(cfg, opt); ids = [p.id for p in plates]; old = np.array([i.startswith('validation-') for i in ids]); kinds = np.array([len(p.defects) for p in plates]); raw = {}
    for r in read(RUNS/'validation/v2'):
        if r['plate'] in ids: raw.setdefault(r['method'], {}).setdefault(r['plate'], []).append((combine(cfg, r['errors']), r['met'], np.mean([opt.reverse[x] in set(r['options'][:i].tolist()) for i, x in enumerate(r['options'][:30])]), r['fallbacks']))
    C = {m: np.array([np.mean([x[0] for x in t[i]], 0) for i in ids]) for m, t in raw.items() if len(t) == len(ids)}; met = {m: np.array([np.mean([x[1] for x in t[i]], 0) for i in ids]) for m, t in raw.items() if m in C}; ever = {m: np.array([np.mean([x[1][:30].any() for x in t[i]]) for i in ids]) for m, t in raw.items() if m in C}; rev = {m: float(np.mean([x[2] for t in raw[m].values() for x in t])) for m in C}
    avg = lambda c: c[:, :30].mean(1)
    def row(c, names):
        e = {m: np.mean([v[n] for n in names], 0) for m, v in dict(met=met, ever=ever).items()}; a = avg(c); return dict(main=round(float(a.mean()), 4), old_30_plates=round(float(a[old].mean()), 4), new_90_plates=round(float(a[~old].mean()), 4), **{f'{k} defects': round(float(a[kinds == k].mean()), 4) for k in (1, 2, 3)}, at={k: round(float(c[:, i].mean()), 4) for k, i in ((5, 4), (8, 7), (12, 11), (20, 19), (30, 29), (50, 30)) if i < c.shape[1]}, targets_met_at_30=round(float(e['met'][:, 29].mean()), 4), ever_met=round(float(e['ever'].mean()), 4), reverse_share=round(float(np.mean([rev[n] for n in names])), 3), curve=np.round(c.mean(0), 4).tolist())
    fam = {}; curves = {}
    for label, (p, end) in FAMILIES.items():
        n = [f'selector {p} s{s}{end}' for s in range(3)]; a = f'selector {p} avg{end}'
        if any(x not in C for x in [*n, a]): print('not complete:', label); continue
        curves[label] = np.mean([C[x] for x in n], 0); curves[label+' | averaged'] = C[a]; fam[label] = dict(seeds=[round(float(avg(C[x]).mean()), 4) for x in n], seeds_at_50=[round(float(C[x][:, 30].mean()), 4) for x in n], mean_of_seeds=row(curves[label], n), averaged_selector=row(C[a], [a]))
    simple = {m: row(C[m], [m]) for m in SIMPLE if m in C}; curves.update({m: C[m] for m in simple})
    for label in fam:
        for against in ('original (version 1)', 'clean recipe', 'uncertainty rule', 'fixed list', 'random without reverses'):
            if against in curves and against != label:
                for at, f in (('1-30', avg), ('at 50', lambda c: c[:, 30])):
                    fam[label].setdefault(f'mean of seeds minus {against}', {})[at] = interval(f(curves[label])-f(curves[against])); fam[label].setdefault(f'averaged selector minus {against}', {})[at] = interval(f(curves[label+' | averaged'])-f(curves[against+' | averaged' if against in fam else against]))
    direct = {}
    for a, b in PAIRS:
        if a in fam and b in fam: direct[f'{a} minus {b}'] = {f'{kind}, {at}': interval(f(curves[a+end])-f(curves[b+end])) for kind, end in (('mean of seeds', ''), ('averaged selector', ' | averaged')) for at, f in (('1-30', avg), ('at 50', lambda c: c[:, 30]))}
    (HERE/'results/followup_validation.json').write_text(json.dumps(dict(plates=len(ids), selectors=fam, other_methods=simple, direct_comparisons=direct), indent=1))
    for l, f in fam.items(): d = f.get('mean of seeds minus clean recipe', {}); print(f"{l:34s}", f['seeds'], 'mean', f['mean_of_seeds']['main'], 'avg', f['averaged_selector']['main'], '| at 50:', f['mean_of_seeds']['at'][50], f['averaged_selector']['at'][50], '| vs clean', [(k, v['difference'], v['low'], v['high']) for k, v in d.items()], 'rev', f['mean_of_seeds']['reverse_share'], 'targets', f['mean_of_seeds']['targets_met_at_30'], f['mean_of_seeds']['ever_met'])
    for m, r in direct.items(): print(f'{m:62s}', [(k, v['difference'], v['low'], v['high']) for k, v in r.items()])
    for m, r in simple.items(): print(f"{m:34s}", r['main'], r['at'], r['targets_met_at_30'], r['ever_met'])


if __name__ == '__main__':
    try: dict(reverses=reverses, summary=summary)[sys.argv[1]]()
    except Stop as e: print('STOPPED:', e, '- run the same command again'); raise SystemExit(75)
