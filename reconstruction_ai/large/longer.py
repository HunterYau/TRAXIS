"""Extra information, asked for by the user on 2026-12-28: the comparison graphs up to 70 recordings instead of 30. The 52 adaptive checking plates, full real-life effects, all senders, the same 5 draws.
It trains nothing, never opens the final test, and changes neither the benchmarks nor the verdict, which use the first 30 recordings.

  python -B -u -m reconstruction_ai.large.longer            (in tmux; given again, it continues)
  python -B -m reconstruction_ai.large.longer graphs        (only the graphs again, no graphics card)
  python -B -u -m reconstruction_ai.large.longer combined   (the three seeds together; the rule of rehearsal/REPORT.md, Later work 20, decides whether they replace seed 0)

Methods: random, the fixed list of the first round (chosen with normal conditions), the one of the second round (real life), the uncertainty rule and the adaptive AI (seed 0). The lists are continued to 70 exactly as
they were made: same 102 adaptive training plates, same conditions, always the recording that helps the average plate most. Their first 30 stay. If that doesn't fit into LIMIT hours, both lists stop at 30.
The adaptive AI practised with up to 30 recordings only; the graphs mark everything after that.

How the lead of the adaptive AI is read (fixed before the run): bands are 95% from resampling whole plates, the same draws for all methods, for each number of recordings by itself.
  largest: where the average lead is largest.   not proven: from this number on, the band includes 0 or lies below it at every later number.   overtaken: another method is ahead on average at least 3 numbers in a row."""
import csv
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from .benchmarks import GROUPS, goals
from .core import save_json

N, PRACTISED, LIMIT, TASK, DRAWS = 70, 30, .8, 'graphs to 70', 10000; NEEDED = .788; TOGETHER = 'combined adaptive AI'; AI = 'adaptive AI'; INK, SOFT = '#191919', '#666666'; SHOWN = (3, 5, 10, 15, 20, 30, 50, 70)
STYLE = {'random': ('#666666', (0, (1, 1.2)), 'o'), 'old fixed list': ('#b0489e', (0, (3, 1.5)), 'v'), 'new fixed list': ('#00b894', (0, (6, 2)), 's'), 'uncertainty rule': ('#f47230', (0, (6, 2, 1, 2)), '^'), AI: ('#257de0', '-', 'D')}          # combined: added by with_combined, only if it is chosen
GRAPHS = {'holes_found': ('Holes found', 'holes found (%)', 'found'), 'map_score': ('Average map score', 'map score (1 = perfect)', 'score'), 'good_map': ('Plates with a good map', 'plates with a good map (%)', 'good'), 'false_holes': ('False holes', 'false holes per 100 scans', 'false')}
PLATES = {'all plates': 'all_plates', 'one-hole plates': 'one_hole', 'two-hole plates': 'two_holes'}


# ---------------------------------------------------------------- numbers
def tidy(rows, n=N):
    """{method: {plate: {key: [n, holes or 1], averaged over the draws}}}, holes of every plate. After the end of a list: nan."""
    out, T = {}, {}
    for r in rows:
        k = len(r['score']); T.setdefault(r['plate'], r['defects']); v = dict(score=[[x] for x in r['score']], false=[[100.*s['false']] for s in r['steps']], found=[[100.*(e is not None) for e in s['each']] for s in r['steps']], good=[[100.*goals(s['each'], s['false'])[1]] for s in r['steps']])
        out.setdefault(r['method'], {}).setdefault(r['plate'], []).append({q: np.pad(np.array(x, float)[:n], ((0, max(0, n-k)), (0, 0)), constant_values=np.nan) for q, x in v.items()})
    if len({frozenset(v) for v in out.values()}) > 1 or len({len(q) for v in out.values() for q in v.values()}) > 1: raise ValueError('the methods were not run on the same plates and draws')
    return {m: {p: {k: np.mean([q[k] for q in v], 0) for k in v[0]} for p, v in sorted(t.items())} for m, t in out.items()}, T


def curves(X, T, key, group, draws=DRAWS, ahead=AI):
    """-> plates, holes, {method: (mean, low, high)}, {other method: lead of the method `ahead` (mean, low, high)}, each [n]. Holes count equally for `found`, plates for the rest."""
    which, _ = GROUPS[group]; ids = [p for p in sorted(T) if which(T[p])]; size = np.array([len(T[p]) if key == 'found' else 1 for p in ids], float); rng = np.random.default_rng(0); w = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(draws)]).astype(float); w /= (w @ size)[:, None]
    V = {m: np.stack([X[m][p][key].sum(1) for p in ids]) for m in STYLE if m in X}; B = {m: w @ v for m, v in V.items()}; band = lambda v, b: (v.sum(0)/size.sum(), *np.quantile(b, (.025, .975), 0))
    return len(ids), sum(len(T[p]) for p in ids), {m: band(V[m], B[m]) for m in V}, {m: band(V[ahead]-V[m], B[ahead]-B[m]) for m in V if m not in (AI, TOGETHER)}


def reading(lead):
    """What the docstring calls largest, not proven and overtaken. Numbers of recordings start at 1."""
    y, lo, hi = lead; n = int(np.isfinite(y).sum()); y, lo, hi = y[:n], lo[:n], hi[:n]; top = int(np.argmax(y)); proven = np.flatnonzero(lo > 0); last = int(proven[-1])+1 if len(proven) else 0; behind = y < 0; runs = []; i = 0
    while i < n:
        j = i
        while j < n and behind[j]: j += 1
        if j-i >= 3: runs.append([i+1, j])
        i = max(j, i+1)
    return dict(until=n, largest_at=top+1, largest=float(y[top]), largest_95=[float(lo[top]), float(hi[top])], proven_at=[int(k)+1 for k in proven], not_proven_from=last+1 if last < n else None, overtaken=runs, behind_beyond_chance_at=[int(k)+1 for k in np.flatnonzero(hi < 0)])


# ---------------------------------------------------------------- pictures
def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    p.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'pdf.fonttype': 42}); return p


def axes(ax, ylabel, n=N, note=True):
    ax.axvspan(PRACTISED, n, color='#f1f0ec', lw=0, zorder=0); ax.axvline(PRACTISED, color='#8a8a8a', lw=1.3, ls=(0, (3, 3)), zorder=1); ax.set_xlim(1, n); ax.set_xticks([1, *range(10, n+1, 10)]); ax.set_xlabel('number of recordings', color=INK); ax.set_ylabel(ylabel, color=INK); ax.tick_params(colors=INK, length=0, pad=6); ax.grid(color='#e4e4e4', lw=1); ax.set_axisbelow(True); [ax.spines[q].set_visible(False) for q in ('top', 'right', 'left')]; ax.spines['bottom'].set_color('#cccccc')
    if note: ax.text(PRACTISED+.8, .025, 'after 30: the adaptive AI\nnever practised this', transform=ax.get_xaxis_transform(), fontsize=11.5, color=SOFT, va='bottom', zorder=6)


def lines(ax, C, key, note=True):
    x = np.arange(1, N+1); axes(ax, next(g[1] for g in GRAPHS.values() if g[2] == key), note=False); high = key == 'false' or np.nanmax([np.nanmax(h[PRACTISED:]) for *_, h in C.values()]) < (.6 if key == 'score' else 60)          # the words go where no line is
    for m, (y, lo, hi) in C.items(): c, s, k = STYLE[m]; ax.fill_between(x, lo, hi, color=c, alpha=.11, lw=0, zorder=2); ax.plot(x, y, color=c, ls=s, lw=2.6, marker=k, ms=7.5, mec='white', mew=1.2, markevery=[0, *range(4, 30, 5), *range(39, N, 10)], label=m, zorder=3+list(STYLE).index(m)*.1, clip_on=False)
    top = 1. if key == 'score' else 100. if key != 'false' else max(20., 20*np.ceil(max(np.nanmax(h) for *_, h in C.values())/20-1e-9)); ax.set_ylim(0, top)
    if note: ax.text(PRACTISED+.8, .97 if high else .025, 'after 30: the adaptive AI\nnever practised this', transform=ax.get_xaxis_transform(), fontsize=11.5, color=SOFT, va='top' if high else 'bottom', zorder=6)


def finish(g, ax, title, about, path, top, foot, legend=True):
    g.text(.02, 1-.022*8/g.get_figheight(), title, fontsize=21, fontweight='bold', color=INK, va='top'); sub = g.text(.02, 1-.078*8/g.get_figheight(), about, fontsize=14.5, color=SOFT, va='top'); h, l = ax.get_legend_handles_labels()
    wide = sub.get_window_extent(g.canvas.get_renderer()).width/(.96*g.bbox.width); sub.set_fontsize(14.5/max(1, wide))                  # a long line gets smaller instead of being cut off
    if legend: g.legend(h, l, loc='upper left', bbox_to_anchor=(.01, 1-.115*8/g.get_figheight()), ncol=6, frameon=False, fontsize=15 if len(l) < 6 else 13, handlelength=2.8, columnspacing=1.3, labelcolor=INK)
    g.text(.02, .012, foot, fontsize=11.5, color=SOFT); [g.savefig(f'{path}.{e}', dpi=170, facecolor='white') for e in ('png', 'pdf')]; g.clf()


BAND = 'Shaded colours: 95% band from resampling whole plates.'; LISTS = ' Both fixed lists: numbers 31 to 70 were added on adaptive training plates in the same way as the first 30.'; SHORT = ' Both fixed lists end at 30.'


def lead_picture(p, D, R, title, about, path, foot):
    """One column per other method, score above, holes found below."""
    names = list(D['score']); g, A = p.subplots(2, len(names), figsize=(20, 10.6), sharex=True, sharey='row'); x = np.arange(1, N+1)
    for row, (key, unit) in enumerate((('score', 'lead in map score'), ('found', 'lead in holes found\n(percentage points)'))):
        digits = (lambda v: f'{v:+.3f}') if key == 'score' else (lambda v: f'{v:+.0f}'); low = min(np.nanmin(v[1]) for v in D[key].values()); high = max(np.nanmax(v[2]) for v in D[key].values()); room = high-low
        for ax, m in zip(A[row], names):
            y, lo, hi = D[key][m]; r = R[key][m]; c = STYLE[m][0]; axes(ax, unit if m == names[0] else '', note=False); ax.axhline(0, color=INK, lw=1.4, zorder=2.5); ax.fill_between(x, lo, hi, color=c, alpha=.2, lw=0, zorder=2); ax.plot(x, y, color=c, lw=2.6, zorder=3); ax.set_ylim(low-.05*room, high+.30*room); ax.set_xlabel('number of recordings' if row else '')
            if row == 0: ax.set_title(f'minus {m}', fontsize=16.5, color=INK, fontweight='bold', pad=8)
            k = r['largest_at']; ax.plot([k], [r['largest']], marker='D', ms=10, mfc='white', mec=INK, mew=2, zorder=5, clip_on=False); T = [f'\u25c7 largest: {digits(r["largest"])} at {k}']; q = r['not_proven_from']
            if q and r['proven_at']: ax.axvline(q, color='#b3261e', lw=1.8, ls=(0, (5, 2)), zorder=2.6)
            T.append('\u254e never beyond chance' if not r['proven_at'] else f'\u254e not proven from {q} on' if q else f'beyond chance up to {r["until"]}'); T.append('overtaken: '+(', '.join(f'{a}\u2013{b}' for a, b in r['overtaken']) if r['overtaken'] else 'no')); ax.text(.97, .975, '\n'.join(T), transform=ax.transAxes, fontsize=12.5, color=INK, va='top', ha='right', linespacing=1.35, zorder=6, bbox=dict(fc='white', ec='none', alpha=.8, pad=2))
    g.subplots_adjust(left=.062, right=.985, top=.855, bottom=.125, wspace=.08, hspace=.1); finish(g, A[0][0], title, about, path, None, foot, legend=False); p.close(g)


def make(rows, folder, draws=DRAWS, conditions='real-life effects', lists=LISTS):
    """All graphs and two CSV files. -> {plates: {key: {method: how the lead reads}}}"""
    p = style(); folder = Path(folder); X, T = tidy(rows); out, leads, says = [], [], {}; full = all(np.isfinite(X[m][q]['score'][-1, 0]) for m in X for q in X[m]); foot = BAND+(lists if full else SHORT); about = lambda n, h: f'{n} adaptive checking plates, simulated, {conditions}, {h} holes; all senders; 5 random draws, averaged inside each plate'
    for group, name in PLATES.items():
        if not any(GROUPS[group][0](t) for t in T.values()): continue
        d = folder/name; d.mkdir(parents=True, exist_ok=True); got = {k: curves(X, T, g[2], group, draws) for k, g in GRAPHS.items()}; n, holes = next(iter(got.values()))[:2]; also = '' if group == 'all plates' else f', {group}'; about_ = about(n, holes); note = foot
        for k, (title, _, key) in GRAPHS.items():
            g, ax = p.subplots(figsize=(13, 8)); lines(ax, got[k][2], key); g.subplots_adjust(left=.085, right=.975, top=.80, bottom=.135); extra = ' Good map: all holes, no false one, position and width within 5 mm, depth within 0.2 mm.' if key == 'good' else ''; finish(g, ax, title+also, about_.replace(', averaged inside each plate', ''), d/k, None, note+('\n'+extra.strip() if extra else '')); p.close(g)
        g, A = p.subplots(2, 2, figsize=(20, 14)); [(lines(ax, got[k][2], GRAPHS[k][2]), ax.set_title(GRAPHS[k][0], fontsize=17, fontweight='bold', color=INK, loc='left')) for ax, k in zip(A.flat, GRAPHS)]; g.subplots_adjust(left=.055, right=.985, top=.865, bottom=.085, wspace=.13, hspace=.27); finish(g, A[0, 0], f'Adaptive AI and the other methods up to 70 recordings{also}', about_, d/'main', None, note+'\nGood map: all holes, no false one, within 5 mm in position and width, 0.2 mm in depth.'); p.close(g)
        lead = lambda D, title, file: (R := {k: {m: reading(v) for m, v in q.items()} for k, q in D.items()}, lead_picture(p, D, R, title, about_, d/file, 'Above 0: the adaptive AI is ahead. Red dashed line: from here on, 0 stays inside the 95% band (or the lead is negative). Overtaken: behind on average for at least 3 numbers in a row.\nGrey area: the adaptive AI never practised with more than 30 recordings.\n'+note))[0]; says[group] = lead({GRAPHS[k][2]: got[k][3] for k in ('map_score', 'holes_found')}, f'Adaptive AI{" (seed 0)" if TOGETHER in X else ""} minus each other method{also}', 'lead_of_the_adaptive_AI')
        if TOGETHER in X: says[f'{group}, combined'] = lead({GRAPHS[k][2]: curves(X, T, GRAPHS[k][2], group, draws, TOGETHER)[3] for k in ('map_score', 'holes_found')}, f'Combined adaptive AI (three seeds together) minus each other method{also}', 'lead_of_the_combined_adaptive_AI')
        for k, (n_, h_, C, L) in got.items():
            unit = {'score': 'score', 'false': 'per 100 scans'}.get(GRAPHS[k][2], '%'); line = lambda m, v, **q: [dict(plates=group, number_of_plates=n, holes=holes, graph=k, **q, method=m, recordings=i+1, value=round(float(v[0][i]), 5), low_95=round(float(v[1][i]), 5), high_95=round(float(v[2][i]), 5), unit=unit, practised=i < PRACTISED) for i in range(N) if np.isfinite(v[0][i])]; out += [r for m, v in C.items() for r in line(m, v)]; leads += [r for m, v in L.items() for r in line(m, v)]
    for f, z in (('all_numbers.csv', out), ('lead_of_the_adaptive_AI.csv', leads)):
        with open(folder/f, 'w', newline='', encoding='utf-8') as h: c = csv.DictWriter(h, list(z[0])); c.writeheader(); c.writerows(z)
    save_json(folder/'how_the_lead_reads.json', says); return says


# ---------------------------------------------------------------- the runs
class NoTime(Exception): pass


def fits(used, each, steps, scans): return used+each*steps*1.08/3600+scans <= LIMIT          # hours used, seconds per list step, steps left, hours for the scans with the lists


def spent(ledger, task=TASK): return sum(r['seconds'] for r in map(json.loads, Path(ledger).read_text().splitlines()) if r['task'].startswith(task))/3600 if Path(ledger).exists() else 0.


def longer_list(u, t, case, to, file, clock):
    """Continues the greedy choice of adaptive.prepare after the recordings of the finished list. Only adaptive training plates. Saved after every recording. clock(steps done, steps left): raises NoTime."""
    from . import adaptive as ad
    old = [int(o) for o in t['fixed_list']]; now_ = json.loads(file.read_text())['list'] if file.exists() else list(old)
    if now_[:len(old)] != old: raise ValueError('the first recordings of the list changed')
    if len(now_) >= to: return now_[:to]
    A = u.pool('adaptive_training'); b = ad.Bench(u.link, A, [A.ids.index(i) for i in t['plates']], case=case); full = list(range(len(b.ids))); ok = b.have[full].all(0).cpu().numpy(); s = ad.Scans(b, full); truth = [ad.SmoothTruth(ad.CFG, d, 'cuda') for d in b.defects]; [s.acquire([o]*len(full)) for o in now_]
    while len(now_) < to: clock(to-len(now_)); now_.append(ad.next_best(s, truth, ok, now_)); s.acquire([now_[-1]]*len(full)); save_json(file, dict(list=now_, conditions=case, plates=b.ids, first=len(old))); u.g.check(); print(f'{file.stem}: {len(now_)} of {to}', flush=True)
    return now_


def main(to=N, dataset=None, W=None, old='adaptive', new='adaptive_real_life', settings=None, model=None, part='adaptive_checking', draws=5, results=None):
    from . import adaptive as ad
    from .core import Guard, load_settings, places
    from .fit import load_model
    s = settings or load_settings(); at = places(s); W = Path(W or at['work']/'plates-work'); results = Path(results or at['work']/'results'); R = results/new/'up_to_70'; K = W/new/'up_to_70'; K.mkdir(parents=True, exist_ok=True); ledger = results/'gpu_ledger.jsonl'; model = model or W/'reconstruction.pt'; before = spent(ledger); t0 = time.time(); hours = lambda: before+(time.time()-t0)/3600
    with Guard(s, TASK, ledger) as g:
        used = load_model(model)[2]['settings']; used['limits'] = s['limits']; up = lambda folder, case: ad.Setup(dataset or at['dataset'], [model], dict(used, adaptive=dict(s['adaptive'], conditions=case)), W/folder, g, results); first, u = up(old, 'normal'), up(new, 'real life'); L1 = first.load()[0]; M = ad.policies(u); L2 = u.load()[0]; P = u.pool(part); idx = [i for i, d in enumerate(P.defects) if len(d)]; benches = {}; took = []
        def play(name, policy, steps):
            for d in range(draws):
                f = K/f'{name.replace(" ", "_")}-{steps}-draw_{d}.json'
                if f.exists(): continue
                if hours() > LIMIT: raise SystemExit(f'STOPPED: {hours():.2f} of {LIMIT} GPU hours used; {name} is not finished')
                b = benches.setdefault(d, ad.Bench(u.link, P, idx, case='real life', draw=d)); t1 = time.time(); r = [q for v in ad.groups(SimpleNamespace(available=b.have), range(len(idx))) for q in ad.run(b, v, policy, steps, 'all', d, g, name)]; took.append(time.time()-t1); save_json(f, [dict(plate=q['plate'], method=name, repeat=d, score=q['score'], steps=q['steps'], defects=q['defects'], recordings=[int(o) for o in q['recordings']]) for q in r]); print(f'{name}, draw {d+1}: {took[-1]:.0f} s; {hours():.2f} of {LIMIT} hours', flush=True)
        for name, policy in (('random', M['random']), ('uncertainty rule', M['uncertainty rule']), (AI, M['adaptive AI'])): play(name, policy, to)
        need = 2*draws*(np.mean(took) if took else 30.)/3600; begun = {}; todo = lambda f, t: to-(len(json.loads(f.read_text())['list']) if f.exists() else len(t['fixed_list'])); F = dict(old=(K/'old_fixed_list.json', first, L1, 'normal'), new=(K/'new_fixed_list.json', u, L2, 'real life')); lists = {}
        def clock(name):
            def check(left):
                b = begun.setdefault(name, (time.time(), left)); done = b[1]-left; each = (time.time()-b[0])/done if done >= 3 else 0.; rest = left+(todo(*F['new'][::2]) if name == 'old' else 0)
                if not fits(hours(), each, rest, need): raise NoTime(f'{hours():.2f} hours used, the lists need {each*rest/3600:.2f} more and their scans {need:.2f}')
            return check
        length = to
        try:
            for name, (f, v, t, case) in F.items(): lists[name] = longer_list(v, t, case, to, f, clock(name))
        except NoTime as e: length = len(L1['fixed_list']); lists = dict(old=L1['fixed_list'], new=L2['fixed_list']); print(f'THE LISTS STAY AT {length}: {e}', flush=True)
        for name in F: play(f'{name} fixed list', ad.FixedList(ad.OPT, [[o] for o in lists[name]]), length)
    rows = [r for m, n in (('random', to), ('old fixed list', length), ('new fixed list', length), ('uncertainty rule', to), (AI, to)) for d in range(draws) for r in json.loads((K/f'{m.replace(" ", "_")}-{n}-draw_{d}.json').read_text())]; save_json(R/'scans.json', rows); save_json(R/'lists.json', dict(length=length, **lists)); make(rows, R); print(f'ALL DONE, {spent(ledger):.2f} of {LIMIT} GPU hours', flush=True); return rows


def with_combined(): STYLE[TOGETHER] = ('#12386b', (0, (9, 1.5)), 'P')


def decide(rows):
    """Later work 20: average score over the first 30 recordings, draws averaged inside each plate, then the plates."""
    by = {}; [by.setdefault(r['plate'], []).append(float(np.mean(r['score'][:PRACTISED]))) for r in rows]; v = float(np.mean([np.mean(q) for q in by.values()])); return dict(score=v, needed=NEEDED, plates=len(by), draws=len(rows)//len(by), chosen='combined' if v >= NEEDED else 'seed 0')


def together(results=None):
    """Runs the combined version on the same 52 plates and draws, and decides by the committed rule."""
    from . import adaptive as ad, benchmarks
    from .core import Guard, load_settings, places
    from .fit import load_model
    s = load_settings(); at = places(s); W = at['work']/'plates-work'; Q = at['work']/'results'; R = Q/'adaptive_real_life/up_to_70'; f = R/'combined_scans.json'; rows = json.loads((R/'scans.json').read_text())
    if not f.exists():
        with Guard(s, 'combined version', Q/'gpu_ledger.jsonl') as g:
            used = load_model(W/'reconstruction.pt')[2]['settings']; used['limits'] = s['limits']; used['adaptive'] = s['adaptive']; u = ad.Setup(at['dataset'], [W/'reconstruction.pt'], used, W/'adaptive_real_life', g, Q); P = u.pool('adaptive_checking'); idx = [i for i, d in enumerate(P.defects) if len(d)]; policy = ad.combined(u, s['adaptive']['seeds']); out = []
            for d in range(s['adaptive']['draws']): b = ad.Bench(u.link, P, idx, case='real life', draw=d); out += [dict(plate=q['plate'], method=TOGETHER, repeat=d, score=q['score'], steps=q['steps'], defects=q['defects'], recordings=[int(o) for o in q['recordings']]) for v in ad.groups(SimpleNamespace(available=b.have), range(len(idx))) for q in ad.run(b, v, policy, N, 'all', d, g, TOGETHER)]; print(f'draw {d+1} done', flush=True)
            save_json(f, out)
    new = json.loads(f.read_text()); z = decide(new); cut = lambda r, name: dict(r, method=name, damaged=True, score=r['score'][:PRACTISED], steps=r['steps'][:PRACTISED]); z['benchmarks'] = benchmarks.report([cut(r, {'old fixed list': 'fixed list', 'new fixed list': benchmarks.SECOND}.get(r['method'], r['method'])) for r in rows if r['method'] != AI]+[cut(r, AI) for r in new]); z['seed_0'] = decide([r for r in rows if r['method'] == AI])['score']; save_json(R/'combined.json', z); print({k: v for k, v in z.items() if k != 'benchmarks'}); benchmarks.show(z['benchmarks'], 'combined version against the others, first 30 recordings')
    if z['chosen'] == 'combined': with_combined(); make(rows+new, R)
    return z


if __name__ == '__main__':
    if sys.argv[1:] == ['combined']: together(); sys.exit()
    if sys.argv[1:] == ['graphs']:
        from .core import load_settings, places
        R = places(load_settings())['work']/'results/adaptive_real_life/up_to_70'; z = R/'combined.json'; more = []
        if z.exists() and json.loads(z.read_text())['chosen'] == 'combined': with_combined(); more = json.loads((R/'combined_scans.json').read_text())
        make(json.loads((R/'scans.json').read_text())+more, R); print('written:', R)
    else: main()
