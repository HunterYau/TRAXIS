"""All plots of the report, from the saved results.  python -B -m rehearsal.plots"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
import numpy as np
import torch

from adaptive_ai.compare import interval
from adaptive_ai.score import Truth, combine

from .common import CFG, KHZ, OPT, OUT, RESULTS
from .plates import Plates

BLUE, ORANGE, AQUA, YELLOW, PINK, INK, SOFT = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#191919', '#666666'; PLOTS = RESULTS/'plots'
METHOD = {'random without reverses': (SOFT, 'random without reverses'), 'fixed list': (AQUA, 'fixed list'), 'uncertainty rule': (ORANGE, 'uncertainty rule'), 'adaptive AI': (BLUE, 'adaptive AI')}; SENDERS = {'all': ('all senders', BLUE), 'P1P2': ('P1 and P2 only', ORANGE), 'P1': ('P1 only', AQUA)}
p.rcParams.update({'font.family': 'Segoe UI', 'font.size': 9, 'axes.edgecolor': '#cccccc', 'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.titlecolor': INK, 'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e8e8e8', 'grid.linewidth': .7, 'axes.axisbelow': True})
load = lambda n: json.loads((RESULTS/f'{n}.json').read_text())


def done(f, name, note=None, rect=(0, 0, 1, 1)):
    PLOTS.mkdir(parents=True, exist_ok=True)
    if note: f.text(.01, .005, note, color=SOFT, fontsize=8)
    f.tight_layout(rect=rect); f.savefig(PLOTS/f'{name}.png', dpi=130, facecolor='white'); p.close(f)


def lines(ax, x, y, c, l, **k): ax.plot(x, y, '-o', color=c, lw=2, ms=5, mec='white', mew=.8, label=l, clip_on=False, **k)


def panel(ax, m, title='', top=2., true=None):
    im = ax.imshow(np.asarray(m, float), origin='lower', extent=(0, 500, 0, 500), cmap='Blues', vmin=0, vmax=top); ax.grid(False); ax.set_xticks([0, 250, 500]); ax.set_yticks([0, 250, 500]); ax.set_title(title, fontsize=8.5)
    ax.plot(OPT.sensors[:, 0], OPT.sensors[:, 1], 's', color=SOFT, ms=2.5)
    for x, y, d, _ in true if true is not None else []: ax.add_patch(p.Circle((x, y), d/2, fill=False, ec=ORANGE, lw=1.2))
    return im


def maps(name, cols, note, top=2.):
    """cols: list of (title, true defects, [(label, map)])."""
    r = 1+len(cols[0][2]); f, ax = p.subplots(r, len(cols), figsize=(2.15*len(cols)+.7, 2.25*r+.35), squeeze=False)
    for j, (t, d, M) in enumerate(cols):
        im = panel(ax[0, j], Truth(CFG, d).loss, f'{t}\ntrue', top)
        for i, (l, m) in enumerate(M): panel(ax[i+1, j], m, l, top, d)
    w = f.get_figwidth(); f.tight_layout(rect=(0, .03, 1-.9/w, 1)); c = f.colorbar(im, cax=f.add_axes([1-.75/w, .25, .14/w, .5])); c.set_label('missing material (mm)'); c.outline.set_visible(False); f.text(.01, .008, note, color=SOFT, fontsize=8); PLOTS.mkdir(parents=True, exist_ok=True); f.savefig(PLOTS/f'{name}.png', dpi=130, facecolor='white'); p.close(f)


def signals():
    from .signals import Maker, load_fit, physics_recordings
    M = Maker(load_fit()); f, ax = p.subplots(2, 3, figsize=(12, 5.4), sharex=True)
    for c, (n, want) in enumerate((('one-defect', 'P1>P3@150'), ('two-defects', 'P1>P5@150'), ('two-defects', 'P2>P6@250'))):
        o, x, b, d = physics_recordings(n); i = [OPT.name(q) for q in o].index(want); u = OPT.und[o[i]]; t = np.arange(2000)*.2
        for r, (y, z, l) in enumerate(((b[i], M.healthy()[u], 'healthy signal'), (x[i]-b[i], M.change(d)[u], "defect's change"))):
            ax[r, c].plot(t, y*1e3, color=SOFT, lw=1.6, label='physics simulation'); ax[r, c].plot(t, z.cpu().numpy()*1e3, color=BLUE, lw=1.1, label='artificial signal maker'); ax[r, c].set_title(f'{n}, {want.replace(">", " to ").replace("@", ", ")} kHz: {l}')
        ax[1, c].set_xlabel('time (µs)')
    ax[0, 0].set_ylabel('mV (1 V peak reference burst)'); ax[1, 0].set_ylabel('mV (1 V peak reference burst)'); f.legend(*ax[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False); done(f, 'signal_maker', rect=(0, .05, 1, 1))


def test1():
    M = torch.load(OUT/'test1/t1_maps.pt', weights_only=True); D = {'one-defect': [(300, 150, 40, 2.)], 'two-defects': [(180, 300, 40, 2.), (300, 150, 40, 2.)]}; rows = [('all 70 recordings', None), ('healthy input', 'healthy input'), ("defect's change only", "defect's change only"), ('3 recordings', '3 recordings')]
    maps('test1_maps', [(n, d, [(l, (M[n] if k is None else M[k][n])['loss']) for l, k in rows]) for n, d in D.items()], 'Orange: true outline. Memorized plates.')


def learning():
    f, ax = p.subplots(1, 2, figsize=(10, 3.6))
    for n, c in zip(load('models_used')['models'] if (RESULTS/'models_used.json').exists() else ['m0', 'm1', 'm2'], (BLUE, ORANGE, AQUA)):
        k = load(f'train_{n}')['curve']; s = [r['step']/1000 for r in k]; ax[0].plot(s, [r['loss'] for r in k], color=c, lw=2, label=f'model {n}'); ax[1].plot(s, [r['validation_score'] for r in k], color=c, lw=2, label=f'model {n}')
    for a, t in zip(ax, ('training loss', 'validation map score (artificial plates)')): a.set_title(t); a.set_xlabel('training steps (thousands)'); a.set_ylim(0); a.legend(frameon=False)
    done(f, 'test2_learning')


def test2(name='final', split='test'):
    r = load(f'test2_{name}'); f, ax = p.subplots(2, 3, figsize=(12, 6.4), sharex=True); g = r['average_guess']
    for a, (k, t, s) in zip(ax.flat, (('found_share', 'defects found (%)', 100), ('dice', 'outline overlap (Dice)', 1), ('score', 'map score', 1), ('centre_mm', 'position error (mm), found defects', 1), ('diameter_mm', 'diameter error (mm), found defects', 1), ('depth_mm', 'depth error (mm), found defects', 1))):
        for m, (l, c) in SENDERS.items(): q = [x for x in r['results'] if x['senders'] == m and x[k] is not None]; q.sort(key=lambda x: x['count']); lines(a, [x['count'] for x in q], [x[k]*s for x in q], c, l)
        if g.get(k) is not None: a.axhline(g[k]*s, color=SOFT, lw=1.5, ls='--', label='average guess')
        want = {'dice': .8, 'centre_mm': 3, 'depth_mm': .2}.get(k)
        if want: a.axhline(want, color=PINK, lw=1.5, ls=':', label='target')
        a.set_xscale('log'); a.set_xticks([1, 3, 5, 10, 20, 35, 70]); a.set_xticklabels(['1', '3', '5', '10', '20', '35', '70']); a.minorticks_off(); a.set_ylim(0); a.set_title(t)
    [a.set_xlabel('recordings') for a in ax[1]]; h = {l: q for a in ax.flat for q, l in zip(*a.get_legend_handles_labels())}; f.legend(h.values(), h.keys(), loc='lower center', ncol=5, frameon=False); done(f, 'test2_by_recordings', rect=(0, .05, 1, 1))
    R = [json.loads(x) for x in (OUT/f'test2/{name}_rows.jsonl').read_text().splitlines()]; M = [d for x in R if x['senders'] == 'all' and x['count'] == 35 for d in x['matched']]; P = Plates(split, 'cpu'); hard = {tuple(np.round(d, 3)) for i, q in enumerate(P.pair) if q for d in P.defects[i]}; is_hard = np.array([tuple(np.round(d['true'], 3)) in hard for d in M]) if M else np.zeros(0, bool)
    f, ax = p.subplots(1, 2, figsize=(10, 4.7))
    for a, k, t, lim in ((ax[0], 2, 'diameter (mm)', 55), (ax[1], 3, 'depth (mm)', 2.4)):
        x, y = (np.array([d[w][k] for d in M]) for w in ('true', 'found')); a.plot([0, lim], [0, lim], color=SOFT, lw=1.2); a.scatter(x[~is_hard], y[~is_hard], s=22, color=BLUE, alpha=.55, lw=0, label='found defects'); a.scatter(x[is_hard], y[is_hard], s=34, color=ORANGE, ec='white', lw=.6, label='hard cases'); a.set_xlim(0, lim); a.set_ylim(0, lim); a.set_xlabel(f'true {t}'); a.set_ylabel(f'predicted {t}'); a.set_aspect('equal'); a.legend(frameon=False, loc='upper left')
    done(f, 'test2_size_and_depth', '35 recordings, all senders, artificial test plates. Line: perfect.', (0, .03, 1, 1))
    K = torch.load(OUT/f'test2/{name}_maps.pt', weights_only=True); s = {x['plate']: float(combine(CFG, np.array(x['errors'], float))) for x in R if x['senders'] == 'all' and x['count'] == 35 and x['repeat'] == 0 and x['defects']}; o = sorted(s, key=s.get); pick = [('best', o[-1]), ('good', o[3*len(o)//4]), ('middle', o[len(o)//2]), ('bad', o[len(o)//4]), ('worst', o[0])]; h = next(i for i, d in zip(P.ids, P.defects) if not len(d))
    maps('test2_maps', [(f'{t} ({s[i]:.2f})', P.defects[P.ids.index(i)], [('predicted', K[i]['loss']), ('uncertainty', K[i]['variance'].float().sqrt())]) for t, i in pick]+[('healthy plate', [], [('predicted', K[h]['loss']), ('uncertainty', K[h]['variance'].float().sqrt())])], 'Artificial test plates, 35 random recordings from all senders. Number: map score. Orange: true outline.')


def test3(name='final'):
    r = load(f'compare_{name}')['senders']; f, ax = p.subplots(1, 3, figsize=(12, 4.1), sharey=True); x = range(1, 31)
    for a, (m, (l, _)) in zip(ax, SENDERS.items()):
        for k, (c, t) in METHOD.items(): a.plot(x, r[m]['damaged'][k]['curve'][:30], color=c, lw=2, label=t)
        if m == 'all' and 'oracle' not in name and (RESULTS/'oracle_pick_test.json').exists(): pass
        a.set_title(l); a.set_xlabel('measurements'); a.set_ylim(0); a.set_xlim(1, 30)
    ax[0].set_ylabel('map score, damaged plates'); f.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False); done(f, 'test3_scores', rect=(0, .06, 1, 1))
    R = [json.loads(x) for x in (RESULTS/f'compare_{name}_plates.jsonl').read_text().splitlines()]; by = {}; [by.setdefault((q['method'], q['plate']), []).append(np.mean(q['score'][:30])) for q in R if q['senders'] == 'all']; sp = 'pick_test' if name == 'final' else 'pick_validation'; ids = [i for i, d in zip(Plates(sp, 'cpu').ids, Plates(sp, 'cpu').defects) if len(d)]; a0 = np.array([np.mean(by['random without reverses', i]) for i in ids]); f, ax = p.subplots(figsize=(7.5, 3.2)); names = ['fixed list', 'uncertainty rule', 'adaptive AI']
    for y, m in enumerate(names):
        d = np.array([np.mean(by[m, i]) for i in ids])-a0; v = interval(d); ax.scatter(d, y+np.random.default_rng(0).uniform(-.18, .18, len(d)), s=14, color=METHOD[m][0], alpha=.4, lw=0); ax.plot([v['low'], v['high']], [y, y], color=INK, lw=3); ax.plot(v['difference'], y, 'o', color=INK, ms=8, mec='white'); ax.text(1.01, y, f"{v['difference']:+.3f} ({v['low']:+.3f} to {v['high']:+.3f})", va='center', transform=ax.get_yaxis_transform(), color=INK)
    ax.axvline(0, color=SOFT, lw=1); ax.set_yticks(range(3)); ax.set_yticklabels(names); ax.grid(axis='y', visible=False); ax.set_xlabel('average score over measurements 1-30, minus random without reverses'); done(f, 'test3_difference')


def test4():
    M = torch.load(OUT/'test4/maps.pt', weights_only=True); r = load('test4'); D = r['reconstruction']; N = ['S1', 'S2', 'S1S3', 'one-defect', 'two-defects']; maps('test4_maps', [(n, D[n]['true'], [(v, M[f'{v}/{n}']['loss']) for v in ('original', 'practised')]) for n in N], 'Physics-simulated plates, all available recordings. S1, S2 and S1S3 were unseen. Orange: true outline.')
    f, ax = p.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for a, n in zip(ax, N[:3]): [a.plot(range(1, 21), r['adaptive'][n][k]['smooth_curve'], color=METHOD[k][0], lw=2, label=k) for k in ('random without reverses', 'uncertainty rule', 'adaptive AI')]; a.set_title(n); a.set_xlabel('measurements'); a.set_ylim(0); a.set_xticks([1, 5, 10, 15, 20])
    ax[0].set_ylabel('smooth map score'); f.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False); done(f, 'test4_choosing', rect=(0, .07, 1, 1))


def stress():
    r = load('stress')['cases']; f, ax = p.subplots(1, 2, figsize=(11, 3.6), sharey=True); y = np.arange(len(r))[::-1]
    v = [next(x['score'] for x in c['reconstruction'] if x['count'] == 35) for c in r.values()]; ax[0].barh(y, v, .55, color=AQUA); [ax[0].text(a+.005, b, f'{a:.2f}', va='center', color=INK) for a, b in zip(v, y)]; ax[0].set_yticks(y); ax[0].set_yticklabels(list(r)); ax[0].set_title('reconstruction: map score, 35 random recordings')
    for m, k in (('random without reverses', -.2), ('adaptive AI', .2)): v = [c[m]['average_1_to_20'] for c in r.values()]; ax[1].barh(y+k, v, .36, color=METHOD[m][0], label=m); [ax[1].text(a+.003, b, f'{a:.2f}', va='center', color=INK, fontsize=8) for a, b in zip(v, y+k)]
    ax[1].set_title('average map score, measurements 1-20'); [a.grid(axis='y', visible=False) for a in ax]; f.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False); done(f, 'stress', rect=(0, .07, 1, 1))


if __name__ == '__main__':
    import sys
    for n in sys.argv[1:] or ('signals', 'test1', 'learning', 'test2', 'test3', 'test4', 'stress'): globals()[n](); print(n)
