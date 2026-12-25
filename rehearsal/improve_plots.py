"""Which defects are still missed, and the plots of the improvement work. Reads saved results. ARTIFICIAL PLATES ONLY - NOT REALISTIC.

  python -B -m rehearsal.improve_plots missed     after the final test (about a minute on the GPU)
  python -B -m rehearsal.improve_plots plots"""
import json
import sys

import numpy as np
import torch

from .common import DT, OPT, T, clean, main, save_json
from .feed import Feed, judge
from .improve import HERE, NEW, STORE, Budget, brief, load
from .plates import WORLD, Plates
from .recon import table

VERSIONS = {'current (3 models)': 'current_(3_models)', 'new': 'new'}


def strengths(P):
    """Every defect: plate, x, y, diameter, depth, strength of its own change over the noise, number of defects on its plate, strength relative to the strongest one there."""
    from .signals import Maker, load_fit
    M = Maker(load_fit()); out = []
    for i, d in enumerate(P.defects):
        s = [float(((M.change([q]).reshape(28, 5, T)/P.unit[None, :, None]).square().mean(-1).flatten())[P.und].mean().sqrt())/(WORLD['noise']*2**.5) for q in d]; out += [(i, *q, v, len(d), v/max(s)) for q, v in zip(d, s)]
    return np.array(out)


def groups(W, rows):
    """Share of defects found (average over the repeats) in every group; 35 recordings, all senders."""
    R = [r for r in rows if r['count'] == 35 and r['senders'] == 'all' and r['defects'] and 'case' not in r]; reps = len({r['repeat'] for r in R}); got = {}
    for r in R:
        for m in r['matched']: k = (r['index'], *np.round(m['true'], 2)); got.setdefault(k, []).append(np.hypot(m['found'][0]-m['true'][0], m['found'][1]-m['true'][1]))
    hit = [got.get((int(w[0]), *np.round(w[1:5], 2)), []) for w in W]; assert sum(map(len, hit)) == sum(len(r['matched']) for r in R)
    def by(value, edges): return {f'{a:g} to {b:g}': dict(defects=len(q), found=sum(map(len, q))/(reps*len(q)) if q else None, within_3_mm=sum(v <= 3 for h in q for v in h)/(reps*len(q)) if q else None) for a, b in zip(edges[:-1], edges[1:]) for q in [[h for w, h in zip(W, hit) if a <= value(w) < b]]}
    near = lambda w: float(np.hypot(*(OPT.sensors-w[1:3]).T).min())
    return dict(all=by(lambda w: 0, [0, 1]), strength_relative_to_strongest=by(lambda w: w[7], [0, .25, .5, .75, .9999, 1.1]), strength_over_noise=by(lambda w: w[5], [0, 1, 2, 4, 8, 1000]), defects_on_plate=by(lambda w: w[6], [1, 2, 3, 4]), diameter_mm=by(lambda w: w[3], [10, 20, 30, 40.1]), depth_mm=by(lambda w: w[4], [.5, 1, 1.5, 2.1]), distance_to_nearest_PZT_mm=by(near, [0, 60, 100, 150, 400]))


def missed():
    with Budget('which defects are still missed', 0.) as g:
        P = Plates(NEW); W = strengths(P); out = dict(plates='60 new ARTIFICIAL test plates, 35 recordings, all senders', versions={n: groups(W, [json.loads(l) for l in (STORE/f'final_rows_{f}.jsonl').read_text().splitlines()]) for n, f in VERSIONS.items()})
        names = json.loads((HERE/'frozen.json').read_text())['new']; models, link, f, _ = load(names); Q = Plates('train'); rows = judge(models, Feed(link, **f), Q, (35, 70), ('all',), guard=g); out['new_on_its_own_training_plates'] = table(rows); save_json(HERE/'missed.json', clean(out)); print(json.dumps(clean(out['versions']), indent=1)); print('own training plates', brief(out['new_on_its_own_training_plates']))


def plots():
    from . import plots as q
    p, BLUE, ORANGE, AQUA, YELLOW, INK, SOFT = q.p, q.BLUE, q.ORANGE, q.AQUA, q.YELLOW, q.INK, q.SOFT; J = lambda n: json.loads((HERE/f'{n}.json').read_text()); NOTE = 'Artificial plates, NOT REALISTIC. '
    # 1: the four designs
    C = J('compare_small_current+small_arrivals+small_maps+small_accuracy')['designs']; Z = J('timing'); D = [('small_arrivals', 'arrival-time lookup', BLUE), ('small_maps', 'physics maps', AQUA), ('small_current', 'current design', ORANGE), ('small_accuracy', 'accuracy model', YELLOW)]
    f, ax = p.subplots(1, 3, figsize=(9.6, 2.5), sharey=True); best = lambda n: min(v['median_error_us'] for k, v in Z[n].items() if k.endswith('| 1 echo'))
    for a, title, val, form in ((ax[0], 'Map score', lambda n: C[n]['score'], '{:.2f}'), (ax[1], 'Defects found within 3 mm', lambda n: 100*C[n]['found_within_3_mm'], '{:.0f}%'), (ax[2], 'Arrival-time error left inside the model (µs)', best, '{:.1f}')):
        for y, (n, l, c) in enumerate(D): a.barh(y, val(n), color=c, height=.6); a.text(val(n), y, ' '+form.format(val(n)), va='center', color=INK, fontsize=9)
        a.set_title(title, loc='left'); a.grid(axis='y', visible=False); a.set_xlim(0, 1.18*max(val(n) for n, *_ in D)); a.tick_params(length=0)
    ax[0].set_yticks(range(4), [l for _, l, _ in D]); ax[0].invert_yaxis(); q.done(f, 'improve_designs', NOTE+'40 validation plates, about 25 minutes of training each. Timing: one echo, middle value.', (0, .05, 1, 1))
    # 2: imperfections
    H = J('imperfect_helps')['trained_with']; L = [('more_positions', 'PZT positions'), ('more_speeds', 'thickness and wave speed'), ('more_glue', 'glue'), ('more_scope', 'scope rounding'), ('more_all', 'all four')]; f, ax = p.subplots(1, 2, figsize=(9, 2.7), sharey=True, sharex=True)
    for a, case, title in ((ax[0], 'normal', 'Normal plates'), (ax[1], 'all four', 'Plates with all four imperfections')):
        for y, (n, _) in enumerate(L): d = H[n]['minus_without'][case]; a.plot([d['low'], d['high']], [y, y], color=BLUE, lw=2); a.plot(d['difference'], y, 'o', color=BLUE, ms=8, mec='white', mew=1.2)
        a.axvline(0, color=SOFT, lw=1); a.set_title(title, loc='left'); a.set_xlabel('Change in map score'); a.grid(axis='y', visible=False)
    ax[0].set_yticks(range(5), [l for _, l in L]); ax[0].invert_yaxis(); q.done(f, 'improve_imperfections', NOTE+'Trained with an imperfection minus trained without. 40 validation plates, 95% intervals.', (0, .05, 1, 1))
    # 3 and 4: the final test
    F = J('final'); V = [('current (3 models)', 'current (3 models)', ORANGE), ('new', 'new version', BLUE)]; f, ax = p.subplots(1, 3, figsize=(10, 3.1))
    for a, k, title, m in ((ax[0], 'score', 'Map score', 1), (ax[1], 'found_share', 'Defects found (%)', 100), (ax[2], 'centre_mm', 'Center error of found defects (mm)', 1)):
        for n, l, c in V: r = sorted((r for r in F['versions'][n]['results'] if r['senders'] == 'all' and r[k] is not None), key=lambda r: r['count']); q.lines(a, [x['count'] for x in r], [m*x[k] for x in r], c, l)
        a.set_title(title, loc='left'); a.set_xscale('log'); a.set_xticks([1, 3, 10, 35, 70], ['1', '3', '10', '35', '70']); a.minorticks_off(); a.set_xlabel('Recordings'); a.set_ylim(0)
    ax[2].axhline(3, color=SOFT, lw=1, ls='--'); ax[2].text(1, 3.15, 'target: 3 mm', color=SOFT, fontsize=8); ax[0].legend(frameon=False, loc='upper left'); q.done(f, 'improve_final', NOTE+'60 new test plates, all senders.', (0, .05, 1, 1))
    f, ax = p.subplots(1, 2, figsize=(9, 3.1), sharey=True); X = ['none', '0.1%', '0.2%', '0.5%', '1%']
    for n, l, c in V: a = F['versions'][n]['averages']; q.lines(ax[0], range(5), [a['score']]+[a[f'score {s} speed change'] for s in X[1:]], c, l); q.lines(ax[1], range(3), [a['score'], a['score imperfect'], a['score imperfect, 0.5% speed change']], c, l)
    ax[0].set_xticks(range(5), X); ax[0].set_xlabel('Wave-speed change since the healthy recording'); ax[0].set_title('Speed changes', loc='left'); ax[1].set_xticks(range(3), ['normal', 'imperfect', 'imperfect and\n0.5% speed change']); ax[1].set_title('All four imperfections', loc='left'); ax[0].set_ylabel('Map score'); ax[0].set_ylim(0); ax[1].legend(frameon=False, loc='lower left'); q.done(f, 'improve_robust', NOTE+'60 new test plates, 35 recordings, all senders.', (0, .05, 1, 1))
    # 5: still missed
    M = J('missed')['versions']; f, ax = p.subplots(1, 4, figsize=(11, 3), sharey=True)
    for a, k, title, names in ((ax[0], 'strength_relative_to_strongest', 'Echo strength, compared with\nthe strongest defect on the plate', ['under\n25%', '25 to\n50%', '50 to\n75%', '75 to\n100%', 'strong-\nest']), (ax[1], 'defects_on_plate', 'Defects on the plate', ['1', '2', '3']), (ax[2], 'diameter_mm', 'Diameter (mm)', ['10-20', '20-30', '30-40']), (ax[3], 'depth_mm', 'Depth (mm)', ['0.5-1', '1-1.5', '1.5-2'])):
        for j, (n, l, c) in enumerate(V): v = [100*(r['found'] or 0) for r in M[n][k].values()]; a.bar(np.arange(len(v))+(j-.5)*.39, v, .36, color=c, label=l)
        a.set_xticks(range(len(names)), [f"{t}\n(n={r['defects']})" for t, r in zip(names, M['new'][k].values())], fontsize=8); a.set_title(title, loc='left'); a.grid(axis='x', visible=False); a.tick_params(length=0)
    ax[0].set_ylabel('Found (%)'); ax[0].set_ylim(0, 100); f.legend(*ax[0].get_legend_handles_labels(), loc='lower right', ncol=2, frameon=False, fontsize=8.5); q.done(f, 'improve_missed', NOTE+'60 new test plates, 35 recordings, all senders. n = number of defects.', (0, .05, 1, 1))
    # 6: maps, evenly spread from the worst to the best damaged plate of the new version
    from adaptive_ai.score import combine
    from .common import CFG
    S = torch.load(STORE/'final_maps.pt', weights_only=True); R = [r for r in map(json.loads, (STORE/'final_rows_new.jsonl').read_text().splitlines()) if r['defects'] and r['senders'] == 'all' and r['count'] == 35 and r['repeat'] == 0 and 'case' not in r]; R.sort(key=lambda r: float(combine(CFG, np.array(r['errors'])))); pick = [R[i] for i in np.linspace(0, len(R)-1, 6).round().astype(int)]; P = Plates(NEW, 'cpu')
    q.maps('improve_maps', [(f"score {float(combine(CFG, np.array(r['errors']))):.2f}", P.defects[r['index']], [('current', S['current (3 models)'][r['plate']]['loss'].float()), ('new', S['new'][r['plate']]['loss'].float())]) for r in pick], NOTE+'New test plates, from the worst (left) to the best (right) score of the new version. 35 recordings. Orange circles: true defects.')


if __name__ == '__main__': main({'missed': missed, 'plots': plots}[sys.argv[1]])
