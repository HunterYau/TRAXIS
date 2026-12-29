"""Graphs of the adaptive AI and the other methods, for every number of recordings from 1 to 30. Uses the scans saved by `adaptive compare` or `final-test`; no graphics card.

  python -B -m reconstruction_ai.large.graphs SCANS.json FOLDER

Lines: average over the plates; random repeats are averaged inside each plate first. Bands: 95%, from resampling whole plates 10,000 times (the same draws for every method). One CSV with all numbers."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .benchmarks import GROUPS, METHODS, RULES, SECOND, tidy

N = RULES['recordings']; DRAWS = 10000; INK, SOFT = '#191919', '#666666'; ORDER = (*METHODS[:2], SECOND, *METHODS[2:])
STYLE = {'random': ('#666666', (0, (1, 1.2)), 'o'), 'fixed list': ('#00b894', (0, (6, 2)), 's'), SECOND: ('#b0489e', (0, (3, 1.5)), 'v'), 'uncertainty rule': ('#f47230', (0, (6, 2, 1, 2)), '^'), 'adaptive AI': ('#257de0', '-', 'D')}          # same colours as rehearsal/plots.py; line style and marker differ too, for print and colour-blind readers
SENDERS = {'all': 'all senders', 'P1P2': 'only P1 and P2 send', 'P1': 'only P1 sends'}
GRAPHS = {'holes_found': ('Holes found', 'holes found (%)', 'found', 'all plates', None), 'map_score': ('Average map score', 'map score (1 = perfect)', 'score', 'all plates', None), 'good_map': ('Plates with a good map', 'plates with a good map (%)', 'good', 'all plates', None), 'false_holes': ('False holes', 'false holes per 100 scans', 'false', 'all plates', None),
          'goal_1': ('Plates that reached goal 1: all holes found, no false hole', 'plates that reached goal 1 (%)', 'goal1', 'all plates', RULES['share_goal1']), 'goal_2': ('Plates that reached goal 2: a good map', 'plates that reached goal 2 (%)', 'goal2', 'all plates', RULES['share_goal2']),
          'holes_found_one_hole': ('Holes found, one-hole plates', 'holes found (%)', 'found', 'one-hole plates', None), 'holes_found_two_holes': ('Holes found, two-hole plates', 'holes found (%)', 'found', 'two-hole plates', None), 'holes_found_20x0.75': ('Holes found, 20 mm wide and 0.75 mm deep', 'holes found (%)', 'found', '20x0.75', None), 'holes_found_0.75_deep': ('Holes found, 0.75 mm deep', 'holes found (%)', 'found', '0.75 mm deep', None)}
NOTES = {'good_map': 'Good map: all holes found, no false hole, position and width within 5 mm, depth within 0.2 mm.', 'goal_1': 'Reached: from this recording on, it holds for 3 recordings in a row.', 'goal_2': 'Good map: position and width within 5 mm, depth within 0.2 mm. Reached: from this recording on, it holds 3 times in a row.'}


def curves(X, T, key, group, draws=DRAWS):
    """-> number of plates, number of holes, {method: (mean, low, high)}, each [30]."""
    which, want = GROUPS[group]; ids = [p for p in T if which(T[p])]; holes = np.array([sum(map(want, T[p])) for p in ids])
    if not ids: return 0, 0, {}
    pick = np.random.default_rng(0).integers(0, len(ids), (draws, len(ids))); w = np.stack([np.bincount(q, minlength=len(ids)) for q in pick]).astype(float); out = {}; size = holes.astype(float) if key == 'found' else np.ones(len(ids))
    for m in ORDER:
        if m not in X: continue
        v = np.stack([X[m][p][key].mean(0)[:, [want(d) for d in T[p]]].sum(1) if key == 'found' else X[m][p][key].mean(0) for p in ids])*(1 if key == 'score' else 100); b = w @ v/(w @ size)[:, None]; out[m] = (v.sum(0)/size.sum(), *np.quantile(b, (.025, .975), 0))
    return len(ids), int(holes.sum()), out


def draw(f, title, about, ylabel, C, top, line, note):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    p.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 17, 'pdf.fonttype': 42}); g, ax = p.subplots(figsize=(12, 8)); x = np.arange(1, N+1)
    if line: ax.axhline(100*line, color=SOFT, lw=2, ls=(0, (6, 4)), zorder=1.5); ax.text(1.15, 100*line+1.2, f'{line:.0%} of the plates', color=SOFT, fontsize=16, va='bottom', bbox=dict(fc='white', ec='none', alpha=.75, pad=1.5), zorder=2.5)
    for m, (y, lo, hi) in C.items(): c, s, k = STYLE[m]; ax.fill_between(x, lo, hi, color=c, alpha=.14, lw=0, zorder=2); ax.plot(x, y, color=c, ls=s, lw=3, marker=k, ms=9, mec='white', mew=1.5, markevery=[0, *range(4, N, 5)], label=m, zorder=3+ORDER.index(m)*.1, clip_on=False, solid_capstyle='round')
    ax.set_xlim(1, N); ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_ylim(0, top); ax.set_yticks(np.linspace(0, top, 6 if top <= 1 or top == 100 else 5)); ax.set_xlabel('number of recordings', color=INK, fontsize=19); ax.set_ylabel(ylabel, color=INK, fontsize=19); ax.tick_params(colors=INK, labelsize=17, length=0, pad=8); ax.grid(color='#e8e8e8', lw=1); ax.set_axisbelow(True)
    for q in ('top', 'right', 'left'): ax.spines[q].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc'); g.text(.02, .975, title, fontsize=22, fontweight='bold', color=INK, va='top'); g.text(.02, .92, about, fontsize=16, color=SOFT, va='top'); g.legend(loc='upper left', bbox_to_anchor=(.01, .885), ncol=len(C), frameon=False, fontsize=17, handlelength=3, columnspacing=1.6, labelcolor=INK); g.text(.02, .012, '\n'.join(filter(None, (note, 'Shaded: 95% band from resampling whole plates.'))), fontsize=12.5, color=SOFT, linespacing=1.35)
    g.subplots_adjust(left=.1, right=.97, top=.79, bottom=.16); g.canvas.draw(); wide = [t.get_text() for t in g.texts if t.get_window_extent().x1 > g.bbox.x1]
    if wide: print(f'{Path(f).name}: text too long for the picture: {wide}')
    [g.savefig(f'{f}.{e}', dpi=200, facecolor='white') for e in ('png', 'pdf')]; p.close(g)


def make(scans, folder, draws=DRAWS):
    """scans: dict(plates_are, senders={mode: rows}) or its file. plates_are: which plates, for the title, e.g. 'adaptive checking plates, simulated'. Returns the CSV file."""
    if not isinstance(scans, dict): scans = json.loads(Path(scans).read_text(encoding='utf-8'))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); out = []
    for mode, rows in scans['senders'].items():
        X, T = tidy(rows); d = folder/SENDERS.get(mode, mode).replace(' ', '_'); d.mkdir(exist_ok=True)
        for name, (title, ylabel, key, group, line) in GRAPHS.items():
            n, holes, C = curves(X, T, key, group, draws)
            if not C: print(f'{name}: no such plates, no graph'); continue
            top = 1. if key == 'score' else 100. if key != 'false' else max(20., 20*np.ceil(max(h.max() for *_, h in C.values())/20-1e-9)); count = f'{n} {scans["plates_are"]}, {holes} hole{"s" if holes != 1 else ""}'; draw(d/name, title, f'{count}; {SENDERS.get(mode, mode)}', ylabel, C, top, line, NOTES.get(name)); unit = 'score' if key == 'score' else 'per 100 scans' if key == 'false' else '%'
            out += [dict(plates_are=scans['plates_are'], senders=mode, graph=name, plates=n, holes=holes, method=m, recordings=k+1, value=round(float(v[0][k]), 5), low_95=round(float(v[1][k]), 5), high_95=round(float(v[2][k]), 5), unit=unit) for m, v in C.items() for k in range(N)]
    f = folder/'all_numbers.csv'
    with open(f, 'w', newline='', encoding='utf-8') as h: c = csv.DictWriter(h, list(out[0])); c.writeheader(); c.writerows(out)
    return f


if __name__ == '__main__': print('written:', make(sys.argv[1], sys.argv[2]))
