"""Copy of the style of TRAXIS-visuals, with one new color for each RL version. Shared style of all pictures: colors, text sizes, plate drawing, saving. Sizes are inches as printed; the smallest text is 20 points."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import safe

DATA, OUT = safe.COPIES/'pictures', safe.PICTURES
INK, SOFT, FAINT = '#191919', '#555555', '#d9d7d0'
ADAPTIVE, RANDOM = 'existing adaptive AI', 'random'
METHODS = {ADAPTIVE: ('adaptive AI', '#257de0', '-', 'D'), 'planned pattern': ('my pattern', '#8a6d00', (0, (4, 1, 1, 1, 1, 1)), 'P'), 'new fixed list': ('new fixed list', '#00b894', (0, (6, 2)), 's'), 'old fixed list': ('old fixed list', '#b0489e', (0, (3, 1.5)), 'v'), 'uncertainty rule': ('uncertainty rule', '#f47230', (0, (6, 2, 1, 2)), '^'), RANDOM: ('random', '#666666', (0, (1, 1.2)), 'o')}
METHODS.update(a=('RL from zero', '#f2b600', '-', 'X'), b=('RL from our adaptive AI', '#000000', '-', 'o')); METHODS[ADAPTIVE] = ('our adaptive AI', *METHODS[ADAPTIVE][1:])
AI, DAS = '#12386b', '#d03b3b'          # map-drawing AI, and delay-and-sum without AI
DEPTH = LinearSegmentedColormap.from_list('depth', ['#ffffff', '#fbdcc2', '#f0a06a', '#d2601f', '#8c2d04', '#431300']); UNSURE = LinearSegmentedColormap.from_list('unsure', ['#ffffff', '#ddd3ee', '#a78fd0', '#6b4aa5', '#2f1560']); SHARE = LinearSegmentedColormap.from_list('share', ['#eef3fa', '#a9c3e4', '#5c87bd', '#2a5590', '#12386b']); HOLE = '#8c2d04'
PZT = np.array([[40, 40], [250, 40], [460, 40], [460, 250], [460, 460], [250, 460], [40, 460], [40, 250]], float); DEEPEST = 2.; NAMES = ['P02', 'P03', 'P04', 'P05', 'P06']
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 24, 'axes.titlesize': 26, 'axes.labelsize': 24, 'xtick.labelsize': 22, 'ytick.labelsize': 22, 'legend.fontsize': 22, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8a8a8a', 'axes.linewidth': 1.4, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': SOFT, 'ytick.color': SOFT, 'pdf.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.titlepad': 14})


def info(): return json.loads((DATA/'info.json').read_text())
def head(g, title, foot, top=None):
    """Title at the top left, SIMULATED note at the bottom left; both outside the plots."""
    h = g.get_figheight(); g.text(.02, 1-.25/h, title, fontsize=36, fontweight='bold', va='top'); g.text(.02, .22/h, 'SIMULATED', fontsize=20, fontweight='bold', color=INK, va='bottom'); g.text(.02+1.72/g.get_figwidth(), .22/h, '|  '+foot, fontsize=20, color=SOFT, va='bottom')


def save(g, name, png=True):
    OUT.mkdir(exist_ok=True); g.savefig(OUT/f'{name}.pdf', dpi=300); g.savefig(OUT/f'{name}.png', dpi=300); plt.close(g); print(name, flush=True)


def plate(ax, numbers=False, ticks=True, labels=True, size=9):
    """Plate seen from the PZT side, axes in mm."""
    ax.set(xlim=(0, 500), ylim=(0, 500), aspect='equal'); ax.set_xticks([0, 250, 500]); ax.set_yticks([0, 250, 500]); [s.set_visible(True) for s in ax.spines.values()]
    ax.plot(*PZT.T, 'o', ms=size, mfc='#ffffff', mec=INK, mew=1.8, zorder=6)
    if numbers:
        for k, (x, y) in enumerate(PZT): ax.text(x+(26 if x < 400 else -26), y+(26 if y < 400 else -26), f'P{k+1}', fontsize=20, ha='center', va='center', color=INK, zorder=6)
    if not ticks: ax.set_xticklabels([]); ax.set_yticklabels([])
    if labels: ax.set_xlabel('x, mm'); ax.set_ylabel('y, mm')


def circles(ax, holes, **k):
    for x, y, w, *_ in holes: ax.add_patch(plt.Circle((x, y), w/2, fill=False, **{'ec': INK, 'lw': 2, 'zorder': 5, **k}))


def true_map(holes, n=500):
    a = (np.arange(n)+.5)*500/n; X, Y = np.meshgrid(a, a); m = np.zeros((n, n))
    for x, y, w, d in holes: m[np.hypot(X-x, Y-y) <= w/2] = d
    return m


def show(ax, m, cmap=DEPTH, top=DEEPEST): return ax.imshow(m, origin='lower', extent=(0, 500, 0, 500), cmap=cmap, vmin=0, vmax=top, interpolation='nearest', zorder=1)


def boot(values, weights=None, n=4000, seed=1):
    """95% interval from drawing whole plates again. values [plates, ...], weights [plates, ...] -> mean, low, high of the weighted mean."""
    v = np.asarray(values, float); w = np.ones_like(v) if weights is None else np.asarray(weights, float); r = np.random.default_rng(seed); k = r.multinomial(len(v), np.full(len(v), 1/len(v)), n).astype(float); s = lambda z: np.tensordot(k, z, 1); q = s(v*w)/np.maximum(s(w), 1e-12); return (v*w).sum(0)/w.sum(0), np.percentile(q, 2.5, 0), np.percentile(q, 97.5, 0)


NOTE = 'full real-life effects, small differences between the plates'
