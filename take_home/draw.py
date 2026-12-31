"""One picture per result: the map with the holes, how sure the AI is, and the next recording."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from adaptive_ai.score import find_defects
from reconstruction_ai.large.core import CFG, FREQ, KHZ, OPT
from reconstruction_ai.large.safeguard import FEWEST

INK, SOFT = '#191919', '#555555'; DEPTH = LinearSegmentedColormap.from_list('depth', ['#ffffff', '#fbdcc2', '#f0a06a', '#d2601f', '#8c2d04', '#431300']); UNSURE = LinearSegmentedColormap.from_list('unsure', ['#ffffff', '#ddd3ee', '#a78fd0', '#6b4aa5', '#2f1560']); PZT = np.asarray(OPT.sensors, float)


def holes(m):
    """Holes that the AI drew: [x mm, y mm, width mm, depth mm]"""
    return [[float(f['x']), float(f['y']), float(f['diameter']), float(f['depth'])] for f in find_defects(CFG, m['probability'].astype(float), m['depth'].astype(float))]


def picture(path, m, taken, used, following=None, title='', note='', true=(), replay=False):
    F = holes(m); g, A = plt.subplots(1, 2, figsize=(16, 8.4)); g.subplots_adjust(left=.05, right=.94, top=.80, bottom=.16, wspace=.22); loss = np.where(m['probability'] >= .5, m['depth'], 0); sure = np.sqrt(np.clip(m['variance'], 0, None))
    for ax, v, c, top, name, bar in ((A[0], loss, DEPTH, 2., 'Map of the AI', 'depth of the hole, mm'), (A[1], sure, UNSURE, max(.3, float(sure.max())), 'Where the AI is unsure', 'uncertainty, mm')):
        i = ax.imshow(v, origin='lower', extent=(0, 500, 0, 500), cmap=c, vmin=0, vmax=top, interpolation='nearest'); g.colorbar(i, ax=ax, fraction=.046, pad=.03).set_label(bar, fontsize=13); ax.set_title(name, fontsize=17, loc='left', color=INK); ax.set(xlim=(0, 500), ylim=(0, 500), aspect='equal', xlabel='x, mm (seen from the PZT side)', ylabel='y, mm'); ax.plot(*PZT.T, 'o', ms=9, mfc='white', mec=INK, mew=1.6, zorder=6)
        for k, (x, y) in enumerate(PZT): ax.text(x+(20 if x < 400 else -20), y+(20 if y < 400 else -20), f'P{k+1}', fontsize=12, ha='center', va='center')
        if following is not None: a, b = PZT[OPT.tx[following]], PZT[OPT.rx[following]]; ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color='#257de0', lw=3, shrinkA=7, shrinkB=7), zorder=5)
    for x, y, w, d in F: A[0].add_patch(plt.Circle((x, y), w/2+4, fill=False, ec=INK, lw=1.6)); A[0].annotate(f'{w:.0f} mm wide\n{d:.2f} mm deep', (x, y), (0, 30 if y < 400 else -48), textcoords='offset points', ha='center', fontsize=12, zorder=7, bbox=dict(fc='white', ec='none', alpha=.8, pad=1))
    for x, y, w, *_ in true: A[0].add_patch(plt.Circle((x, y), w/2, fill=False, ec='#257de0', lw=1.6, ls='--'))
    ok = used >= FEWEST; g.text(.06, .945, title, fontsize=21, fontweight='bold', va='center'); state = f'{used} good recordings of {taken} taken.  '+('' if ok else f'NOT ENOUGH RECORDINGS: don\'t trust this map before {FEWEST} good ones.'); g.text(.06, .895, state, fontsize=15, color=INK if ok else '#b3261e', va='center')
    nxt = '' if replay else 'No recording is left.' if following is None else f'Next recording: send P{OPT.tx[following]+1}, receive P{OPT.rx[following]+1}, {KHZ[FREQ[following]]} kHz (blue arrow)'; g.text(.06, .06, nxt, fontsize=16, fontweight='bold', va='center'); g.text(.06, .022, note, fontsize=12, color=SOFT, va='center'); g.savefig(path, dpi=110); plt.close(g); return F
