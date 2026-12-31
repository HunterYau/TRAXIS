"""Pictures of the Model B side project, in the style of TRAXIS-visuals. Only saved results are read, no training, no graphics card.  python -m model_b.pictures [tiny]"""
from . import safe  # noqa: F401, first: write protection
import sys

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import style
from .style import *  # noqa: F401,F403

B_, GRAY, PALE, PALE_B, BOX = '#e07b00', '#777777', '#eef3fa', '#fdf1e1', '#f4f3ef'; COLOR = dict(A=AI, B=B_); COUNTS = (10, 35, 70); RES = safe.RESULTS; TINY = False
read = lambda f: json.loads(Path(f).read_text())
def picture_colors(): return LinearSegmentedColormap.from_list('das', ['#ffffff', '#f3c9c5', '#d03b3b', '#5c1010'])
def curves(): return {s: read(RES/f'train_seed_{s}.json') for s in (0, 1)}
def steps_text(T): return f"{T[0]['steps']:,}"


def learning():
    T = curves(); g, X = plt.subplots(1, 2, figsize=(26, 12.5)); g.subplots_adjust(left=.075, right=.90, top=.80, bottom=.185, wspace=.38)
    for ax, get, title, unit in ((X[0], lambda p, k: p['loss'][k], 'Error while training (lower is better)', 'loss'), (X[1], lambda p, k: p['held'][k]['score'], 'Map score on 48 other plates (higher is better)', 'map score, 10, 35 and 70 recordings')):
        ends = {}
        for m in 'AB':
            for s in (0, 1): P = T[s]['curve']; x, y = [p['step'] for p in P], [get(p, f'{m}{s}') for p in P]; ax.plot(x, y, color=COLOR[m], lw=4, ls=('-', (0, (4, 2)))[s], marker='os'[s], ms=11, mec='white', mew=1.5, zorder=4); ends.setdefault(m, []).append(y[-1])
        ax.set_title(title, loc='left', fontweight='bold'); ax.set_xlabel('training steps'); ax.set_ylabel(unit); ax.grid(axis='y', color=FAINT, lw=1); ax.set_xlim(0, None); ax.xaxis.set_major_formatter(lambda v, _: f'{v:,.0f}'); lo, hi = ax.get_ylim(); at = {m: float(np.mean(v)) for m, v in ends.items()}; gap = .07*(hi-lo); mid = sum(at.values())/2; up = max(at, key=at.get)
        if abs(at['A']-at['B']) < gap: at = {m: mid+(gap/2 if m == up else -gap/2) for m in at}
        for m in at: ax.annotate(f'Model {m}', (1.02, at[m]), xycoords=('axes fraction', 'data'), color=COLOR[m], fontsize=26, fontweight='bold', va='center')
    g.text(.075, .855, 'solid line: seed 0,  dashed line: seed 1', fontsize=24, color=SOFT); head(g, 'Learning curves: A and B learned from exactly the same examples', f'{steps_text(T)} steps each, fresh start  |  full real-life effects, small differences between the plates'); save(g, '01_learning_curves')


def against():
    z = read(RES/'verdict_checking.json'); T, v = z['tables'], z['main_number']; g, X = plt.subplots(1, 3, figsize=(27, 13), gridspec_kw=dict(width_ratios=(1, 1, .95))); g.subplots_adjust(left=.065, right=.975, top=.79, bottom=.20, wspace=.33); x = np.arange(3)
    for ax, key, title, unit in ((X[0], 'map_score', 'Map score', 'map score (1 = perfect)'), (X[1], 'found', 'Holes found', 'holes found, %')):
        y = [T['main AI'][f'all small, {n}'][key] for n in COUNTS]; ax.plot(x, y, color=GRAY, lw=3, ls=(0, (2, 1.5)), marker='D', ms=11, mec='white', zorder=3, label='main AI (much more training)')
        for m in 'AB':
            y = [T[m][f'all small, {n}'][key] for n in COUNTS]; ax.plot(x, y, color=COLOR[m], lw=4.5, marker='oP'[m == 'B'], ms=17, mec='white', mew=2, zorder=5, label=f'Model {m}, mean of 2 seeds'); [ax.plot(x+(-.07 if m == 'A' else .07), [T[f'{m}{s}'][f'all small, {n}'][key] for n in COUNTS], ls='', marker='_', ms=20, mew=3.5, color=COLOR[m], alpha=.75, zorder=4) for s in (0, 1)]
        ax.set_xticks(x, COUNTS); ax.set_xlim(-.3, 2.3); ax.set_ylim(0, 1.0 if key == 'map_score' else 104); ax.set_xlabel('number of recordings'); ax.set_ylabel(unit); ax.set_title(title, loc='left', fontweight='bold'); ax.grid(axis='y', color=FAINT, lw=1)
    ax = X[2]; rows = [('none', z['other_conditions']['no extra difference']), ('small\n(main number)', v), ('medium', z['other_conditions']['all medium'])]; ax.axvline(0, color=INK, lw=2)
    for i, (n, d) in enumerate(rows): c = INK if i == 1 else GRAY; ax.plot([d['low'], d['high']], [i, i], color=c, lw=6, solid_capstyle='round'); ax.plot(d['B_minus_A'], i, 'o', ms=20, color=c, mec='white', mew=2, zorder=5); ax.text(d['B_minus_A'], i-.17, f"{d['B_minus_A']:+.3f}", ha='center', va='bottom', fontsize=25, fontweight='bold', color=c)
    w = 1.35*max(abs(q) for _, d in rows for q in (d['low'], d['high'])); ax.set(xlim=(-w, w), ylim=(2.75, -.6)); ax.set_yticks(range(3), [n for n, _ in rows]); ax.tick_params(axis='y', length=0); ax.set_xlabel('map score, B minus A'); ax.set_title('Difference, 95% range', loc='left', fontweight='bold'); ax.locator_params(axis='x', nbins=5); ax.text(.02, .02, '← A better', transform=ax.transAxes, va='bottom', fontsize=22, color=AI); ax.text(.98, .02, 'B better →', transform=ax.transAxes, va='bottom', ha='right', fontsize=22, color=B_)
    h, l = X[0].get_legend_handles_labels(); g.legend(h[1:]+h[:1], l[1:]+l[:1], loc='upper left', bbox_to_anchor=(.055, .905), ncol=3, frameon=False, fontsize=25); g.text(.065, .075, f"By the rule fixed before: {v['verdict']}." + (' Right: average over 10, 35 and 70 recordings; differences between the plates none, small, medium.'), fontsize=23, color=INK)
    head(g, 'Model A against Model B on the 105 checking plates', 'left and middle: small differences between the plates  |  short lines: the two seeds'); save(g, '02_A_against_B')


def maps(tag, name, title):
    I = read(RES/'examples.json'); z = np.load(RES/'examples.npz'); e = I[tag]; T = e['holes']; g = plt.figure(figsize=(28, 9.9)); b = next(k for k in ('B0', 'B1') if f'{tag}_das_{k}' in z.files); lost = lambda k: np.where(z[f'{tag}_{k}_probability'] >= .02, z[f'{tag}_{k}_loss'], 0); w = .196; low = .25; left = [.045+i*.226 for i in range(4)]
    items = (('DAS picture', None, 'what goes into B'), ('Model A', lost('A0'), 'A0'), ('Model B', lost('B0'), 'B0'), ('True hole' if len(T) == 1 else 'True holes', true_map(T), None))
    for x, (t, m, k) in zip(left, items):
        ax = g.add_axes([x, low, w, w*28/9.9])
        if m is None: q = z[f'{tag}_das_{b}'][0]; im0 = ax.imshow(q, origin='lower', extent=(0, 500, 0, 500), cmap=picture_colors(), vmin=0, vmax=max(1e-6, float(q.max())), interpolation='nearest', zorder=1); sub = 'light to dark: stronger echo'
        else: im = show(ax, m); sub = f"map score {e['scores'][k]:.2f}, {sum(e['found'][k])} of {len(T)} found" if k else ', '.join(f'{d[2]:.0f} mm wide, {d[3]:g} mm deep' for d in T) if len(T) == 1 else '\n'.join(f'{d[2]:.0f} mm, {d[3]:g} mm deep' for d in T)
        if t[:4] != 'True': circles(ax, T, ls=(0, (3, 2)))
        plate(ax, labels=x == left[0], ticks=x == left[0]); ax.set_title(t, fontweight='bold', color=COLOR.get(t[-1], INK) if t.startswith('Model') else INK, pad=14); ax.text(250, -30 if x != left[0] else -100, sub, ha='center', va='top', fontsize=22, color=SOFT, linespacing=1.15)
    c = g.add_axes([.945, low, .012, w*28/9.9]); g.colorbar(im, cax=c).set_label('depth of the hole, mm'); head(g, title, 'small differences between the plates, seed 0  |  dashed: true hole'); save(g, name)


# ---------------------------------------------------------------- diagrams
def canvas(w, h): g = plt.figure(figsize=(w, h)); ax = g.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, w), ylim=(0, h)); ax.axis('off'); return g, ax


def box(ax, x, y, w, h, title, text='', fc=PALE, ec=AI, size=28, small=23, top=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.18', fc=fc, ec=ec, lw=2.6, zorder=1)); a, n = size*1.2/72*(title.count('\n')+1), text.count('\n')+1; b = n*small*1.24/72; t = y+h-.25 if top else y+h/2+(a+.12+b)/2
    ax.text(x+w/2, t, title, fontsize=size, fontweight='bold', ha='center', va='top', zorder=3, linespacing=1.1); ax.text(x+w/2, t-a-.12, text, fontsize=small, ha='center', va='top', color='#333333', zorder=3, linespacing=1.22)


def arrow(ax, a, b, color=INK, bend=0, lw=5): ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=32, lw=lw, color=color, connectionstyle=f'arc3,rad={bend}', zorder=2, shrinkA=0, shrinkB=0))
def small_map(g, W, H, x, y, s, m, cmap=DEPTH, top=DEEPEST): a = g.add_axes([x/W, y/H, s/W, s/H], zorder=5); show(a, m, cmap, top); plate(a, ticks=False, labels=False, size=6); a.set_xticks([]); a.set_yticks([])
def million(k): T = curves()[0]['weights']; return f'{T[k]/1e6:.2f} million weights'


def diagram_a():
    z = np.load(RES/'examples.npz'); W, H = 26, 13.6; g, ax = canvas(W, H)
    box(ax, .6, 7.6, 4.7, 3.3, 'Signals', 'recording, and what is left\nafter subtracting the\nhealthy plate', BOX, SOFT); box(ax, .6, 2.6, 4.7, 3.3, 'Arrival times', 'when would an echo from\neach of 64 × 64 places\narrive?', BOX, SOFT)
    box(ax, 7.0, 8.0, 5.0, 2.9, 'Listen', 'turns each recording\ninto 256 numbers'); box(ax, 7.0, 2.4, 5.0, 3.7, 'Look up', 'reads each recording at its\narrival times, with filters\nthe AI learned itself'); box(ax, 13.8, 7.8, 5.0, 3.3, 'Combine', '16 × 16 places ask:\nwhich recordings matter\nfor me? (attention)'); box(ax, 20.5, 2.3, 4.9, 8.8, 'Draw', '16 → 32 → 64 → 128\npixels', top=True); small_map(g, W, H, 21.2, 3.2, 3.5, np.where(z['typical_A0_probability'] >= .02, z['typical_A0_loss'], 0))
    arrow(ax, (5.4, 9.3), (6.9, 9.4)); arrow(ax, (5.4, 4.2), (6.9, 4.2)); arrow(ax, (9.5, 7.9), (9.5, 6.2)); arrow(ax, (12.1, 9.4), (13.7, 9.4)); arrow(ax, (18.9, 9.4), (20.4, 9.4)); arrow(ax, (12.1, 4.2), (20.4, 4.2)); ax.text(16.2, 4.45, 'a learned picture of the plate,\nadded at every size', fontsize=23, ha='center', va='bottom', color=SOFT); ax.text(16.2, 3.6, million('A0'), fontsize=27, ha='center', va='top', color=AI, fontweight='bold')
    head(g, 'Model A: learns by itself what to read at the arrival times', 'same design as the main AI, fresh start'); save(g, '05_model_A')


def diagram_b():
    z = np.load(RES/'examples.npz'); W, H = 28, 14.2; g, ax = canvas(W, H); K = next(k for k in ('B0', 'B1') if f'typical_das_{k}' in z.files); q = z[f'typical_das_{K}']; more = len(q) > 3
    box(ax, .6, 7.7, 5.0, 4.6, 'DAS picture', 'fixed calculation', '#fbe9e8', DAS, top=True); small_map(g, W, H, 1.75, 8.0, 2.75, q[0], picture_colors(), float(q[0].max())); box(ax, .6, 2.0, 5.0, 2.9, 'Signals', 'recording, and what is left\nafter subtracting', BOX, SOFT); arrow(ax, (3.1, 5.0), (3.1, 7.6)); ax.text(3.3, 6.3, f"{len(q)} pictures in:\n"+('sum, strength, coverage,\n5 frequencies' if more else 'sum, strength, coverage'), fontsize=20, va='center', color=SOFT, linespacing=1.15)
    kw = dict(fc=PALE_B, ec=B_); E = [(8.0, 9.6, '64 × 64'), (9.1, 7.0, '32 × 32'), (10.2, 4.4, '16 × 16')]; D = [(20.6, 9.6, '64 × 64'), (19.5, 7.0, '32 × 32')]
    for i, (x, y, t) in enumerate(E): box(ax, x, y, 4.2, 1.8, t, '2 ResNet blocks', **kw)
    for i, (x, y, t) in enumerate(D): box(ax, x, y, 4.2, 1.8, t, 'join and refine', **kw)
    box(ax, 15.6, 3.8, 4.4, 3.0, 'Combine', 'places ask recordings\n(attention)', **kw); box(ax, 9.3, 1.55, 5.1, 1.75, 'Listen', 'each recording: 192 numbers', **kw); arrow(ax, (5.7, 10.5), (7.9, 10.5)); arrow(ax, (10.6, 9.5), (10.9, 8.9)); arrow(ax, (11.7, 6.9), (12.0, 6.3)); arrow(ax, (14.5, 5.3), (15.5, 5.3)); arrow(ax, (5.7, 2.5), (9.2, 2.45)); arrow(ax, (14.5, 2.45), (16.7, 3.7)); arrow(ax, (20.1, 5.7), (21.3, 6.9)); arrow(ax, (22.0, 8.9), (22.3, 9.5))
    for a, b in (((12.3, 10.5), (20.5, 10.5)), ((13.4, 7.9), (19.4, 7.9))): arrow(ax, a, b, SOFT, lw=3)
    ax.text(16.4, 10.62, 'shortcuts keep the places sharp', fontsize=22, ha='center', va='bottom', color=SOFT); arrow(ax, (24.9, 10.5), (25.6, 9.0)); small_map(g, W, H, 24.3, 5.5, 3.3, np.where(z['typical_B0_probability'] >= .02, z['typical_B0_loss'], 0)); ax.text(25.95, 5.3, 'map, 128 × 128', fontsize=23, ha='center', va='top'); ax.text(23.0, 2.6, million('B0'), fontsize=27, ha='center', va='center', color='#a85c00', fontweight='bold')
    head(g, 'Model B: starts from the DAS picture (U-Net with a ResNet encoder)', 'fresh start, about the same number of weights as Model A'); save(g, '06_model_B')


def main():
    global RES, TINY
    if 'tiny' in sys.argv[1:]: TINY = True; RES = RES/'tiny'; style.OUT = safe.PICTURES/'tiny'; style.OUT.mkdir(exist_ok=True)
    learning(); against(); maps('typical', '03_typical_plate', 'A typical checking plate, 35 recordings'); maps('P06', '04_plate_P06', 'Plate P06 with two holes, 35 recordings'); diagram_a(); diagram_b(); print('PICTURES FINISHED', flush=True)


if __name__ == '__main__': main()
