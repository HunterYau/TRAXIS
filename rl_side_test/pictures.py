"""The seven pictures of the RL side test. No training, no graphics card; only saved results are read.  python -m rl_side_test.pictures [name]"""
from . import safe  # noqa: F401, first: write protection
import subprocess
import sys

import matplotlib.patheffects as pe

from .style import *  # noqa: F401,F403

RES = safe.RESULTS; X = np.arange(1, 31); PATTERN = 'planned pattern'; LIST = 'old fixed list'; SHOWN = ('a', 'b', ADAPTIVE, PATTERN, LIST, RANDOM); SEEDS = dict(a=('rl_a_0',), b=('rl_b_0', 'rl_b_1')); KHZ = (100, 150, 200, 250, 300); OLD_MAPS = 2261781
read = lambda f: json.loads(Path(f).read_text())


def rows():
    R = [r for f in ('adaptive_and_lists_scans', 'pattern_scans') for z in [read(safe.COPIES/f'results/{f}.json')] for r in (z['rows'] if isinstance(z, dict) else z) if r['condition'] == 'all small' and r['senders'] == 'all' and r['method'] in SHOWN]
    for v, names in SEEDS.items():
        for n in names: R += [dict(r, method=m) for d in range(5) for r in read(RES/f'scans/{n}-{d}.json') for m in (v, n)]
    return R


class Data:
    def __init__(self):
        self.c = read(RES/'comparison.json'); R = rows(); self.rows = R; self.ids = sorted({r['plate'] for r in R}); at = {p: i for i, p in enumerate(self.ids)}; self.score, self.found, self.holes = {}, {}, np.zeros(52)
        for m in {r['method'] for r in R}:
            S, F, n = np.zeros((52, 30)), np.zeros((52, 30)), np.zeros(52)
            for r in R:
                if r['method'] == m: i = at[r['plate']]; n[i] += 1; S[i] += r['score'][:30]; F[i] += [np.mean([e is not None for e in s['each']]) for s in r['steps'][:30]]; self.holes[i] = len(r['defects'])
            self.score[m], self.found[m] = S/n[:, None], 100*F/n[:, None]
        T = {n: read(RES/f'{n}.json') if (RES/f'{n}.json').exists() else read(RES/f'{n}.live.json') for v in SEEDS.values() for n in v}; self.train = T; n = [t['curve'][-1]['maps'] for t in T.values()]; self.amount = f'{min(n):,}' if min(n) == max(n) else f'{min(n):,} to {max(n):,}'; self.share = round(100*min(n)/OLD_MAPS); up = [METHODS[v][0] for v in 'ab' if self.c['curve'][v]['still_improving']]
        self.training = f'RL training: {self.amount} map calculations per run ({self.share}% of our adaptive AI)'; self.more = f"Still improving at the end: {' and '.join(up)}. Longer training could change the result." if up else 'RL was no longer clearly improving when the training ended.'


def heading(g, title, *lines):
    """Title above; below: SIMULATED and the caption lines."""
    h = g.get_figheight(); g.text(.02, 1-.25/h, title, fontsize=33, fontweight='bold', va='top')
    for i, t in enumerate(reversed(lines)): g.text(.02, (.2+.37*i)/h, t, fontsize=20, color=SOFT, va='bottom')
    g.text(.98, 1-.32/h, 'SIMULATED', fontsize=22, fontweight='bold', va='top', ha='right')


def line(ax, m, y, lw=4.5, ms=12, every=5, z=5):
    n, c, s, k = METHODS[m]; edge = [pe.Stroke(linewidth=lw+2, foreground='#5c4600'), pe.Normal()] if m == 'a' else None; return ax.plot(X, y, color=c, ls=s, lw=lw, marker=k, ms=ms, mec='white' if m != 'a' else '#5c4600', mew=1.2, markevery=[0, *range(every-1, 30, every)], zorder=z, label=n, path_effects=edge, clip_on=False)[0]


def axes30(ax): ax.set_xlim(1, 30); ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.grid(axis='y', color='#e6e4de', lw=1.2); ax.set_axisbelow(True); ax.set_xlabel('number of recordings')


def curves(D, what, name, title, label, ylim, ticks, foot):
    g, ax = plt.subplots(figsize=(20, 14.5)); g.subplots_adjust(left=.085, right=.975, top=.80, bottom=.185); V = D.score if what == 'score' else D.found; W = None if what == 'score' else np.repeat(D.holes[:, None], 30, 1)
    for i, m in enumerate(reversed(SHOWN)): v, lo, hi = boot(V[m], W); ax.fill_between(X, lo, hi, color=METHODS[m][1], alpha=.13, lw=0, zorder=2); line(ax, m, v, z=4+i)
    axes30(ax); ax.set(ylim=ylim, ylabel=label); ax.set_yticks(ticks); h, l = ax.get_legend_handles_labels(); g.legend(h[::-1], l[::-1], loc='upper left', bbox_to_anchor=(.075, .925), ncol=3, frameon=False, fontsize=24, handlelength=3.2, columnspacing=2.2); heading(g, title, *foot); save(g, name)


def main_graph(D): curves(D, 'score', '1_main_graph', 'RL against our adaptive AI: map score', 'map score (1 = perfect map)', (0, 1), [0, .2, .4, .6, .8, 1], (f'52 checking plates, 5 scans each, small differences between the plates. Bands: 95% range.', D.training+'.', D.more))
def holes(D): curves(D, 'found', '2_holes_found', 'RL against our adaptive AI: holes found', 'holes found, %', (0, 100), [0, 20, 40, 60, 80, 100], ('52 checking plates with 64 holes, 5 scans each, small differences. Bands: 95% range.', D.training+'.'))


def lead(D):
    g, ax = plt.subplots(2, 1, figsize=(20, 17), sharex=True, sharey=True); g.subplots_adjust(left=.10, right=.975, top=.87, bottom=.15, hspace=.24); top = 0
    for a, v in zip(ax, 'ab'):
        d, lo, hi = boot(D.score[v]-D.score[ADAPTIVE]); top = max(top, np.abs([lo, hi]).max()); a.fill_between(X, lo, hi, color='#bdbdbd', alpha=.45, lw=0, zorder=2); up, down = lo > 0, hi < 0
        for ok, c in ((up, METHODS[v][1]), (down, METHODS[ADAPTIVE][1])):
            for i in np.flatnonzero(ok): q = np.clip([X[i]-.5, X[i], X[i]+.5], 1, 30); a.fill_between(q, np.interp(q, X, lo), np.interp(q, X, hi), color=c, alpha=.5, lw=0, zorder=3)
        line(a, v, d); a.axhline(0, color=INK, lw=3, zorder=4); z = D.c['lead'][v]['all plates']; a.set_title(f"{METHODS[v][0]}: average {z['difference']:+.3f} (95% range {z['low']:+.3f} to {z['high']:+.3f}), {D.c['verdict'][v]}", fontsize=25, loc='left', fontweight='bold'); axes30(a); a.set_ylabel('map score,\nRL minus our adaptive AI'); print(v, 'RL proven better at', X[up].tolist(), 'worse at', X[down].tolist())
    ax[0].set_xlabel(''); top = np.ceil(top*20+.3)/20; ax[0].set_ylim(-top, top); [a.text(29.8, s*top*.93, t, ha='right', va='center', fontsize=22, color=SOFT) for a in ax for s, t in ((1, 'RL better'), (-1, 'our adaptive AI better'))]
    heading(g, 'Lead of RL over our adaptive AI', 'Bands: 95% range, plate by plate. Blue: our adaptive AI proven better. Gold or black: RL proven better. Gray: not proven.', 'The 52 checking plates helped to choose our adaptive AI, which gives it a small advantage.', D.training+'.'); save(g, '3_lead')


def learning(D):
    g, ax = plt.subplots(figsize=(20, 14)); g.subplots_adjust(left=.095, right=.975, top=.80, bottom=.195); lows = []
    for v in 'ab':
        for i, n in enumerate(SEEDS[v]):
            C = D.train[n]['curve']; x, y = [c['maps']/1e3 for c in C], [c['score'] for c in C]; lows += y; _, c, _, k = METHODS[v]; k = k if i == 0 else 's'; ax.plot(x, y, color=c, lw=4.5, ls='-' if i == 0 else (0, (5, 2)), marker=k, ms=12, mec='white' if v == 'b' else '#5c4600', mew=1.2, path_effects=[pe.Stroke(linewidth=6.5, foreground='#5c4600'), pe.Normal()] if v == 'a' else None, label=METHODS[v][0]+(f', seed {i}' if len(SEEDS[v]) > 1 else ''), zorder=5); j = int(np.argmax(y)); ax.plot(x[j], y[j], 'o', ms=30, mfc='none', mec=c if v == 'b' else '#5c4600', mew=3, zorder=6)
    ours = float(np.mean([read(RES/f'{n}.json')['curve'][0]['score'] for n in SEEDS['b']])) if not (RES/'aside_ours.json').exists() else read(RES/'aside_ours.json')['score']; ax.axhline(ours, color=METHODS[ADAPTIVE][1], lw=4.5, label=f'our adaptive AI ({ours:.3f})', zorder=3); lo, hi = min(*lows, ours), max(*lows, ours); ax.set(xlabel='map calculations used for RL training, thousands', ylabel='average map score over 30 recordings', xlim=(-8, None), ylim=(lo-.06*(hi-lo)-.005, hi+.08*(hi-lo)+.005)); ax.grid(axis='y', color='#e6e4de', lw=1.2); ax.set_axisbelow(True); g.legend(loc='upper left', bbox_to_anchor=(.08, .925), ncol=2, frameon=False, fontsize=24, handlelength=3.2)
    heading(g, 'Learning curve of RL', 'Score on 48 training plates that were set aside, 2 scans each. Rings: the version that was kept.', D.training+'.', D.more); save(g, '4_learning_curve')


def bars(D):
    M = D.c['methods']; order = sorted(SHOWN, key=lambda m: -M[m]['all plates']['average_score']); y = np.arange(len(order))[::-1]; g, ax = plt.subplots(1, 2, figsize=(20, 12.5), sharey=True); g.subplots_adjust(left=.235, right=.965, top=.81, bottom=.19, wspace=.10); num = lambda v: 31 if isinstance(v, str) else v
    for a, k, t in ((ax[0], 'average_score', 'average map score\nover 30 recordings'), (ax[1], 'recordings_goal_1', 'recordings needed for goal 1\n(fewer is better)')):
        for q, m in zip(y, order):
            v = M[m]['all plates'][k]; a.barh(q, num(v), .62, color=METHODS[m][1], zorder=2); s = [num(M[n]['all plates'][k]) for n in SEEDS.get(m, ())]; far = max([num(v), *s])
            if len(s) > 1: a.plot([min(s), max(s)], [q, q], color='#ffffff', lw=9, zorder=3, solid_capstyle='butt'); a.plot([min(s), max(s)], [q, q], color='#d03b3b', lw=5, zorder=4, solid_capstyle='butt'); a.plot(s, [q]*len(s), '|', color='#d03b3b', ms=30, mew=5, zorder=5)
            a.text(far+(.015 if k == 'average_score' else .5), q, f'{v:.3f}' if k == 'average_score' else str(v), va='center', fontsize=25, fontweight='bold')
        a.set_title(t, fontsize=26, loc='left'); a.set_yticks(y, [METHODS[m][0].replace('RL from our adaptive AI', 'RL from our\nadaptive AI') for m in order], fontsize=25, color=INK); a.tick_params(axis='y', length=0); a.grid(axis='x', color='#e6e4de', lw=1.2); a.set_axisbelow(True)
    ax[0].set_xlim(0, 1); ax[1].set_xlim(0, max(num(M[m]['all plates']['recordings_goal_1']) for m in order)*1.18); heading(g, 'RL and the other ways of choosing', 'Goal 1: 80% of the plates have all holes found and no false hole. Red line: range between the two seeds.', 'RL from zero had only one seed because of the time limit, so it has no range.', '52 checking plates, 5 scans each, small differences. '+D.training+'.'); save(g, '5_bars')


# ---------------------------------------------------------------- 6: side by side on P05
I = info(); TRUE = I['true']['P05']; WHO = (('b', 'rl_b_0'), (ADAPTIVE, 'ours'), ('a', 'rl_a_0')); AT = (1, 3, 5, 10, 20, 30)
way = lambda o: (PZT[I['tx'][o]], PZT[I['rx'][o]]); name_of = lambda o: f"P{I['tx'][o]+1} to P{I['rx'][o]+1}, {KHZ[I['f'][o]]} kHz"


def panel(ax, z, m, n, lw=1., size=9):
    c = METHODS[m][1]; edge = [pe.Stroke(linewidth=5*lw+2.5, foreground='#5c4600'), pe.Normal()] if m == 'a' else None; im = show(ax, z['loss'][n-1]); [ax.plot(*zip(*way(o)), color=c, lw=1.4*lw, alpha=.5 if m != 'a' else .85, zorder=3) for o in z['path'][:n-1]]; ax.plot(*zip(*way(z['path'][n-1])), color=c, lw=5*lw, zorder=4, solid_capstyle='round', path_effects=edge); circles(ax, TRUE, ls=(0, (3, 2)), lw=2.2*lw); plate(ax, ticks=False, labels=False, size=size); return im


def state(z, n): f = int(z['false'][n-1]); return f"score {z['score'][n-1]:.2f}", f"{int(z['found'][n-1])} of 2 holes"+(f', {f} false' if f else '')
def runs(): return {m: {k: v for k, v in np.load(RES/f'p05_{f}.npz').items()} for m, f in WHO}


def side(D):
    R = runs(); g = plt.figure(figsize=(23, 17)); G = g.add_gridspec(3, 6, left=.10, right=.915, top=.875, bottom=.165, hspace=.36, wspace=.06)
    for i, (m, _) in enumerate(WHO):
        for j, n in enumerate(AT):
            ax = g.add_subplot(G[i, j]); im = panel(ax, R[m], m, n)
            if i == 0: ax.set_title(f"{n} recording{'s' if n > 1 else ''}", fontsize=25, fontweight='bold', pad=12)
            ax.text(250, -22, '\n'.join(state(R[m], n)), ha='center', va='top', fontsize=20.5, linespacing=1.15); ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.annotate(METHODS[m][0].replace('RL from our adaptive AI', 'RL from\nour adaptive\nAI').replace('our adaptive AI', 'our\nadaptive\nAI').replace('RL from zero', 'RL from\nzero'), (-.36, .5), xycoords='axes fraction', ha='center', va='center', fontsize=25, fontweight='bold')
    c = g.colorbar(im, cax=g.add_axes([.932, .36, .013, .34]), ticks=[0, 1, 2]); c.set_label('depth, mm', fontsize=24); c.outline.set_visible(False)
    heading(g, 'The same plate, three ways of choosing: plate P05', 'One typical scan (draw 4), chosen by a rule before RL existed. RL from our adaptive AI: seed 0. Plate 500 × 500 mm, seen from the PZT side.', 'Thick line: newest recording. Thin lines: earlier recordings. Dashed circles: true holes, 30 and 40 mm wide.', D.training+'. Small differences.'); save(g, '6_side_by_side')


def frame(q):
    n, foot = q; plt.rcParams.update({'xtick.labelsize': 20, 'ytick.labelsize': 20}); R = runs(); g = plt.figure(figsize=(19.2, 10.8), dpi=100); g.text(.02, .975, 'Plate P05: RL and our adaptive AI', fontsize=34, fontweight='bold', va='top'); g.text(.98, .972, f"{n} recording{'s' if n > 1 else ''}", fontsize=34, fontweight='bold', va='top', ha='right')
    for i, (m, _) in enumerate(WHO):
        x = .02+.302*i; ax = g.add_axes([x, .175, .285, .285*1920/1080]); im = panel(ax, R[m], m, n, 1.2, 11); ax.set_xticks([]); ax.set_yticks([]); s = state(R[m], n); g.text(x, .84, METHODS[m][0], fontsize=28, fontweight='bold'); g.text(x, .79, name_of(R[m]['path'][n-1]), fontsize=22, color=SOFT); g.text(x, .745, f'{s[0]}, {s[1]}', fontsize=22)
        ax.plot([0, 1], [1.004, 1.004], transform=ax.transAxes, color=METHODS[m][1], lw=9, clip_on=False, solid_capstyle='butt')
    c = g.colorbar(im, cax=g.add_axes([.935, .25, .013, .36]), ticks=[0, 1, 2]); c.outline.set_visible(False); c.ax.set_title('depth,\nmm', fontsize=21, pad=12); g.text(.02, .10, 'SIMULATED', fontsize=21, fontweight='bold'); g.text(.125, .10, 'Thick line: newest recording. Dashed circles: true holes. Seen from the PZT side.', fontsize=21, color=SOFT); g.text(.02, .045, foot, fontsize=21, color=SOFT); g.canvas.draw(); out = np.asarray(g.canvas.buffer_rgba())[..., :3].copy(); plt.close(g); return out


def film(D):
    import imageio_ffmpeg
    from PIL import Image
    F = [frame((n, D.training+'. RL from our adaptive AI: seed 0.')) for n in range(1, 31)]
    f = str(OUT/'6_side_by_side'); long = lambda n: 1.2 if n <= 3 else 4. if n == 30 else .8; fps = 10; q = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-r', '30', '-movflags', '+faststart', f+'.mp4'], stdin=subprocess.PIPE)
    for n, a in enumerate(F, 1): [q.stdin.write(a.tobytes()) for _ in range(round(long(n)*fps))]
    q.stdin.close(); assert q.wait() == 0; S = [Image.fromarray(a).resize((1280, 720), Image.LANCZOS) for a in F]; P = S[-1].quantize(200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE); S = [s.quantize(palette=P, dither=Image.Dither.NONE) for s in S]; S[0].save(f+'.gif', save_all=True, append_images=S[1:], duration=[int(1000*long(n)) for n in range(1, 31)], loop=0, optimize=False); [Image.fromarray(F[n-1]).save(safe.TMP/f'film_{n}.png') for n in (1, 10, 30)]; print('film', flush=True)


def choices(D):
    pairs = [(a, b) for a in range(8) for b in range(a+1, 8)]; no = {p: i for i, p in enumerate(pairs)}; C = {m: np.zeros((28, 5)) for m in SHOWN}; n = dict.fromkeys(SHOWN, 0)
    for r in D.rows:
        if r['method'] in C:
            n[r['method']] += 1
            for o in r['recordings'][:10]: C[r['method']][no[tuple(sorted((I['tx'][o], I['rx'][o])))], I['f'][o]] += 1
    C = {m: c/n[m] for m, c in C.items()}; top = 1.2; ramp = LinearSegmentedColormap.from_list('b', ['#dfe3ea', '#8fa3c0', '#3f5f8f', '#0b2347']); g = plt.figure(figsize=(23, 16)); W = .148; H = W*23/16
    for i, m in enumerate(SHOWN):
        x = .02+.162*i; v = C[m].sum(1); ax = g.add_axes([x, .585, W, H]); [ax.plot(*zip(PZT[pairs[k][0]], PZT[pairs[k][1]]), color=ramp(float(min(1., v[k]/top))), lw=11*min(1., v[k]/top)+.4, zorder=2+min(1., v[k]/top), solid_capstyle='round') for k in np.argsort(v) if v[k] > .004]; plate(ax, ticks=False, labels=False, size=11); ax.set_xticks([]); ax.set_yticks([])
        g.text(x+W/2, .585+H+.012, METHODS[m][0].replace('RL from our adaptive AI', 'RL from our\nadaptive AI').replace('our adaptive AI', 'our\nadaptive AI') if m != 'b' else 'RL from our\nadaptive AI', ha='center', va='bottom', fontsize=24, fontweight='bold'); ax.plot([0, 1], [1.006, 1.006], transform=ax.transAxes, color=METHODS[m][1], lw=9, clip_on=False, solid_capstyle='butt')
        ax = g.add_axes([x+(.030 if i == 0 else .008), .205, W-(.030 if i == 0 else .012), .28]); s = 100*C[m].sum(0)/C[m].sum(); ax.bar(range(5), s, .74, color=METHODS[m][1], zorder=2); [ax.text(k, w+1.5, f'{w:.0f}', ha='center', fontsize=20) for k, w in enumerate(s)]; ax.set_ylim(0, 105); ax.set_xticks(range(5), KHZ, rotation=60, fontsize=20); ax.set_yticks([0, 50, 100] if i == 0 else []); ax.spines['left'].set_visible(i == 0); print(m, 'by frequency', s.round(1), 'most used pairs', [(f'P{pairs[k][0]+1}-P{pairs[k][1]+1}', round(v[k], 2)) for k in np.argsort(-v)[:4]])
    g.text(.02, .885, 'Paths', fontsize=27, fontweight='bold'); g.text(.02, .51, 'Frequencies: share of the recordings, %', fontsize=27, fontweight='bold'); g.text(.5, .125, 'frequency, kHz', ha='center', fontsize=22, color=SOFT); heading(g, 'What each method chooses in its first 10 recordings', 'Thicker and darker line: path used more often, both directions together. 52 checking plates, 5 scans each, small differences.', D.training+'.'); save(g, '7_choices')


ALL = dict(main=main_graph, holes=holes, lead=lead, learning=learning, bars=bars, side=side, film=film, choices=choices)
if __name__ == '__main__':
    D = Data()
    for k in sys.argv[1:] or ALL: ALL[k](D)
