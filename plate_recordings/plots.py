"""Pictures for REPORT.md, read back from the saved dataset (not recalculated).   python -B -m plate_recordings.plots"""
import json
from pathlib import Path

from .core import HERE, IDS, load_config, np, stay_out_of_the_way, voltage_label
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, SOFT, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.edgecolor': '#bbbbbb', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True, 'legend.frameon': False})
PAIRS = [('P1', 'P2'), ('P1', 'P5'), ('P2', 'P5')]


def main():
    cfg = load_config(); root = Path(cfg['work_root'])/cfg['bundle']; S = {s['id'].split(':')[-1]: s for s in json.loads((root/'manifest.json').read_text(encoding='utf-8'))['samples']}; out = HERE/'plots'; out.mkdir(exist_ok=True)
    def rec(plate, a, b, f):
        r = next(r for r in S[plate]['records'] if (IDS[r['tx']], IDS[r['rx']], r['frequency_hz']) == (a, b, f)); return np.load(root/r['waveform']['path']), np.load(root/r['baseline']['path'])
    s = S['two-defects']; t = np.arange(s['n_time'])*s['dt_s']*1e6
    for f in cfg['burst']['frequencies_hz']:
        fig, ax = plt.subplots(3, 2, figsize=(11, 8.2), sharex=True, sharey='row')
        for i, (a, b) in enumerate(PAIRS):
            step = 2.1*max(np.abs(v).max() for p in ('one-defect', 'two-defects') for v in rec(p, a, b, f))*1e3
            for j, p in enumerate(('one-defect', 'two-defects')):
                y, h = rec(p, a, b, f); q = ax[i, j]
                for k, (v, c, n) in enumerate(((h, BLUE, 'healthy'), (y, ORANGE, 'with defect'), (y-h, AQUA, 'difference'))): q.plot(t, v*1e3-k*step, color=c, lw=1, label=n)
                q.set_title(f'{a}→{b}, plate with {"1 defect" if j == 0 else "2 defects"}', loc='left', fontsize=10); q.set_xlim(0, 400); q.set_yticks([-2*step, -step, 0], ['difference', 'with defect', 'healthy']); q.set_ylim(-2.6*step, .6*step); q.grid(axis='y', visible=False)
                bar = 10**np.floor(np.log10(step/2)); q.plot([8, 8], [-.5*step-bar/2, -.5*step+bar/2], color=INK, lw=2, solid_capstyle='butt'); q.text(13, -.5*step, f'{bar:g} mV', ha='left', va='center', fontsize=8)
        for q in ax[-1]: q.set_xlabel('time after the start of the burst (µs)')
        fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='upper right', ncols=3); fig.suptitle(f'{f//1000} kHz: receiver voltage, {cfg["burst"]["cycles"]}-cycle burst ({voltage_label(cfg)})', x=.01, ha='left', fontsize=12); fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(out/f'signals_{f//1000}kHz.png', dpi=110); plt.close(fig)
    # size of the change
    D = json.loads((HERE/'results/checks.json').read_text())['defect_change']; fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for q, p, title in zip(ax, ('one-defect', 'two-defects'), ('Plate with 1 defect', 'Plate with 2 defects')):
        for i, (name, v) in enumerate(D[p].items()):
            y = 100*np.array(list(v['rms_by_pair'].values())); q.scatter(i+np.linspace(-.18, .18, len(y)), np.sort(y), s=26, color=BLUE, edgecolor='white', lw=.6, label='one PZT pair' if i == 0 else None); m = np.median(y); q.plot([i-.28, i+.28], [m, m], color=ORANGE, lw=2.5, label='middle value (median)' if i == 0 else None); q.text(i+.31, m, f'{m:.0f}%', va='center', fontsize=8)
        q.set_xticks(range(5), list(D[p])); q.set_xlim(-.5, 4.6); q.set_ylim(0, 90); q.set_title(title, loc='left', fontsize=10); q.grid(axis='x', visible=False)
    ax[0].set_ylabel('defect change, % of the healthy signal (RMS)'); ax[0].legend(loc='upper left', ncols=2); fig.tight_layout(); fig.savefig(out/'defect_change.png', dpi=110); plt.close(fig)
    # plates and maps
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    for q, (p, s) in zip(ax, S.items()):
        m = np.load(root/s['labels']['footprint']['value']['path']); q.contourf(np.linspace(0, 500, m.shape[1]), np.linspace(0, 500, m.shape[0]), m, levels=[.5, 1.5], colors=[ORANGE]); xy = np.array(s['sensors_xy_m'])*1e3
        done = sorted({r['tx'] for r in s['records'] if r['valid']}); rest = [i for i in range(8) if i not in done]
        q.scatter(*xy[done].T, s=70, color=BLUE, label='PZT, sender finished', zorder=3); q.scatter(*xy[rest].T, s=70, facecolor='white', edgecolor=SOFT, lw=1.5, label='PZT, sender missing', zorder=3); [q.text(x+(12 if x < 400 else -12), y+(14 if y < 400 else -26), n, ha='left' if x < 400 else 'right', fontsize=8) for (x, y), n in zip(xy, IDS)]
        q.scatter([], [], s=70, color=ORANGE, label='defect, 2 mm deep'); q.set_xlim(0, 500); q.set_ylim(0, 500); q.set_aspect('equal'); q.set_title(p.replace('-', ' '), loc='left', fontsize=10); q.set_xlabel('x (mm)')
    ax[0].set_ylabel('y (mm)'); fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncols=3); fig.tight_layout(rect=(0, .09, 1, 1)); fig.savefig(out/'plates.png', dpi=110); plt.close(fig)


if __name__ == '__main__': stay_out_of_the_way(); main()
