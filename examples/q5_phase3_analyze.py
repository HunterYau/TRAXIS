"""Phase 3 analysis: bursts by exact discrete convolution, then all checks."""
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import fftconvolve

from examples.q5_phase3_strip import CONSISTENT, FREQS, MESHES, burst
from traxis.dispersion import wavenumber_rad_m
from traxis.mesh_pass_metrics import (analytical_group_velocity, band_limit, compare, defect_induced, e1_arrival,
                                      first_edge_reflection_s, padded_analytic)

DOCS = Path(__file__).resolve().parents[1]/'docs/research-results/q5-phase3'
PAIRS = [('Q5-2.5-f2', 'Q5-2.0-f2', 'h: Q5 2.5 vs 2.0 mm'), ('Q4-2.0-f2', 'Q5-2.0-f2', 'p: Q4 vs Q5 at 2.0 mm'),
         ('Q5-2.0-f1', 'Q5-2.0-f2', 'floor: 1 vs 2 elements (Q5 2.0)'), ('Q2-4.0-archive', 'Q2-2.667-archive', 'Q2 archive-like 4.0 vs 2.667 mm'),
         ('Q2c-4.0-archive', 'Q2c-2.667-archive', 'Q2 archive-like, CONSISTENT mass')]
ALL = {**MESHES, **CONSISTENT}


def load(out, tag):
    z = np.load(out/f'{tag}.npz'); keys = [k.split('|') for k in z['keys']]
    return z['rec'], [(float(x), s, int(c)) for x, s, c in keys], float(z['dt'])


def channel(rec, keys, x, mode):
    top = rec[:, keys.index((x, 'top', 0))]; bot = rec[:, keys.index((x, 'bottom', 0))]
    return (top+bot)/2 if mode == 'S0' else (top-bot)/2


def bursts(h, dt):
    t = np.arange(len(h))*dt; return {fc: fftconvolve(h, burst(t, fc))[:len(h)] for fc in FREQS}


@lru_cache(maxsize=None)
def k_exact(f, mode):
    return wavenumber_rad_m(f, 3.175e-3, mode)


def propagate(t, y, fc, mode, dx):
    """Band-limit, then advance by dx with the exact Rayleigh-Lamb k(f) (no fitting)."""
    yb = band_limit(t, y, fc); N = next_fast_len(2*len(y)); Y = rfft(yb, N); f = rfftfreq(N, t[1]-t[0])
    band = (f >= .55*fc) & (f <= min(1.45*fc, 470e3)); Y[~band] = 0
    Y[band] *= np.exp(-1j*np.array([k_exact(float(v), mode) for v in f[band]])*dx)
    return irfft(Y, N)[:len(y)]


def analyze(out):
    out = Path(out); DOCS.mkdir(parents=True, exist_ok=True); runs = json.loads((out/'runs.json').read_text())
    dt = runs['dt_s']; B = {}
    for m in ALL:
        for plate in ('intact', 'notch'):
            for mode in ('S0', 'A0'):
                if (out/f'impulse-{m}-{plate}-{mode}.npz').exists():
                    rec, keys, _ = load(out, f'impulse-{m}-{plate}-{mode}')
                    B[m, plate, mode] = {x: bursts(channel(rec, keys, x, mode), dt) for x in (.20, .30, .35)}
                    B[m, plate, mode, 'leak'] = bursts(channel(rec, keys, .35, 'A0' if mode == 'S0' else 'S0'), dt)
    n = len(next(iter(B.values()))[.20][50e3]); t = np.arange(n)*dt; result = dict(dt_s=dt)

    # (a) intact: arrival at 350 mm vs exact-Lamb propagation of the 200 mm signal.
    rows_a = []
    for m in ALL:
        for mode in ('S0', 'A0'):
            if (m, 'intact', mode) not in B: continue
            for fc in FREQS:
                y2, y35 = B[m, 'intact', mode][.20][fc], B[m, 'intact', mode][.35][fc]
                a2, a35 = e1_arrival(t, y2, fc), e1_arrival(t, y35, fc)
                ref = e1_arrival(t, propagate(t, y2, fc, mode, .15), fc, prefiltered=True)
                leak = np.linalg.norm(band_limit(t, B[m, 'intact', mode, 'leak'][fc], fc))/np.linalg.norm(band_limit(t, y35, fc))
                err = None if a35 is None or ref is None else (a35['time_s']-ref['time_s'])*fc
                cg = None if a2 is None or a35 is None else .15/(a35['time_s']-a2['time_s'])
                rows_a.append(dict(mesh=m, mode=mode, frequency_hz=fc, arrival_error_periods=err, pass_=None if err is None else abs(err) < .05,
                                   group_velocity_m_s=cg, analytical_group_velocity_m_s=analytical_group_velocity(int(fc), mode),
                                   other_mode_leakage_relative=float(leak)))
    result['exact_lamb_check'] = rows_a

    # (b)/(c) Phase 2 metrics between meshes; defect-induced from the same-mesh intact run.
    rows_b = []
    for c, f, label in PAIRS:
        for plate in ('intact', 'notch'):
            for mode in ('S0', 'A0'):
                if (c, plate, mode) not in B or (f, plate, mode) not in B: continue
                for x in (.20, .30, .35):
                    for fc in FREQS:
                        end = first_edge_reflection_s((.15, .25), (x, .25), (.5, .5), analytical_group_velocity(int(fc), 'S0'))
                        r = compare(t, B[c, plate, mode][x][fc], B[f, plate, mode][x][fc], fc, end)
                        d = dict(status='not applicable (intact)')
                        if plate == 'notch' and (c, 'intact', mode) in B and (f, 'intact', mode) in B:
                            d = defect_induced(t, B[c, 'notch', mode][x][fc], B[c, 'intact', mode][x][fc],
                                               B[f, 'notch', mode][x][fc], B[f, 'intact', mode][x][fc], fc, end)
                        rows_b.append(dict(comparison=label, plate=plate, mode=mode, x_mm=x*1e3, **r,
                                           defect_induced={k: d.get(k) for k in ('status', 'arrival_difference_periods', 'arrival_pass',
                                                                                 'envelope_relative', 'phase_periods', 'windowed_pass', 'direct_packet_inside_window')}))
    result['mesh_comparisons'] = rows_b

    # Follow-up: window extended past the geometric edge-reflection time. Valid only because the
    # strip has absorbing ends (reflection < 1 %). End = tail of the direct packet of the excited
    # mode leaving the recording span: (350-150 mm)/c_g,analytical + 5-cycle burst + 2 periods.
    rows_x = []
    for c, f, label in PAIRS:
        for plate in ('intact', 'notch'):
            for mode in ('S0', 'A0'):
                if (c, plate, mode) not in B or (f, plate, mode) not in B: continue
                for x in (.20, .30, .35):
                    for fc in FREQS:
                        end = .2/analytical_group_velocity(int(fc), mode)+7/fc
                        r = compare(t, B[c, plate, mode][x][fc], B[f, plate, mode][x][fc], fc, end)
                        rows_x.append(dict(comparison=label, plate=plate, mode=mode, x_mm=x*1e3, **r))
    result['mesh_comparisons_extended_window'] = rows_x

    # Absorbing layer reflection: (standard - reference layer) / incident, at 450 and 350 mm.
    refl = []
    for mode in ('S0', 'A0'):
        rs, ks, _ = load(out, f'reflection-std-{mode}'); rr, kr, _ = load(out, f'reflection-ref-{mode}'); tr = np.arange(len(rs))*dt
        for x in (.45, .35):
            hs, hr = bursts(channel(rs, ks, x, mode), dt), bursts(channel(rr, kr, x, mode), dt)
            for fc in FREQS:
                inc = abs(padded_analytic(band_limit(tr, hr[fc], fc))).max(); dif = abs(padded_analytic(band_limit(tr, hs[fc]-hr[fc], fc))).max()
                refl.append(dict(mode=mode, x_mm=x*1e3, frequency_hz=fc, reflection_relative=float(dif/inc)))
    result['absorbing_layer'] = refl

    # Direct burst validation (A0, 300 kHz, Q5 2.0 f2, notch), all 16 channels.
    rd, kd, _ = load(out, 'direct-burst-A0-300k-Q5-2.0-f2-notch'); ri, ki, _ = load(out, 'impulse-Q5-2.0-f2-notch-A0')
    conv = np.stack([fftconvolve(ri[:, j], burst(np.arange(len(ri))*dt, 300e3))[:len(ri)] for j in range(ri.shape[1])], 1)
    result['convolution_validation'] = dict(max_relative=float(abs(conv-rd).max()/abs(rd).max()),
        per_channel_max_relative=float(max(abs(conv[:, j]-rd[:, j]).max()/abs(rd[:, j]).max() for j in range(rd.shape[1]))))

    # ME4 vs central difference (undamped).
    rc, kc, _ = load(out, 'undamped-cd-A0-300k'); r4, _, _ = load(out, 'undamped-me4-A0-300k'); t4 = np.arange(len(rc))*dt
    me = []
    for x in (.20, .30, .35):
        yc, y4 = channel(rc, kc, x, 'A0'), channel(r4, kc, x, 'A0'); ac, a4 = e1_arrival(t4, yc, 300e3), e1_arrival(t4, y4, 300e3)
        me.append(dict(x_mm=x*1e3, max_relative_difference=float(abs(y4-yc).max()/abs(yc).max()),
                       arrival_difference_periods=None if ac is None or a4 is None else (a4['time_s']-ac['time_s'])*300e3))
    result['me4_vs_cd'] = me
    result['runs'] = [dict(tag=r['tag'], dofs=r['dofs'], steps=r['steps'], wall_s=r['wall_s'], method=r['method'], device=r['device']) for r in runs['runs']]
    (DOCS/'results.json').write_text(json.dumps(result, indent=1, default=float))
    keys = ['comparison', 'plate', 'mode', 'x_mm', 'frequency_hz', 'arrival_difference_periods', 'arrival_pass', 'direct_packet_inside_window',
            'envelope_relative', 'phase_periods', 'windowed_pass', 'raw_l2_relative']
    with (DOCS/'mesh-comparisons.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows_b)
    with (DOCS/'mesh-comparisons-extended-window.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows_x)
    figure(rows_a); print('ANALYSIS WRITTEN', DOCS)
    return result


def figure(rows):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    style = {'Q5-2.5-f2': ('#257de0', 'o'), 'Q5-2.0-f2': ('#f47230', 's'), 'Q4-2.0-f2': ('#2e9e57', '^'),
             'Q5-2.0-f1': ('#8a5cd1', 'D'), 'Q2-4.0-archive': ('#6b6b6b', 'v'), 'Q2-2.667-archive': ('#b0b0b0', 'P'),
             'Q2c-4.0-archive': ('#3b3b3b', '<'), 'Q2c-2.667-archive': ('#8f8f8f', '>')}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for ax, mode in zip(axes, ('S0', 'A0')):
        ax.axhspan(-.05, .05, color='#eeeeee', zorder=0); ax.axhline(0, color='#999999', lw=.8)
        for m, (col, mk) in style.items():
            r = [q for q in rows if q['mesh'] == m and q['mode'] == mode and q['arrival_error_periods'] is not None]
            if r: ax.plot([q['frequency_hz']/1e3 for q in r], [q['arrival_error_periods'] for q in r], marker=mk, color=col, lw=1.2, ms=6, label=m)
        ax.set_title(f'{mode}: arrival at 350 mm minus exact-Lamb propagation from 200 mm', fontsize=9, loc='left')
        ax.set_xlabel('carrier [kHz]'); ax.set_yscale('symlog', linthresh=1e-3)
    axes[0].set_ylabel('arrival error [carrier periods]'); axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Intact 2-D strip; gray band = pass (|error| < 0.05 T)', fontsize=9, x=.01, ha='left')
    fig.savefig(DOCS/'arrival-error-vs-frequency.png', dpi=150); plt.close(fig)
