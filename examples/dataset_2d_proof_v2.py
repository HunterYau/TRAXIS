"""Dataset method, step 1: the 2D proof under protocol v2 (docs/dataset-2d-proof-protocol-v2.md, fixed in 53d7fdd).

v2 = v1 (examples/dataset_2d_proof.py, with its amendment) + one fixed band filter W(f) on every dataset signal.
No new time-domain runs: the assembled spectra written by the v1 `analyze` (outputs/dataset-2d-proof/spectra.npz)
and the v1 records are reused.

python -m examples.dataset_2d_proof_v2 checks      input hashes, W = 1 reproduction of v1, filter sanity
python -m examples.dataset_2d_proof_v2 analyze     Case A verdict and Case B tables under v2 -> results_v2.json
python -m examples.dataset_2d_proof_v2 spectra     per-bin spectral errors (Case B explanation) -> spectral_errors.json
python -m examples.dataset_2d_proof_v2 absorber    absorber reflection scan (frequency domain) -> absorber_scan.json
python -m examples.dataset_2d_proof_v2 plots
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from examples.dataset_2d_proof import (DT, ENV_LIMIT, FREQS, H, ORDER, ORDERS, OUT, PHASE_LIMIT, REC_MAIN, SIGMA, SLOTS, SRC, T, TXT,
                                       ZE, _axes, bins, fd_operator, load_vector, n_of, npad, section)
from traxis.scattering_tables_2d import Waves, cell_matrices, to_ref

V1 = Path('docs/research-results/dataset-2d-proof'); DOCS = Path('docs/research-results/dataset-2d-proof-v2')
F_LO0, F_LO1, F_HI0, F_HI1 = 20e3, 30e3, 450e3, 500e3


def band_weight(f):
    """The fixed dataset band W(f): 0 below 20 kHz, cosine ramp 20-30 kHz, 1 on 30-450 kHz, cosine ramp to 0 at 500 kHz."""
    f = np.abs(np.asarray(f, float)); w = np.zeros_like(f)
    w[(f >= F_LO1) & (f <= F_HI0)] = 1.
    m = (f > F_LO0) & (f < F_LO1); w[m] = .5*(1-np.cos(np.pi*(f[m]-F_LO0)/(F_LO1-F_LO0)))
    m = (f > F_HI0) & (f < F_HI1); w[m] = .5*(1+np.cos(np.pi*(f[m]-F_HI0)/(F_HI1-F_HI0)))
    return w


def band(y, dt=DT):
    """Zero-phase application of W to one signal: zero-pad to next_fast_len(4 len), DFT, x W, inverse, first len(y) samples."""
    from scipy.fft import irfft, next_fast_len, rfft
    y = np.asarray(y, float); n = len(y); N = next_fast_len(4*n)
    return irfft(band_weight(np.arange(N//2+1)/(N*dt))*rfft(y, n=N), n=N)[:n]


# ------------------------------------------------------------------------------------------------------------ signals
def assembled_and_direct():
    """{key: dict(direct=, first=, wall=)} time signals on the 500 us record (impulse responses), as in v1."""
    from scipy.fft import irfft
    f, kb = bins(); N = npad(); Nt = math.ceil(REC_MAIN/DT)+1; tt = np.arange(Nt)*DT; sp = np.load(OUT/'spectra.npz')
    if not np.array_equal(sp['kb'], kb): raise RuntimeError('spectra.npz bins differ from the v1 bins')
    out = {}
    for case in 'AB':
        for o in ORDERS:
            d = np.load(OUT/f'{case}-{o}-src-D.npz')['rec'][:, -2:]-np.load(OUT/f'{case}-{o}-src-H.npz')['rec'][:, -2:]
            for comp, ci in (('uz', 1), ('ux', 0)):
                key = f'{case}-{o}-{comp}'; sig = dict(direct=d[:, ci])
                for tag, nm in (('U1', 'first'), ('U2', 'wall')):
                    if f'{key}|{tag}' not in sp.files: continue
                    U = np.zeros(len(f), complex); U[kb] = sp[f'{key}|{tag}']; sig[nm] = irfft(U, n=N)[:Nt]*np.exp(SIGMA*tt)
                out[key] = sig
    return out


def evaluate(filtered=True):
    """Burst comparisons for every case/order/component/frequency; filtered=False is the v1 pipeline (W = 1)."""
    from traxis.mesh_pass_metrics import compare
    from traxis.record_time import burst_response
    sig = assembled_and_direct(); res = {}; curves = {}
    for key, s in sig.items():
        rows = []
        for fc in FREQS:
            tb, yd = burst_response(s['direct'][1:], DT, fc); yd = band(yd) if filtered else yd
            row = dict(f_khz=fc/1e3)
            for nm, suf in (('first', ''), ('wall', '_wall')):
                if nm not in s: continue
                _, y = burst_response(s[nm][1:], DT, fc); y = band(y) if filtered else y
                r = compare(tb, y, yd, fc, float(tb[-1]), arrival=False)
                row[f'envelope{suf}'] = r['envelope_relative']; row[f'phase_periods{suf}'] = r['phase_periods']
                if fc in (50e3, 100e3, 250e3): curves[f'{key}-{fc/1e3:.0f}|{nm}'] = y
            if fc in (50e3, 100e3, 250e3): curves[f'{key}-{fc/1e3:.0f}|direct'] = yd; curves[f'{key}-{fc/1e3:.0f}|t'] = tb
            rows.append(row)
        res[key] = rows
    return res, curves


# ------------------------------------------------------------------------------------------------------------ checks
def checks():
    out = {}
    # 1. input integrity against the v1 manifest (manifest lines: '<sha256> *<path>')
    man = {}
    for line in (OUT/'SHA256SUMS.txt').read_text().splitlines():
        h, p = line.split(maxsplit=1); man[p.lstrip('*')] = h
    need = ['outputs/dataset-2d-proof/spectra.npz']+[f'outputs/dataset-2d-proof/{c}-{o}-src-{s}.npz' for c in 'AB' for o in ORDERS for s in 'DH']
    bad = [p for p in need if hashlib.sha256(Path(p).read_bytes()).hexdigest() != man.get(p)]
    out['input_integrity'] = dict(files=len(need), mismatched=bad, passed=not bad)
    # 2. W = 1 reproduces v1
    v1 = json.loads((V1/'results.json').read_text())['cases']; rep, _ = evaluate(filtered=False); worst = 0.
    for key, rows in rep.items():
        for r, r1 in zip(rows, v1[key]['rows']):
            for q in ('envelope', 'phase_periods', 'envelope_wall', 'phase_periods_wall'):
                if q in r1: worst = max(worst, abs(r[q]-r1[q])/max(abs(r1[q]), 1e-3))
    out['reproduction_of_v1'] = dict(worst_relative_difference=worst, passed=bool(worst <= 1e-9))
    # 3. filter on a lone burst: relative L2 change (protocol: 0.95 % at 50 kHz, <= 0.6 % at 100-300 kHz, within 1e-3)
    from examples.q5_phase3_strip import burst
    expect = {50: 9.5e-3, 100: 3.5e-3, 150: 3.2e-3, 200: 2.7e-3, 250: 2.8e-3, 300: 5.7e-3}; got = {}
    for fc in FREQS:
        n = int(np.ceil(5/fc/DT)); b = np.zeros(16*n); b[8*n:9*n] = burst(np.arange(n)*DT, fc)     # centred: keep both filter tails
        got[int(fc/1e3)] = float(np.linalg.norm(band(b)-b)/np.linalg.norm(b))
    out['filter_on_burst_rel_l2'] = dict(values=got, passed=bool(all(abs(got[k]-expect[k]) <= 1e-3 for k in expect)))
    out['passed'] = all(v['passed'] for v in out.values() if isinstance(v, dict))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'checks.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)); return out


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze():
    t0 = time.perf_counter(); res, curves = evaluate(filtered=True); out = dict(protocol='docs/dataset-2d-proof-protocol-v2.md', cases={})
    for key, rows in res.items():
        c = dict(rows=rows)
        if key.startswith('B'):
            for r in rows: r['wall_reduction_factor'] = r['envelope']/r['envelope_wall']
        c.update(worst_envelope=max(r['envelope'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows))
        if key.startswith('B'): c.update(worst_envelope_wall=max(r['envelope_wall'] for r in rows), worst_phase_wall=max(r['phase_periods_wall'] for r in rows))
        out['cases'][key] = c; print(key, json.dumps(rows), flush=True)
    A = [r for k, v in out['cases'].items() if k.startswith('A') for r in v['rows']]
    we, wp = max(r['envelope'] for r in A), max(r['phase_periods'] for r in A)
    out['case_A_verdict'] = dict(worst_envelope=we, worst_phase_periods=wp, limits=dict(envelope=ENV_LIMIT, phase_periods=PHASE_LIMIT),
                                 passed=bool(we <= ENV_LIMIT and wp <= PHASE_LIMIT))
    out['analysis_s'] = time.perf_counter()-t0
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'results_v2.json').write_text(json.dumps(out, indent=1, default=float))
    np.savez(OUT/'v2_curves.npz', **curves); print(json.dumps(out['case_A_verdict'], indent=1)); return out


def spectral_errors():
    """Per-bin |assembled - exact| / max|exact| (Case B: first hit U1, wall-corrected U2; Case A: U1), exact = DFT of the
    1500 us defect - healthy runs (no truncation step), all at the complex frequency of the analysis; and the
    burst-weighted, band-weighted error share below 20 kHz for each burst (why the v1 Case B residual reaches 9 %)."""
    from scipy.fft import rfft
    from examples.q5_phase3_strip import burst
    f, kb = bins(); N = npad(); sp = np.load(OUT/'spectra.npz'); out = dict(f_khz=(f[kb]/1e3).tolist(), keys={})
    Bs = {}
    for fc in FREQS:
        n = int(np.ceil(5/fc/DT)); Bs[fc] = abs(rfft(burst(np.arange(n)*DT, fc), n=N))[kb]
    w = band_weight(f[kb])
    for case in 'AB':
        for o in ORDERS:
            dl = np.load(OUT/f'{case}-{o}-src-DL.npz')['rec'][:, -2:]-np.load(OUT/f'{case}-{o}-src-HL.npz')['rec'][:, -2:]
            DL = rfft(dl*np.exp(-SIGMA*np.arange(len(dl))*DT)[:, None], n=N, axis=0)[kb]
            for comp, ci in (('uz', 1), ('ux', 0)):
                key = f'{case}-{o}-{comp}'; ex = DL[:, ci]; row = {}
                for tag in (['U1'] if case == 'A' else ['U1', 'U2']):
                    e = sp[f'{key}|{tag}']-ex; row[tag] = dict(rel_err_per_bin=(abs(e)/abs(ex).max()).tolist(),
                                                               amp_per_bin=(abs(sp[f'{key}|{tag}'])/abs(ex).max()).tolist())
                    share = {}
                    for fc in FREQS:
                        E = (abs(e)*Bs[fc])**2; Ew = (abs(e)*Bs[fc]*w)**2
                        share[f'{fc/1e3:.0f}'] = dict(below_20k=float(E[f[kb] < 20e3].sum()/E.sum()),
                                                      rel_err_unfiltered=float(np.sqrt(E.sum()/((abs(ex)*Bs[fc])**2).sum())),
                                                      rel_err_filtered=float(np.sqrt(Ew.sum()/((abs(ex)*Bs[fc]*w)**2).sum())))
                    row[tag]['burst_weighted'] = share
                row['exact_amp_per_bin'] = (abs(ex)/abs(ex).max()).tolist()
                out['keys'][key] = row
                print(key, {t: {k: f"{v['below_20k']:.3f}" for k, v in row[t]['burst_weighted'].items()} for t in row if t != 'exact_amp_per_bin'}, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'spectral_errors.json').write_text(json.dumps(out))
    return out


def diagnose_record_end(t_long=1000e-6, name='diagnostics_record_end.json', quiet=False):
    """Diagnostic after the v2 verdict (does not enter it): is the v2 error the record end? Same bursts, same metric,
    four variants. D1 / D2: the 500 us records, window ends at 500 us (the burst-response samples after the record end
    are a convolution with a truncated response), with / without the band filter. D3 / D4: untruncated signals
    (direct = the 1500 us defect - healthy runs, assembled = the same spectra transformed back to t_long), record cut
    at t_long, the protocol's window (500 us + one burst length), with / without the band filter."""
    from scipy.fft import irfft
    from traxis.mesh_pass_metrics import compare
    from traxis.record_time import burst_response
    f, kb = bins(); N = npad(); sp = np.load(OUT/'spectra.npz'); short = assembled_and_direct(); out = {}
    nl = math.ceil(t_long/DT)+1; tl = np.arange(nl)*DT
    for case in 'AB':
        for o in ORDERS:
            dl = np.load(OUT/f'{case}-{o}-src-DL.npz')['rec'][:, -2:]-np.load(OUT/f'{case}-{o}-src-HL.npz')['rec'][:, -2:]
            for comp, ci in (('uz', 1), ('ux', 0)):
                key = f'{case}-{o}-{comp}'; tag = 'U1' if case == 'A' else 'U2'; nm = 'first' if case == 'A' else 'wall'
                U = np.zeros(len(f), complex); U[kb] = sp[f'{key}|{tag}']; al = irfft(U, n=N)[:nl]*np.exp(SIGMA*tl); dlong = dl[:nl, ci]
                rows = {k: [] for k in ('v2 (as verdict)', 'D1 band, window to 500 us', 'D2 no band, window to 500 us',
                                        'D3 band, untruncated signals', 'D4 no band, untruncated signals')}
                for fc in FREQS:
                    tb, yd = burst_response(short[key]['direct'][1:], DT, fc); _, ya = burst_response(short[key][nm][1:], DT, fc); wend = float(tb[-1])
                    tL, ydL = burst_response(dlong[1:], DT, fc); _, yaL = burst_response(al[1:], DT, fc)
                    for k, (t_, a_, d_, we) in {'v2 (as verdict)': (tb, band(ya), band(yd), wend), 'D1 band, window to 500 us': (tb, band(ya), band(yd), REC_MAIN),
                                                'D2 no band, window to 500 us': (tb, ya, yd, REC_MAIN), 'D3 band, untruncated signals': (tL, band(yaL), band(ydL), wend),
                                                'D4 no band, untruncated signals': (tL, yaL, ydL, wend)}.items():
                        r = compare(t_, a_, d_, fc, we, arrival=False); rows[k].append([r['envelope_relative'], r['phase_periods']])
                out[key] = {k: dict(envelope=[x[0] for x in v], phase=[x[1] for x in v], worst_envelope=max(x[0] for x in v), worst_phase=max(x[1] for x in v))
                            for k, v in rows.items()}
                if not quiet: print(key, {k: f"{v['worst_envelope']:.2e}/{v['worst_phase']:.1e}" for k, v in out[key].items()}, flush=True)
    for k in next(iter(out.values())):
        A = [out[c][k] for c in out if c.startswith('A')]
        out.setdefault('_case_A_worst', {})[k] = dict(envelope=max(a['worst_envelope'] for a in A), phase=max(a['worst_phase'] for a in A))
    out['_t_long_s'] = t_long
    if not quiet: print(json.dumps(out['_case_A_worst'], indent=1))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/name).write_text(json.dumps(out, indent=1))
    return out


def guard_scan(t_longs=(650e-6, 700e-6, 750e-6, 800e-6, 900e-6, 1000e-6, 1200e-6)):
    """Diagnostic: D3 (band filter on signals cut at t_long, protocol window 500 us + one burst length) vs t_long, i.e. how
    much record the band filter needs beyond the end of the evaluation window."""
    out = {}
    for tl in t_longs:
        r = diagnose_record_end(tl, name='_guard_tmp.json', quiet=True); out[f'{tl*1e6:.0f}'] = dict(case_A=r['_case_A_worst']['D3 band, untruncated signals'],
            case_B_wall_worst_envelope=max(v['D3 band, untruncated signals']['worst_envelope'] for k, v in r.items() if k.startswith('B')))
        print(f'{tl*1e6:.0f} us', json.dumps(out[f'{tl*1e6:.0f}']), flush=True)
    (DOCS/'_guard_tmp.json').unlink(); (DOCS/'guard_scan.json').write_text(json.dumps(out, indent=1)); return out


# ------------------------------------------------------------------------------------------------------------ absorber scan
X_SEC, X_SRC, L_PLATE = .24, .135, .30
SCAN_F = (20e3, 22.5e3, 25e3, 27.5e3, 30e3, 35e3, 40e3, 50e3, 70e3, 100e3, 150e3, 200e3, 250e3, 300e3, 350e3, 400e3, 450e3, 480e3, 500e3)


def absorber_reflection(layer_m, eta_scale, freqs=SCAN_F, sigma=1e3):
    """Reflection matrix of the cubic mass-proportional layer (free left end, layer on the right), referenced at the
    layer start, for the table waves; returns per frequency the S0/A0 block entries and the A1 entries if present."""
    import gc
    import psutil
    from scipy.sparse.linalg import splu
    from traxis.strip_ends import build_strip_ends, default_eta_max
    cell = cell_matrices(ORDER, H, ZE); s = build_strip_ends(ORDER, H, ZE, breakpoints_x=[], plate_length=L_PLATE, notch=None, left_layer_m=0.,
                                                            right_layer_m=layer_m, eta_max_right=eta_scale*default_eta_max(layer_m))
    if abs(np.diff(s.x_edges)-H).max() > 1e-12: raise ValueError('mesh not uniform')
    need = s.dofs*2*11*6*2*16*1.5+.5e9                                       # banded complex LU, generous
    if need > psutil.virtual_memory().available-1.5e9: raise RuntimeError(f'RAM guard: {need/1e9:.2f} GB')
    dofs = np.r_[section(s, X_SEC), section(s, X_SEC+H)]; nref = n_of(X_SEC)-n_of(L_PLATE); out = {}
    for fc in freqs:
        oc = 2*np.pi*fc-1j*sigma; wv = Waves(cell, oc, DT); lu = splu(fd_operator(s, oc)); inc, ref = [], []
        for ty, ((ct, vt), (cb, vb)) in SRC.items():
            x = lu.solve(load_vector(s, [(X_SRC, T, ct, vt), (X_SRC, 0., cb, vb)]).astype(complex))[dofs]
            a = wv.split(x[:22], x[22:])[:, 0]
            inc.append(to_ref(a[wv.R], wv.lam[wv.R], nref)); ref.append(to_ref(a[wv.L], wv.lam[wv.L], nref))
        R = np.linalg.lstsq(np.array(inc), np.array(ref), rcond=None)[0].T; lab = wv.labels(); del lu; gc.collect()
        ent = {f'{lab[i]}<-{lab[j]}': float(abs(R[i, j])) for i in range(len(lab)) for j in range(len(lab))}
        sa = [k for k in ent if all(m.rstrip('e') in ('S0', 'A0') for m in k.split('<-'))]
        out[f'{fc/1e3:g}'] = dict(entries=ent, max_S0_A0=max(ent[k] for k in sa))
    return dict(layer_m=layer_m, eta_scale=eta_scale, eta_max=eta_scale*default_eta_max(layer_m), dofs=s.dofs, sigma=sigma, freqs=out)


def absorber(lengths=(.36, .54, .72, .90, 1.08, 1.44), scales=(.5, 1., 2.)):
    DOCS.mkdir(parents=True, exist_ok=True); path = DOCS/'absorber_scan.json'
    res = json.loads(path.read_text()) if path.exists() else {}
    jobs = [(L, s, 1e3) for L in lengths for s in scales]+[(.36, 1., 3e2), (.36, 1., 1e4), (.72, 1., 3e2)]
    for L, sc, sg in jobs:
        k = f'L{L:g}_x{sc:g}_s{sg:g}'
        if k in res: continue
        t0 = time.perf_counter(); r = absorber_reflection(L, sc, sigma=sg); r['wall_s'] = time.perf_counter()-t0; res[k] = r
        worst = max(v['max_S0_A0'] for v in r['freqs'].values())
        print(k, f'{r["dofs"]} dofs {r["wall_s"]:.0f} s  worst S0/A0 {worst:.2e}', {fk: f"{v['max_S0_A0']:.1e}" for fk, v in r['freqs'].items()}, flush=True)
        path.write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------------------ plots
def plots():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    res = json.loads((DOCS/'results_v2.json').read_text()); v1 = json.loads((V1/'results.json').read_text())['cases']
    # 1. errors per frequency, v1 vs v2
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, case in zip(axs, 'AB'):
        _axes(ax); i = 0
        for k, v in res['cases'].items():
            if not k.startswith(case): continue
            fk = [r['f_khz'] for r in v['rows']]
            q = 'envelope' if case == 'A' else 'envelope_wall'
            ax.semilogy(fk, [r[q] for r in v1[k]['rows']], color=SLOTS[i], marker='o', ms=3, lw=1, ls=':', alpha=.8)
            ax.semilogy(fk, [r[q] for r in v['rows']], color=SLOTS[i], marker='s', ms=4, lw=1.6, label=k[2:])
            i += 1
        if case == 'A': ax.axhline(ENV_LIMIT, color=TXT, lw=1, ls='--'); ax.text(52, ENV_LIMIT*1.15, 'limit 0.5 %', fontsize=7, color=TXT)
        ax.set_xlabel('burst centre frequency (kHz)', fontsize=8, color=TXT); ax.set_ylabel('envelope error (relative)', fontsize=8, color=TXT)
        ax.set_title(f'Case {case}{" + wall correction" if case == "B" else ""}: v1 dotted (no band), v2 solid (band filter)', fontsize=9, color=TXT, loc='left')
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(DOCS/'errors_v1_v2.png'); plt.close(fig)
    # 2. spectral errors, Case B between u_x (the v1 worst case) and Case A beside u_x
    se = json.loads((DOCS/'spectral_errors.json').read_text()); f = np.array(se['f_khz'])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
    for ax, key in zip(axs, ('A-beside-ux', 'B-between-ux')):
        _axes(ax); r = se['keys'][key]
        ax.semilogy(f, r['exact_amp_per_bin'], color=SLOTS[0], lw=1.4, label='|exact spectrum|')
        ax.semilogy(f, r['U1']['rel_err_per_bin'], color=SLOTS[1], lw=1.2, label='error, first hit')
        if 'U2' in r: ax.semilogy(f, r['U2']['rel_err_per_bin'], color=SLOTS[2], lw=1.2, label='error, + wall correction')
        ax.axvspan(0, 20, color='#bbbbbb', alpha=.35, lw=0); ax.axvspan(20, 30, color='#bbbbbb', alpha=.15, lw=0)
        ax.text(2, 2e-9, 'W = 0', fontsize=7, color=TXT); ax.set_xscale('log'); ax.set_xlim(1, 800); ax.set_ylim(1e-10, 3)
        ax.set_xlabel('frequency (kHz)', fontsize=8, color=TXT); ax.set_title(f'{key}: per-bin error / max |exact|', fontsize=9, color=TXT, loc='left')
    for ax in axs: ax.legend(fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout(); fig.savefig(DOCS/'spectral_errors.png'); plt.close(fig)
    # 2b. where the v2 error sits in time: band-filtered bursts, Case A beside u_x (the worst row) and Case B between u_x
    c = np.load(OUT/'v2_curves.npz'); fig, axs = plt.subplots(2, 1, figsize=(10, 6), dpi=150, sharex=True)
    for ax, (key, nm) in zip(axs, (('A-beside-ux-50', 'first'), ('B-between-ux-50', 'wall'))):
        _axes(ax); t = c[f'{key}|t']*1e6; d, a = c[f'{key}|direct'], c[f'{key}|{nm}']
        ax.plot(t, d, color=SLOTS[0], lw=1.8, label='direct (recess run - healthy run), band-filtered')
        ax.plot(t, a, color=SLOTS[1], lw=1.1, ls='--', label='assembled' + (' + wall correction' if nm == 'wall' else '') + ', band-filtered')
        ax.plot(t, a-d, color=SLOTS[2], lw=1.1, label='difference')
        ax.axvline(REC_MAIN*1e6, color=TXT, lw=1, ls=':'); ax.text(REC_MAIN*1e6+3, .9*abs(d).max(), 'end of the 500 us record', fontsize=7, color=TXT)
        ax.set_title(f'{key[:-3]}: 50 kHz burst (v2 as fixed)', fontsize=9, color=TXT, loc='left'); ax.set_ylabel('displacement (arb.)', fontsize=8, color=TXT)
    axs[0].legend(fontsize=7, frameon=False, loc='lower left'); axs[1].set_xlabel('time (us)', fontsize=8, color=TXT)
    fig.tight_layout(); fig.savefig(DOCS/'record_end_error.png'); plt.close(fig)
    # 3. absorber scan
    p = DOCS/'absorber_scan.json'
    if p.exists():
        ab = json.loads(p.read_text()); fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), dpi=150, sharey=True)
        for ax, sc in zip(axs, (.5, 1., 2.)):
            _axes(ax); i = 0
            for k, r in ab.items():
                if r['eta_scale'] != sc or r['sigma'] != 1e3: continue
                fk = [float(x) for x in r['freqs']]; ax.semilogy(fk, [v['max_S0_A0'] for v in r['freqs'].values()], color=SLOTS[i % 7], marker='o', ms=3, lw=1.4,
                                                                 label=f'{r["layer_m"]:g} m'); i += 1
            ax.axhline(2e-3, color=TXT, lw=1, ls='--'); ax.text(260, 2.4e-3, 'requirement 0.002', fontsize=7, color=TXT)
            ax.set_xlabel('frequency (kHz)', fontsize=8, color=TXT); ax.set_title(f'eta_max = {sc:g} x default', fontsize=9, color=TXT, loc='left')
        axs[0].set_ylabel('max |R| over the S0/A0 block', fontsize=8, color=TXT); axs[0].legend(fontsize=7, frameon=False, title='layer', title_fontsize=7)
        fig.tight_layout(); fig.savefig(DOCS/'absorber_scan.png'); plt.close(fig)
    print('plots written')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'checks': checks()
    elif cmd == 'analyze': analyze()
    elif cmd == 'spectra': spectral_errors()
    elif cmd == 'absorber': absorber()
    elif cmd == 'record-end': diagnose_record_end()
    elif cmd == 'guard': guard_scan()
    elif cmd == 'plots': plots()
    else: raise SystemExit(f'unknown command {cmd}')
