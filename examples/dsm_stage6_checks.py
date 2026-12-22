"""Stage 6 quick checks (docs/dsm-stage6-ray-walls-protocol.md): Q1 processing consistency.
  python -m examples.dsm_stage6_checks q1
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_compare as dc, dsm_stage6_second_hits as sh
from examples.dataset_step2_axisym import band_v4, bursts, band_weight_v4
from traxis import dsm_method as dmm
from traxis.mesh_pass_metrics import end_window, windowed_errors

RES = Path('docs/research-results/dsm/stage6/ray_walls')


def method_route(x, dt):
    n = len(x); t = (np.arange(n)+1)*dt; X = np.zeros(len(da.BINS), complex)
    for a in range(0, n, 8192):
        tt = t[a:a+8192]; X += np.exp(-2j*np.pi*np.outer(da.BINS, tt))@x[a:a+8192]
    y = dmm.synth(band_weight_v4(da.BINS)*X, da.BINS, da.PERIOD, t, dt)
    return da.bursts_of(y, dt, dc.BURSTS)


def direct_route(x, dt):
    return {fc: band_v4(b, dt) for fc, b in bursts(x, dt, list(dc.BURSTS)).items()}


def q1():
    d = dc.load_records(sh.RUNS/'single_P1'); h = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(h['volt']))
    sigs = {f'P1->{m} defect-healthy': d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)] for m in ('P2', 'P5', 'P7')}
    t = (np.arange(n)+1)*dt
    def hann_burst(fc, t0, nc=3):
        u = (t-t0)*fc; return np.where((u >= 0) & (u <= nc), np.sin(2*np.pi*u)*np.sin(np.pi*u/nc)**2, 0.)
    sigs['synthetic pulses'] = hann_burst(60e3, 30e-6)+.5*hann_burst(250e3, 200e-6)
    rows = []
    for nm, x in sigs.items():
        A, B = method_route(x, dt), direct_route(x, dt)
        for fc in dc.BURSTS:
            a, b = A[fc][:n], B[fc][:n]; E = float(np.sum(b**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc); F = float(np.sum((w*b)**2)/E)
                e = sh.slice_errors(t, a, b, wa, wb, fc); l2 = float(np.linalg.norm(w*(a-b))/max(np.linalg.norm(w*b), 1e-300))
                rows.append(dict(signal=nm, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=F, l2=l2, **e,
                                 counted=F >= .02, passed=bool(e['envelope'] is not None and e['envelope'] < 1e-3 and l2 < 1e-3)))
    C = [r for r in rows if r['counted']]; worst = max(C, key=lambda r: r['l2'])
    per_fc = {fc/1e3: dict(worst_l2=max(r['l2'] for r in C if r['fc_kHz'] == fc/1e3), worst_env=max(r['envelope'] for r in C if r['fc_kHz'] == fc/1e3)) for fc in dc.BURSTS}
    res = dict(test='Q1 processing consistency (limit 1e-3)', counted=len(C), failed=sum(not r['passed'] for r in C), worst=worst, per_fc=per_fc,
               passed=all(r['passed'] for r in C), rows=rows)
    RES.mkdir(parents=True, exist_ok=True); (RES/'q1_processing.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float)); return res



def inband_record(x, dt):
    """In-band reconstruction of a record: bin DFT (record slots), weight 1, synthesised on the record slots (Q1b)."""
    n = len(x); t = (np.arange(n)+1)*dt; X = np.zeros(len(da.BINS), complex)
    for a in range(0, n, 8192):
        X += np.exp(-2j*np.pi*np.outer(da.BINS, t[a:a+8192]))@x[a:a+8192]
    return dmm.synth(X, da.BINS, da.PERIOD, t, dt)


def q1b():
    d = dc.load_records(sh.RUNS/'single_P1'); h = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(h['volt']))
    sigs = {f'P1->{m} defect-healthy': d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)] for m in ('P2', 'P5', 'P7')}
    t = (np.arange(n)+1)*dt
    def hann_burst(fc, t0, nc=3):
        u = (t-t0)*fc; return np.where((u >= 0) & (u <= nc), np.sin(2*np.pi*u)*np.sin(np.pi*u/nc)**2, 0.)
    sigs['synthetic pulses'] = hann_burst(60e3, 30e-6)+.5*hann_burst(250e3, 200e-6)
    rows = []
    for nm, x in sigs.items():
        A, B = direct_route(inband_record(x, dt), dt), direct_route(x, dt)
        for fc in dc.BURSTS:
            a, b = A[fc][:n], B[fc][:n]; E = float(np.sum(b**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc); F = float(np.sum((w*b)**2)/E)
                e = sh.slice_errors(t, a, b, wa, wb, fc); l2 = float(np.linalg.norm(w*(a-b))/max(np.linalg.norm(w*b), 1e-300))
                rows.append(dict(signal=nm, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=F, l2=l2, **e,
                                 counted=F >= .02, passed=bool(e['envelope'] is not None and e['envelope'] < 1e-3 and l2 < 1e-3)))
    C = [r for r in rows if r['counted']]
    per_fc = {fc/1e3: dict(worst_l2=max(r['l2'] for r in C if r['fc_kHz'] == fc/1e3), worst_env=max(r['envelope'] for r in C if r['fc_kHz'] == fc/1e3)) for fc in dc.BURSTS}
    res = dict(test='Q1b identical route (limit 1e-3)', counted=len(C), failed=[r for r in C if not r['passed']], per_fc=per_fc,
               passed=all(r['passed'] for r in C), rows=rows)
    (RES/'q1b_processing.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float)[:3000]); return res


def q1c():
    """Report only: the two ambiguities of a 450 us direct record, per window, single B, transmitter P1:
    (b) leakage: the record's out-of-band content (< 21.1 kHz, > 468.9 kHz) leaking through the record end, by the method
        route (bin DFT, W4, synthesis, burst): |route(x - inband(x))| / |route(x)|;
    (a) missing tail: the method's own in-band no-correction prediction (W4 replaced by 1) after 450 us, W4-filtered on the
        900 us period and seen before 400 us: |route(y 1[t > 450 us])| / |route(y)|."""
    import examples.dataset_step2_axisym as ax
    from examples import dsm_assemble_walls as aw
    from scipy.signal import fftconvolve
    d = dc.load_records(sh.RUNS/'single_P1'); h = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(h['volt']))
    rec = [m for m in sh.PZT8 if m != 'P1']; t = (np.arange(n)+1)*dt; N2 = 2*n; t2 = (np.arange(N2)+1)*dt
    cap = []; orig_w, orig_tt = ax.band_weight_v4, aw.to_time_w
    def grab(Pm, Ps, v, dt_, steps):
        y = dmm.synth(Pm, da.BINS, da.PERIOD, t2, dt_); rho = dmm.synth(Ps, da.BINS, da.PERIOD, np.arange(N2)*dt_, dt_)
        y = y-fftconvolve(rho, np.asarray(v, float))[:N2]; cap.append(y); return y[:steps], {}
    ax.band_weight_v4 = lambda f: np.ones_like(np.asarray(f, float)); aw.to_time_w = grab
    try:
        sh.assemble('P1', ['B'], interact=False, receivers=rec)
    finally:
        ax.band_weight_v4, aw.to_time_w = orig_w, orig_tt
    def route2(z):
        X = np.zeros(len(da.BINS), complex)
        for a in range(0, len(z), 8192): X += np.exp(-2j*np.pi*np.outer(da.BINS, t2[a:a+8192]))@z[a:a+8192]
        return da.bursts_of(dmm.synth(band_weight_v4(da.BINS)*X, da.BINS, da.PERIOD, t2, dt), dt, dc.BURSTS)
    rows = []
    for m, y in zip(rec, cap):
        x = d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)]
        ref = method_route(x, dt); leak = method_route(x-inband_record(x, dt), dt)
        ym = route2(y); tail = route2(np.where(t2 > 450e-6, y, 0.))
        for fc in dc.BURSTS:
            r = ref[fc][:n]; E = float(np.sum(r**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc)
                rows.append(dict(rx=m, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=float(np.sum((w*r)**2)/E),
                                 leak_rel=float(np.linalg.norm(w*leak[fc][:n])/max(np.linalg.norm(w*r), 1e-300)),
                                 tail_rel=float(np.linalg.norm(w*tail[fc][:n])/max(np.linalg.norm(w*ym[fc][:n]), 1e-300))))
    C = [r for r in rows if r['F'] >= .02]
    per = {fc/1e3: {k: dict(leak=max(r['leak_rel'] for r in C if r['fc_kHz'] == fc/1e3 and r['window'] == k),
                            tail=max(r['tail_rel'] for r in C if r['fc_kHz'] == fc/1e3 and r['window'] == k))
                    for k in ('0-200', '0-300', '0-400', '300-350', '350-400') if any(r['fc_kHz'] == fc/1e3 and r['window'] == k for r in C)} for fc in dc.BURSTS}
    res = dict(test='Q1c reference ambiguity of 450 us records (report): (b) out-of-band leakage, (a) missing tail', worst_per_fc_window=per, rows=rows)
    (RES/'q1c_reference_ambiguity.json').write_text(json.dumps(res, indent=1, default=float))
    for fc, v in per.items(): print(fc, {k: (round(q['leak'], 5), round(q['tail'], 5)) for k, q in v.items()})
    return res


def q2():
    from scipy.signal import hilbert
    R5 = Path('outputs/dsm/stage5'); h = dc.load_records(R5/'abs_healthy_T_map'); s = dc.load_records(R5/'abs_single_T'); dt = h['dt']
    n = min(len(h['volt']), len(s['volt'])); t = (np.arange(n)+1)*dt
    CG = {50e3: 2116, 100e3: 2621, 150e3: 2865, 200e3: 2996, 250e3: 3068, 270e3: 3085, 285e3: 3096, 300e3: 3106}
    col = lambda d, k: d['volt'][:n, d['ids'].index(k)]
    env = {}
    for nm, x in [('hR', col(h, 'R')), ('hS', col(h, 'S')), ('dR', col(s, 'R')-col(h, 'R')), ('dS', col(s, 'S')-col(h, 'S'))]:
        env[nm] = {fc: np.abs(hilbert(b)) for fc, b in direct_route(x, dt).items()}
    def peak(nm, fc, L_mm):
        tc = L_mm/1e3/CG[fc]+2.5/fc; hw = max(.6*5/fc, 10e-6); m = (t > tc-hw) & (t < tc+hw)
        return float(env[nm][fc][m].max()) if m.any() else float('nan'), (tc-hw)*1e6, (tc+hw)*1e6
    rows = []
    for fc in dc.BURSTS:
        iS = peak('hS', fc, 149)[0]; iR = peak('hR', fc, 125)[0]; incC = iR*np.sqrt(125/75)
        eR, a1, b1 = peak('hR', fc, 280); eS, a2, b2 = peak('hS', fc, 256)
        dR = peak('dR', fc, 154)[0]; dS = peak('dS', fc, 157)[0]
        SP = [eR/iS*np.sqrt(131/121), eS/iR*np.sqrt(131/121)]; SD = [dR/incC*np.sqrt(79/121), dS/incC*np.sqrt(82/121)]
        rows.append(dict(fc_kHz=fc/1e3, S_P_127deg=SP[0], S_P_109deg=SP[1], S_D_72deg=SD[0], S_D_38deg=SD[1],
                         return_est=max(SP)*max(SD), echo_windows_us=[(a1, b1), (a2, b2)],
                         direct_A0_end_at_R_us=(125/1e3/CG[fc]+5/fc)*1e6, S0_TSR_us=280e-3/5350*1e6))
    res = dict(test='Q2 PZT-return estimate (report; threshold 1e-3)', rows=rows, worst=max(r['return_est'] for r in rows),
               exceeds_threshold=bool(max(r['return_est'] for r in rows) > 1e-3))
    (RES/'q2_pzt_returns.json').write_text(json.dumps(res, indent=1, default=float))
    for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return res


def q1d():
    """Report only (proposal check, not adopted): single B, transmitter P1, no correction. Stage 6 cumulative envelope errors
    (windowed_errors, as the second-hits rows) with the current routes vs the truncation-matched identical route: the method's
    in-band signal (W4 -> 1) cut at the record length, and the direct record, both through in-band projection -> burst -> band_v4."""
    import examples.dataset_step2_axisym as ax
    from examples import dsm_assemble_walls as aw
    rec = [m for m in sh.PZT8 if m != 'P1']
    o_cur, _, dt = sh.assemble('P1', ['B'], interact=False, receivers=rec)
    cap = []; orig_w, orig_tt = ax.band_weight_v4, aw.to_time_w
    def grab(*a, **k):
        r = orig_tt(*a, **k); cap.append(r); return r
    ax.band_weight_v4 = lambda f: np.ones_like(np.asarray(f, float)); aw.to_time_w = grab
    try:
        o_raw, _, _ = sh.assemble('P1', ['B'], interact=False, receivers=rec)
    finally:
        ax.band_weight_v4, aw.to_time_w = orig_w, orig_tt
    S, _ = dc.direct_signals(sh.RUNS/'single_P1', sh.RUNS/'healthy_P1_map', rec)
    d = dc.load_records(sh.RUNS/'single_P1'); h = dc.load_records(sh.RUNS/'healthy_P1_map'); n = min(len(d['volt']), len(h['volt']))
    rows = []
    for m in rec:
        x = d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)]
        A = da.bursts_of(o_cur[m]['y'], dt, dc.BURSTS); Pd = direct_route(inband_record(x, dt), dt)
        Py = direct_route(inband_record(np.asarray(o_raw[m]['y'], float)[:n], dt), dt)
        for fc in dc.BURSTS:
            s = S[(m, fc)]; L = len(s); t = (np.arange(L)+1)*dt
            for W in sh.CUM:
                eo = windowed_errors(t, A[fc][:L], s, W, fc); en = windowed_errors(t, Py[fc][:L], Pd[fc][:L], W, fc)
                rows.append(dict(rx=m, fc_kHz=fc/1e3, end_us=W*1e6, old=eo['envelope_relative'], new=en['envelope_relative'],
                                 old_ph=eo['phase_periods'], new_ph=en['phase_periods']))
    (RES/'q1d_route_change.json').write_text(json.dumps(dict(test='Q1d route change, single B no-correction, P1 (report only)', rows=rows), indent=1, default=float))
    for W in sh.CUM:
        rr = [r for r in rows if r['end_us'] == W*1e6 and r['old'] is not None and r['new'] is not None]
        o = np.array([r['old'] for r in rr]); nw = np.array([r['new'] for r in rr]); dd = np.abs(nw-o)
        print(f'{W*1e6:.0f} us: old median {np.median(o):.4f} worst {o.max():.4f} | new median {np.median(nw):.4f} worst {nw.max():.4f} | |change| median {np.median(dd):.4f} max {dd.max():.4f}')
    for fc in dc.BURSTS:
        rr = [r for r in rows if r['end_us'] == 400 and r['fc_kHz'] == fc/1e3 and r['old'] is not None]
        print(f'  400 us {fc/1e3:.0f} kHz: old median {np.median([r["old"] for r in rr]):.4f}, new median {np.median([r["new"] for r in rr]):.4f}')


def h_minphase(n, dt, eps=1e-12):
    """Minimum-phase impulse response with |H| = max(W4, eps) (real cepstrum, N = next_fast_len(8 n)); returns h[:n], tail fraction."""
    from scipy.fft import fft, ifft, next_fast_len
    N = next_fast_len(8*n); f = np.fft.fftfreq(N, dt); L = np.log(np.maximum(band_weight_v4(f), eps))
    c = ifft(L).real; w = np.zeros(N); w[0] = 1.; w[1:(N+1)//2] = 2.
    if N % 2 == 0: w[N//2] = 1.
    h = ifft(np.exp(fft(c*w))).real; E = float(np.sum(h**2))
    return h[:n], float(np.sum(h[n:]**2)/E)


def H_bins(h, dt):
    """DTFT of h (lags l dt) at the assembly bins."""
    H = np.zeros(len(da.BINS), complex); l = np.arange(len(h))*dt
    for a in range(0, len(h), 8192): H += np.exp(-2j*np.pi*np.outer(da.BINS, l[a:a+8192]))@h[a:a+8192]
    return H


def q1e():
    from scipy.signal import fftconvolve
    d = dc.load_records(sh.RUNS/'single_P1'); hh = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(hh['volt']))
    h, tail = h_minphase(n, dt); Hb = H_bins(h, dt); t = (np.arange(n)+1)*dt
    sigs = {f'P1->{m} defect-healthy': d['volt'][:n, d['ids'].index(m)]-hh['volt'][:n, hh['ids'].index(m)] for m in ('P2', 'P5', 'P7')}
    def hann_burst(fc, t0, nc=3):
        u = (t-t0)*fc; return np.where((u >= 0) & (u <= nc), np.sin(2*np.pi*u)*np.sin(np.pi*u/nc)**2, 0.)
    sigs['synthetic pulses'] = hann_burst(60e3, 30e-6)+.5*hann_burst(250e3, 200e-6)
    gd = {}
    for fc in dc.BURSTS:                                       # energy-weighted group delay of h_mp over the burst band
        ff = np.linspace(.2*fc, 1.8*fc, 801); ph = np.unwrap(np.angle(np.exp(-2j*np.pi*np.outer(ff, np.arange(n)*dt))@h))
        S = (np.sinc((ff-fc)/fc*5/2)**2)*band_weight_v4(ff)**2; tg = -np.gradient(ph, 2*np.pi*ff); gd[fc/1e3] = float(np.sum(S*tg)/np.sum(S)*1e6)
    rows = []
    for nm, x in sigs.items():
        X = np.zeros(len(da.BINS), complex)
        for a in range(0, n, 8192): X += np.exp(-2j*np.pi*np.outer(da.BINS, t[a:a+8192]))@x[a:a+8192]
        A = da.bursts_of(dmm.synth(Hb*X, da.BINS, da.PERIOD, t, dt), dt, dc.BURSTS)
        B = {fc: fftconvolve(b, h)[:n] for fc, b in bursts(x, dt, list(dc.BURSTS)).items()}
        for fc in dc.BURSTS:
            a, b = A[fc][:n], B[fc][:n]; E = float(np.sum(b**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc); F = float(np.sum((w*b)**2)/E)
                e = sh.slice_errors(t, a, b, wa, wb, fc); l2 = float(np.linalg.norm(w*(a-b))/max(np.linalg.norm(w*b), 1e-300))
                rows.append(dict(signal=nm, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=F, l2=l2, **e,
                                 counted=F >= .02, passed=bool(e['envelope'] is not None and e['envelope'] < 1e-3 and l2 < 1e-3)))
    C = [r for r in rows if r['counted']]
    per_fc = {fc/1e3: dict(worst_l2=max(r['l2'] for r in C if r['fc_kHz'] == fc/1e3), worst_env=max(r['envelope'] for r in C if r['fc_kHz'] == fc/1e3)) for fc in dc.BURSTS}
    res = dict(test='Q1e causal (minimum-phase W4) route, proposal check (limit 1e-3)', h_tail_beyond_record=tail, group_delay_us=gd,
               counted=len(C), failed=[r for r in C if not r['passed']], per_fc=per_fc, passed=all(r['passed'] for r in C), rows=rows)
    (RES/'q1e_causal_route.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(dict(tail=tail, group_delay_us=gd, counted=len(C), failed=len(res['failed']), per_fc=per_fc, passed=res['passed']), indent=1, default=float))
    return res


def q1f():
    from scipy.signal import fftconvolve
    d = dc.load_records(sh.RUNS/'single_P1'); hh = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(hh['volt']))
    h, _ = h_minphase(n, dt); t = (np.arange(n)+1)*dt; lag = np.arange(n)*dt
    tap = np.where(lag < 300e-6, 1., np.where(lag > 420e-6, 0., .5*(1+np.cos(np.pi*(lag-300e-6)/120e-6)))); h = h*tap
    Hb = H_bins(h, dt); fo = np.arange(1e3, 20.01e3, 250.); Ho = np.abs(np.exp(-2j*np.pi*np.outer(fo, lag))@h)
    dev = float(np.max(np.abs(np.abs(Hb)-band_weight_v4(da.BINS))))
    sigs = {f'P1->{m} defect-healthy': d['volt'][:n, d['ids'].index(m)]-hh['volt'][:n, hh['ids'].index(m)] for m in ('P2', 'P5', 'P7')}
    def hann_burst(fc, t0, nc=3):
        u = (t-t0)*fc; return np.where((u >= 0) & (u <= nc), np.sin(2*np.pi*u)*np.sin(np.pi*u/nc)**2, 0.)
    sigs['synthetic pulses'] = hann_burst(60e3, 30e-6)+.5*hann_burst(250e3, 200e-6)
    rows = []
    for nm, x in sigs.items():
        X = np.zeros(len(da.BINS), complex)
        for a in range(0, n, 8192): X += np.exp(-2j*np.pi*np.outer(da.BINS, t[a:a+8192]))@x[a:a+8192]
        A = da.bursts_of(dmm.synth(Hb*X, da.BINS, da.PERIOD, t, dt), dt, dc.BURSTS)
        B = {fc: fftconvolve(b, h)[:n] for fc, b in bursts(x, dt, list(dc.BURSTS)).items()}
        for fc in dc.BURSTS:
            a, b = A[fc][:n], B[fc][:n]; E = float(np.sum(b**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc); F = float(np.sum((w*b)**2)/E)
                e = sh.slice_errors(t, a, b, wa, wb, fc); l2 = float(np.linalg.norm(w*(a-b))/max(np.linalg.norm(w*b), 1e-300))
                rows.append(dict(signal=nm, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=F, l2=l2, **e,
                                 counted=F >= .02, passed=bool(e['envelope'] is not None and e['envelope'] < 1e-3 and l2 < 1e-3)))
    C = [r for r in rows if r['counted']]
    per_fc = {fc/1e3: dict(worst_l2=max(r['l2'] for r in C if r['fc_kHz'] == fc/1e3), worst_env=max(r['envelope'] for r in C if r['fc_kHz'] == fc/1e3)) for fc in dc.BURSTS}
    res = dict(test='Q1f tapered minimum-phase route, proposal check (limit 1e-3)', out_of_band_max=float(Ho.max()),
               out_of_band_at_kHz={f'{a/1e3:g}': float(b) for a, b in zip(fo[::8], Ho[::8])}, inband_dev=dev,
               counted=len(C), failed=[r for r in C if not r['passed']], per_fc=per_fc, passed=all(r['passed'] for r in C), rows=rows)
    (RES/'q1f_tapered_causal_route.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ('rows',)}, indent=1, default=float)[:3500])
    return res

if __name__ == '__main__':
    {'q1': q1, 'q1b': q1b, 'q1c': q1c, 'q2': q2, 'q1d': q1d, 'q1e': q1e, 'q1f': q1f}[sys.argv[1]]()
