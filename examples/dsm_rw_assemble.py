"""Stage 6 ray walls, Part 2: single recess B with wall rounds, on a bin grid, compared with the Stage 3 direct runs.

Rounds (wall part set S of 'one' / 'cray' / 'cconv' from examples.dsm_rw_walls):
    b^0 = T a                        (a: incident map fit at B, both time parts)
    a^j = M_S b^(j-1),  b^j = T a^j  (j = 1 .. K_w), optionally b^j <- Pi b^j (time window on the grid period)
Received: main term (dsm_assemble early / late pairing) + sum_j pair(b^j, g_m) (g_m: receiver map fit at B, both parts);
self term likewise with the transmitter's charge fit. Processing P1b: R x spectra -> synthesis on the grid period ->
5-cycle bursts -> h5b; direct: (defect - healthy) impulse record -> bursts -> h5b.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_causal_band5 as c5, dsm_stage6 as s6, dsm_stage6_second_hits as sh

RES = Path('docs/research-results/dsm/stage6/ray_walls'); VERSION = 'rw-assemble-1'
C_S0 = 5400.; R_RIM = .020; R_PZT = 3.5e-3


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ------------------------------------------------------------------------------------------------------------ grids
def period_of(grid): return {'g900': da.PERIOD, 'g1800': 2*da.PERIOD}[grid]


def inputs(grid, tx, shift_mm=None):
    """Per-bin inputs on the grid: freqs, T, CW, k, inc (B, both parts), G[m] (receivers), Gs (self)."""
    from examples import dsm_assemble_walls as aw, dsm_interact2 as i2, dsm_rw_walls as rw
    rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']; rx = [m for m in sh.PZT8 if m != tx]
    T9, _ = da.load_table(); CW9 = da.W_table(dt); k9 = aw.wave_k(dt)
    inc9 = i2.tx_fit(tx, 'B', charge=False, shift_mm=shift_mm)['coef']
    G9 = {m: i2.site_fit(m, 'B', charge=True, shift_mm=shift_mm)['coef'] for m in rx}; Gs9 = i2.tx_fit(tx, 'B', charge=True, shift_mm=shift_mm)['coef']
    F9 = np.asarray(da.BINS, float)
    if grid == 'g900': return dict(f=F9, T=T9, CW=CW9, k=k9, inc=inc9, G=G9, Gs=Gs9, rx=rx, rh=rh, dt=dt)
    if shift_mm is not None: raise NotImplementedError('shifted fits on the 1800 us grid')
    from examples import dsm_grid1800 as g
    F = rw.grid_freqs('g1800'); mids = g.mid_sets()                     # [(freqs, label-dependent loaders)]
    have = np.concatenate([F9]+[m['f'] for m in mids]); miss = [f for f in F if not np.any(np.abs(have-f) < 1e-3)]
    if miss: raise RuntimeError(f'g1800 inputs missing at {len(miss)} frequencies ({miss[0]:.0f} .. {miss[-1]:.0f} Hz)')
    parts = [dict(f=F9, T=T9, CW=CW9, k=k9, inc=inc9, G=G9, Gs=Gs9)]
    for m in mids: parts.append(m['load'](tx, dt))
    allf = np.concatenate([p['f'] for p in parts]); o = np.argsort(allf); allf = allf[o]
    keep = np.r_[True, np.diff(allf) > 1e-3]
    cat = lambda key: np.concatenate([p[key] for p in parts])[o][keep]
    out = dict(f=allf[keep], T=cat('T'), CW=cat('CW'), k=cat('k'), inc=cat('inc'), rx=rx, rh=rh, dt=dt,
               G={m: np.concatenate([p['G'][m] for p in parts])[o][keep] for m in rx}, Gs=cat('Gs'))
    if len(out['f']) != len(F) or np.abs(out['f']-F).max() > 1e-3: raise RuntimeError('g1800 grid assembly mismatch')
    return out


# ------------------------------------------------------------------------------------------------------------ time window
class Pi:
    """Keep [-neg, t0] on the grid period (cos^2 tapers of length `taper`), applied to bin arrays (bins, ...)."""

    def __init__(self, f, period, t0=420e-6, taper=20e-6, neg=40e-6, dt=.25e-6):
        self.k = np.rint(np.asarray(f)*period).astype(int); self.N = int(2**math.ceil(math.log2(period/dt)))
        t = np.arange(self.N)*period/self.N; ts = np.where(t < period/2, t, t-period); w = np.zeros(self.N)
        w[(ts >= -neg) & (ts <= t0)] = 1.
        m = (ts > t0) & (ts < t0+taper); w[m] = np.cos(.5*np.pi*(ts[m]-t0)/taper)**2
        m = (ts < -neg) & (ts > -neg-taper); w[m] = np.cos(.5*np.pi*(-neg-ts[m])/taper)**2
        self.w = w
        if self.k.max() >= self.N//2: raise ValueError('window grid too coarse')

    def __call__(self, X):
        from scipy.fft import irfft, rfft
        X = np.asarray(X); sh_ = X.shape; Y = X.reshape(sh_[0], -1)
        F = np.zeros((self.N//2+1, Y.shape[1]), complex); F[self.k] = Y
        return rfft(irfft(F, n=self.N, axis=0)*self.w[:, None], axis=0)[self.k].reshape(sh_)


# ------------------------------------------------------------------------------------------------------------ rounds
def wall_tmin(tx, m, j):
    """Earliest arrival (S0 bound, rim to rim, PZT radius) of j wall bounces: tx -> B, j x (B -> nearest edge -> B), B -> m."""
    B = np.array(sh.REC500['B'], float)/1e3; P = lambda q: np.array(sh.PZT8[q], float)/1e3
    e = min(B[0], B[1], .5-B[0], .5-B[1])
    return ((np.linalg.norm(P(tx)-B)-R_RIM-R_PZT)+j*2*(e-R_RIM)+(np.linalg.norm(B-P(m))-R_RIM-R_PZT))/C_S0


def K_wall(tx, receivers, t_end=410e-6):
    return max(j for j in range(40) if min(wall_tmin(tx, m, j) for m in receivers) <= t_end)


def wall_ops(grid, f, parts, src='B', rec='B', loader=None):
    from examples import dsm_rw_walls as rw
    out = []
    for ff in f:
        z = (loader or rw.load_parts)(grid, src, rec, ff); out.append(sum(z[p] for p in parts) if parts else None)
    return out


def assemble(grid, tx, *, parts, K=None, pi=None, inp=None, wall_loader=None, log=print):
    """Spectra: P[m] = dict(main, rounds (K+1, nb)), Ps likewise. parts: wall parts in the operator (empty: no walls)."""
    inp = inp or inputs(grid, tx); f = inp['f']; T = inp['T']; CW = inp['CW']; rx = inp['rx']; nb = len(f)
    K = K_wall(tx, rx) if K is None else K; t0 = time.time()
    bsc = da.scatter(T, inp['inc'])
    main = {m: da.pairs_split(CW, bsc, inp['G'][m]) for m in rx}; mains = da.pairs_split(CW, bsc, inp['Gs'])
    G1 = {m: inp['G'][m].sum(1) for m in rx}; Gs1 = inp['Gs'].sum(1)
    rounds = {m: np.zeros((K+1, nb), complex) for m in rx}; rs = np.zeros((K+1, nb), complex)
    if parts:
        Ms = wall_ops(grid, f, parts, loader=wall_loader); P_ = Pi(f, period_of(grid), **(pi or {})) if pi is not None else None
        b = da.scatter(T, inp['inc'].sum(1)[:, None])[:, 0]
        if P_ is not None: b = P_(b)
        for j in range(1, K+1):
            a = np.zeros_like(b)
            for q, M in enumerate(Ms):
                n = M.shape[0]-1; a[q, :n+1] = np.einsum('mfinge,nge->mfi', M, b[q, :n+1])
            b = da.scatter(T, a[:, None])[:, 0]
            if P_ is not None: b = P_(b)
            for m in rx: rounds[m][j] = da.pair(CW, b, G1[m])
            rs[j] = da.pair(CW, b, Gs1)
        log(f'  {grid} {tx} parts {parts} K {K} pi {pi is not None}: {time.time()-t0:.0f} s')
    return dict(f=f, main=main, mains=mains, rounds=rounds, rs=rs, K=K, inp=inp)


def signals(A, grid, rounds=None, extra=None, freqs=None):
    """Processed method signals {(m, fc): y} (P1b method route) from the spectra; rounds: list of wall rounds to include."""
    from scipy.signal import fftconvolve
    from traxis import dsm_method as dmm
    inp = A['inp']; f = A['f']; R = c5.R_window(f); rh = inp['rh']; dt = inp['dt']; n = len(rh['volt'])
    t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; per = period_of(grid); out = {}
    rr = list(range(1, A['K']+1)) if rounds is None else list(rounds)
    Ps = A['mains']+sum((A['rs'][j] for j in rr), 0.)
    rho = dmm.synth(R*Ps, f, per, ts, dt)
    for m in inp['rx']:
        X = A['main'][m]+sum((A['rounds'][m][j] for j in rr), 0.)
        y = dmm.synth(R*X, f, per, t, dt)-fftconvolve(rho, np.asarray(rh['volt'][:, rh['ids'].index(m)], float))[:n]
        for fc, z in c5.direct_b(y, dt, freqs or c5.BURSTS).items(): out[(m, fc)] = z
    return out


# ------------------------------------------------------------------------------------------------------------ comparison
def direct(tx, receivers, freqs=None, defect='single'):
    """P1b direct route: (defect - healthy) impulse record -> bursts -> h5b. Returns ({(m, fc): s}, dt)."""
    from examples import dsm_compare as dc
    d = dc.load_records(sh.RUNS/f'{defect}_{tx}'); h = dc.load_records(sh.RUNS/f'healthy_{tx}_map'); n = min(len(d['volt']), len(h['volt']))
    if d['dt'] != h['dt'] or d['ids'] != h['ids']: raise RuntimeError('defect / healthy records do not pair')
    out = {}
    for m in receivers:
        x = d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)]
        for fc, y in c5.direct_b(x, d['dt'], freqs or c5.BURSTS).items(): out[(m, fc)] = y
    return out, d['dt']


def rows(sig, D, dt, tx, receivers, label):
    from traxis.mesh_pass_metrics import end_window, windowed_errors
    out = []
    for m in receivers:
        tm = sh.timing(tx, m, ['B'])
        for fc in c5.BURSTS:
            s = D[(m, fc)]; y = sig[(m, fc)][:len(s)]; t = (np.arange(len(s))+1)*dt; E = float(np.sum(s**2))
            r = dict(case=label, tx=tx, rx=m, fc_kHz=fc/1e3, t2_us=tm['t2']*1e6, cum={}, slc={})
            for W in sh.CUM:
                e = windowed_errors(t, y, s, W, fc); w = end_window(t, W, 1/fc)
                r['cum'][f'{W*1e6:.0f}'] = dict(W_us=W*1e6, envelope=None if e['envelope_relative'] is None else float(e['envelope_relative']),
                                                phase_periods=None if e['phase_periods'] is None else float(e['phase_periods']),
                                                F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(s[t <= W])))
            for a, b in sh.SLICES:
                e = sh.slice_errors(t, y, s, a, b, fc); w = sh.slice_weight(t, a, b, fc)
                r['slc'][f'{a*1e6:.0f}-{b*1e6:.0f}'] = dict(**e, F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(w*s)))
            out.append(r)
    return out


def summary(rr):
    sh.judge(rr); sm = {}
    for k in [f'{W*1e6:.0f}' for W in sh.CUM]:
        C = [r['cum'][k] for r in rr if r['cum'][k]['counted']]
        sm[f'cum {k}'] = dict(counted=len(C), of=len(rr), passed=sum(q['passed'] for q in C), all_passed=bool(C) and all(q['passed'] for q in C),
                              worst_envelope=max((q['envelope'] for q in C), default=None), worst_phase=max((q['phase_periods'] for q in C), default=None),
                              median_envelope=float(np.median([q['envelope'] for q in C])) if C else None)
    for k in [f'{a*1e6:.0f}-{b*1e6:.0f}' for a, b in sh.SLICES]:
        C = [r['slc'][k] for r in rr if r['slc'][k]['counted']]
        sm[f'slice {k}'] = dict(counted=len(C), passed=sum(q['passed'] for q in C), worst_envelope=max((q['envelope'] for q in C), default=None),
                                worst_phase=max((q['phase_periods'] for q in C), default=None))
    by = {}
    for r in rr:
        q = r['cum']['400']
        if q['counted']: by.setdefault(f"{r['fc_kHz']:g}", []).append(q['envelope'])
    sm['by_freq_400'] = {k: dict(worst=max(v), median=float(np.median(v)), n=len(v)) for k, v in by.items()}
    return sm


# ------------------------------------------------------------------------------------------------------------ Part 2 checks
def wall_round_signals(A, grid, freqs=None):
    """Processed wall-round signals y[m][j][fc] (j = 1 .. K; P1b method route, self-term subtraction of the same round)."""
    from scipy.signal import fftconvolve
    from traxis import dsm_method as dmm
    inp = A['inp']; f = A['f']; R = c5.R_window(f); rh = inp['rh']; dt = inp['dt']; n = len(rh['volt'])
    t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; per = period_of(grid); out = {m: {} for m in inp['rx']}
    for j in range(1, A['K']+1):
        rho = dmm.synth(R*A['rs'][j], f, per, ts, dt)
        for m in inp['rx']:
            y = dmm.synth(R*A['rounds'][m][j], f, per, t, dt)-fftconvolve(rho, np.asarray(rh['volt'][:, rh['ids'].index(m)], float))[:n]
            out[m][j] = c5.direct_b(y, dt, freqs or c5.BURSTS)
    return out, t


def check_W1(grid, tx, parts, inp, pi=None):
    """Pi cut vs uncut, K_w = 1 and 2: ||y_cut - y_uncut|| / ||y_uncut|| in 0-400 us (wall rounds only, processed)."""
    pi = {} if pi is None else pi; res = {}
    for K in (1, 2):
        Ac = assemble(grid, tx, parts=parts, K=K, pi=pi, inp=inp); Au = assemble(grid, tx, parts=parts, K=K, pi=None, inp=inp)
        yc, t = wall_round_signals(Ac, grid); yu, _ = wall_round_signals(Au, grid); W = t <= 400e-6
        for m in yc:
            for fc in c5.BURSTS:
                a = sum(yc[m][j][fc] for j in yc[m]); b = sum(yu[m][j][fc] for j in yu[m])
                res[f'K{K}_{m}_{fc/1e3:g}'] = float(np.linalg.norm((a-b)[W])/max(np.linalg.norm(b[W]), 1e-300))
    worst = max(res.values())
    return dict(rows=res, worst=worst, passed=bool(np.isfinite(worst) and worst <= 1e-3))


def check_W2_K5(A, grid, tx):
    """W2: per-round content before wall_tmin(j) - 10 us (summed over rounds) / ||all rounds|| in 0-400 us (<= 1e-3), and the
    raw (R-weighted, unprocessed) all-round wall signal in the last 300 us of the period / its peak (<= 1e-4).
    K5: last round / all rounds in 0-400 us (<= 1e-3). Also ||b^j|| / ||b^0|| is not available here (see assemble log)."""
    from traxis import dsm_method as dmm
    y, t = wall_round_signals(A, grid); W = t <= 400e-6; K = A['K']; w2 = {}; k5 = {}
    for m in y:
        for fc in c5.BURSTS:
            tot = sum(y[m][j][fc] for j in y[m]); ref = max(np.linalg.norm(tot[W]), 1e-300)
            w2[f'{m}_{fc/1e3:g}'] = float(sum(np.linalg.norm(y[m][j][fc][t < wall_tmin(tx, m, j)-10e-6]) for j in y[m])/ref)
            k5[f'{m}_{fc/1e3:g}'] = float(np.linalg.norm(y[m][K][fc][W])/ref)
    f = A['f']; R = c5.R_window(f); per = period_of(grid); dt = A['inp']['dt']; tt = np.arange(int(round(per/dt)))*dt; raw = {}
    for m in A['rounds']:
        x = dmm.synth(R*A['rounds'][m][1:].sum(0), f, per, tt, dt); raw[m] = float(np.abs(x[tt >= per-300e-6]).max()/max(np.abs(x).max(), 1e-300))
    out = dict(W2_rows=w2, W2_worst=max(w2.values()), W2_raw_end=raw, W2_raw_end_worst=max(raw.values()), K5_rows=k5, K5_worst=max(k5.values()))
    out['W2_passed'] = bool(out['W2_worst'] <= 1e-3 and out['W2_raw_end_worst'] <= 1e-4); out['K5_passed'] = bool(out['K5_worst'] <= 1e-3)
    return out


def check_K6(grid, f, parts, t_min=.230/C_S0-10e-6, neg=200e-6, loader=None):
    """K6: kernel entries of M (sum of parts and each part) x R synthesized on the grid period; energy in the pre-arrival
    region [0, t_min) and, on the periodic grid, the negative times [-neg, 0) = [P - neg, P), against the total (<= 1e-4)."""
    from examples import dsm_rw_walls as rw
    per = period_of(grid); R = c5.R_window(f); dt = .25e-6; tt = np.arange(int(round(per/dt)))*dt
    pre = (tt < t_min) | (tt >= per-neg); lit = tt < t_min
    nmax = 0; Ms = []
    for ff in f:
        z = (loader or rw.load_parts)(grid, 'B', 'B', ff); Ms.append(z); nmax = max(nmax, z['one'].shape[0]-1)
    out = {}
    for lab in list(parts)+['sum']:
        X = np.zeros((len(f), nmax+1, 2, 3, nmax+1, 2, 3), complex)
        for b, z in enumerate(Ms):
            M = sum(z[p] for p in parts) if lab == 'sum' else z[lab]; n = M.shape[0]
            X[b, :n, :, :, :n] = M
        Xf = X.reshape(len(f), -1); keep = np.abs(Xf).max(0) > 0; Xf = Xf[:, keep]
        E = np.zeros(Xf.shape[1]); Ep = np.zeros(Xf.shape[1]); El = np.zeros(Xf.shape[1])
        for c0 in range(0, Xf.shape[1], 256):
            x = _synth_cols(R[:, None]*Xf[:, c0:c0+256], f, per, tt)
            e = np.abs(x)**2; E[c0:c0+256] = e.sum(0); Ep[c0:c0+256] = e[pre].sum(0); El[c0:c0+256] = e[lit].sum(0)
        sig = E >= 1e-3*E.max()
        out[lab] = dict(pre_fraction=float(Ep.sum()/E.sum()), literal_fraction=float(El.sum()/E.sum()),
                        worst_entry_pre=float((Ep[sig]/E[sig]).max()), entries=int(len(E)), significant=int(sig.sum()))
    out['passed'] = bool(all(v['pre_fraction'] <= 1e-4 for k, v in out.items() if isinstance(v, dict)))
    return out


def _synth_cols(X, f, per, tt):
    """Real periodic signal Re sum_k X_k e^{i w_k t} at the uniform times tt (= j per / len(tt)); scale-free (K6 uses
    energy fractions only)."""
    k = np.rint(np.asarray(f)*per).astype(int); N = len(tt)
    F = np.zeros((N, X.shape[1]), complex); F[k] = X
    return 2*np.real(np.fft.ifft(F, axis=0))*N/per
