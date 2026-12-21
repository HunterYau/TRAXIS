"""DSM assembly with the wall correction and defect-defect interaction (stage 4d / 4e; NEW, extends examples.dsm_assemble).

Outgoing waves of every recess s satisfy b_s = T (a_s + sum_r [M_{r->s} + G_{r->s}] b_r), with a_s the healthy incident field
(map fit; it already contains the healthy edge reflections), M the wall matrices (examples.dsm_wall_tables, M_{s->s}
the self term) and G the free-space translation between two recesses (traxis.dsm_walls.direct_translation, Graf).
The receiver maps (healthy, charge-driven) already contain the edges, so the pairing is unchanged:
    V_m^sc = sum_s P(b_s, g_m at s) - V_m^{h,(a)} (*) sum_s P(b_s, g_a at s).
Solved as a Neumann series on the 900 us period with a time truncation after every operator:
  * main term: b_s^0 = T a_s with the early / late map split of dsm_assemble (unchanged; W4 at synthesis);
  * wall / interaction terms start from W4 a_s (W4 applied first so every intermediate is smooth in f) and use
    Pi: keep t in [-40 us, t0], cos^2 taper over [t0, t0 + 20 us] (and [-60, -40] us), zero elsewhere;
    db^{k+1}_s = Pi T Pi sum_r (M + G)_{r->s} db^k_r. Content cut at t0 reaches a receiver after t0 + t_min > the
    window, and nothing included can wrap: t0 + 20 us + the longest included path delay < 900 us - 40 us
    (path limits in examples.dsm_wall_tables);
  * the Neumann sum stops when the increment is < 1e-8 of the total (or 30 iterations).
"""
import math
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da

PERIOD = da.PERIOD; BINS = da.BINS; WALLS = Path('outputs/dsm/walls')


# ------------------------------------------------------------------------------------------------------------ time ops
class Trunc:
    """Pi on bin arrays (bins, ...): band-limited periodic signal on N points of the 900 us period, times a window, back."""

    def __init__(self, t0, taper=20e-6, neg=40e-6, N=2048):
        self.k = np.rint(BINS*PERIOD).astype(int); self.N = N; t = np.arange(N)*PERIOD/N
        ts = np.where(t < PERIOD/2, t, t-PERIOD)                    # signed time
        w = np.zeros(N)
        w[(ts >= -neg) & (ts <= t0)] = 1.
        m = (ts > t0) & (ts < t0+taper); w[m] = np.cos(.5*np.pi*(ts[m]-t0)/taper)**2
        m = (ts < -neg) & (ts > -neg-taper); w[m] = np.cos(.5*np.pi*(-neg-ts[m])/taper)**2
        self.w = w; self.t0 = t0

    def __call__(self, X):
        from scipy.fft import irfft, rfft
        X = np.asarray(X); sh = X.shape; Y = X.reshape(sh[0], -1)
        F = np.zeros((self.N//2+1, Y.shape[1]), complex); F[self.k] = Y
        x = irfft(F, n=self.N, axis=0)*self.w[:, None]
        return rfft(x, axis=0)[self.k].reshape(sh)


# ------------------------------------------------------------------------------------------------------------ operators
def wall_matrices(plate, src, rec):
    """[M_bin (nT+1, 2, 3, nT+1, 2, 3)] for all bins (from examples.dsm_wall_tables)."""
    d = WALLS/f'{plate}_{src}_{rec}'; out = []
    for b in range(len(BINS)):
        p = d/f'M_{b:03d}.npy'
        if not p.exists(): raise FileNotFoundError(f'wall matrix missing: {p}')
        out.append(np.load(p))
    return out


def wave_k(dt):
    """k (bins, 3) of S0, A0, SH0 (cached)."""
    from traxis import dsm_method as dmm
    p = da.FITS/f'k_{dt:.6e}.npy'
    if p.exists(): return np.load(p)
    pc = dmm.plate_cells(); k = np.array([dmm.Waves(pc, f, dt).k.real for f in BINS]); da.FITS.mkdir(parents=True, exist_ok=True); np.save(p, k)
    return k


def graf_ops(src, rec, kk, nT):
    """[G_bin (nT+1, 2, 3, nT+1, 2, 3)] free-space src -> rec (no coupling between waves)."""
    from traxis import dsm_walls as dw
    out = []
    for b in range(len(BINS)):
        n = nT[b]; g = dw.direct_translation(src, rec, kk[b], n); G = np.zeros((n+1, 2, 3, n+1, 2, 3), complex)
        for i in range(3): G[:, :, i, :, :, i] = g[i]
        out.append(G)
    return out


def apply_op(ops, x):
    """y[b] = ops[b] . x[b] on the leading orders (x, y: (bins, NMAX+1, 2, 3))."""
    y = np.zeros_like(x)
    for b, O in enumerate(ops):
        n = O.shape[0]; y[b, :n] = np.tensordot(O, x[b, :n], axes=3)
    return y


# ------------------------------------------------------------------------------------------------------------ driver
def assemble_walls(tx_run, rx_runs, sites, centres, T, CW, *, plate, t_split, steps, receivers, walls=True, interact=True,
                   t0=300e-6, inc_run=None, wall_sites=None, log=None, tol=1e-8, maxit=30):
    """Assembly for one or more recesses with optional wall and interaction terms. sites: map groups; centres: their centres
    (m); wall_sites: the names of the wall tables per site (default = sites). Returns {m: dict(y, ...)} and info."""
    from examples.dataset_step2_axisym import band_weight_v4
    W4 = band_weight_v4(BINS)[:, None, None, None]; dt = tx_run['dt']; Pi = Trunc(t0)
    wall_sites = wall_sites or sites
    inc = {s: da.fit_position(inc_run or tx_run, s, c, t_split=t_split, log=log) for s, c in zip(sites, centres)}
    gA = {s: da.fit_position(tx_run, s, c, charge=True, t_split=t_split, log=log) for s, c in zip(sites, centres)}
    gm = {m: {s: da.fit_position(rx_runs[m], s, c, charge=True, t_split=t_split, log=log) for s, c in zip(sites, centres)} for m in receivers}
    # main terms (as dsm_assemble)
    Pm = {m: 0. for m in receivers}; Ps = 0.
    for s in sites:
        bsc = da.scatter(T, inc[s]['coef']); Ps = Ps+W4[:, 0, 0, 0]*da.pairs_split(CW, bsc, gA[s]['coef'])
        for m in receivers: Pm[m] = Pm[m]+W4[:, 0, 0, 0]*da.pairs_split(CW, bsc, gm[m][s]['coef'])
    # coupled terms
    nT = [max([n for n in range(T.shape[1]) if np.any(T[b, n])]) for b in range(len(BINS))]
    ops = {}
    for s, ws in zip(sites, wall_sites):
        for r, wr in zip(sites, wall_sites):
            O = None
            if walls: O = wall_matrices(plate, ws, wr)
            if s != r and interact:
                c_s, c_r = centres[sites.index(s)], centres[sites.index(r)]
                G = graf_ops(c_s, c_r, wave_k(dt), [o.shape[0]-1 for o in O] if O is not None else nT)
                O = G if O is None else [a+g for a, g in zip(O, G)]
            if O is not None: ops[(s, r)] = O
    info = dict(iterations=0, increments=[], ops=sorted(f'{s}->{r}' for s, r in ops))
    tot = {s: np.zeros(inc[s]['coef'].shape[:1]+inc[s]['coef'].shape[2:], complex) for s in sites}
    if ops:
        db = {s: Pi(da.scatter(T, (W4*inc[s]['coef'].sum(1))[:, None])[:, 0]) for s in sites}     # b^0 (W4 first), truncated
        ref = max(np.linalg.norm(db[s]) for s in sites)
        for it in range(maxit):
            new = {}
            for r in sites:
                a = sum(apply_op(ops[(s, r)], db[s]) for s in sites if (s, r) in ops)
                if isinstance(a, int): continue
                new[r] = Pi(da.scatter(T, Pi(a)[:, None])[:, 0])
            for r in sites:
                if r not in new: new[r] = np.zeros_like(db[r])
                tot[r] += new[r]
            inc_n = max(np.linalg.norm(new[r]) for r in sites)/max(ref, 1e-300); info['increments'].append(float(inc_n))
            db = new; info['iterations'] = it+1
            if log: log(f'    coupled iteration {it+1}: increment {inc_n:.2e}')
            if inc_n < tol: break
        for s in sites:
            Ps = Ps+da.pair(CW, tot[s], gA[s]['coef'].sum(1))
            for m in receivers: Pm[m] = Pm[m]+da.pair(CW, tot[s], gm[m][s]['coef'].sum(1))
    out = {}
    for m in receivers:
        v = tx_run['volt'][:, tx_run['ids'].index(m)]
        y, parts = to_time_w(Pm[m], Ps, v, dt, steps); out[m] = dict(y=y, **parts)
    return out, info


def to_time_w(Pm, Ps, v_h_ma, dt, steps):
    """As dsm_assemble.to_time with the weight already applied (W4 inside Pm, Ps)."""
    from scipy.signal import fftconvolve
    from traxis import dsm_method as dmm
    t = (np.arange(steps)+1)*dt
    y_main = dmm.synth(Pm, BINS, PERIOD, t, dt); rho = dmm.synth(Ps, BINS, PERIOD, np.arange(steps)*dt, dt)
    y_self = fftconvolve(rho, np.asarray(v_h_ma, float)[:steps])[:steps]
    return y_main-y_self, dict(main=y_main, self=y_self)
