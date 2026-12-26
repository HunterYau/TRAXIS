"""Steps 3 and 4: one plate with one or two recesses and all 8 transmitters, low memory. Method L2 unchanged (same formulas, masks, margins,
window, bounce rule); only the bookkeeping differs:

  - fit tables are read per frequency block and freed; fits are kept as complex64 up to the largest order in use
  - wall operators are stored matrices (30-80 MB per pair), built one at a time (dsm_wall_lean) or read from the cache
  - the interaction is one stored complex64 matrix per bin instead of a linear solve at every bounce
  - bounces are summed as spectra; signals are made one transmitter at a time and only their norms are kept until the end
"""
import json
import sys
import time

import numpy as np
import psutil

from examples import dsm_assemble as da, dsm_dataset_json as dj, dsm_fast_signals as fs, dsm_full_method as fm, dsm_interact_masked as im, dsm_later_bounces as lb, dsm_plate_fast as pf, dsm_plate_run as pr, dsm_ram as ram, dsm_rw_assemble as ra

ALL = tuple(pr.ALL); GB = 2.**30


class Clock:
    def __init__(self): self.t = {}; self.m = {}; self.c = time.process_time(); self.w = time.time()

    def __call__(self, k):
        c = time.process_time(); self.t[k] = self.t.get(k, 0.)+c-self.c; self.c = c; x = psutil.Process().memory_info(); self.m[k] = (round(x.rss/GB, 3), round(ram.peak_gb(), 3), round(getattr(x, 'peak_pagefile', 0)/GB, 3))


# ------------------------------------------------------------------------------------------------------------ interaction, any pair of recesses
def _translate(K, d, N):
    """(nb, 3, N+1, 2, N+1, 2) as dsm_interact_masked.translations for a displacement d."""
    from scipy.special import hankel2
    from traxis import dsm_walls as dw
    rho, ph = np.hypot(*d), np.arctan2(d[1], d[0]); q = np.arange(2*N+1); nu = np.arange(-N, N+1); idx = nu[None, :]-nu[:, None]+2*N; G = np.zeros((len(K), 3, N+1, 2, N+1, 2), complex)
    for i in range(3):
        H = hankel2(q[None, :], K[:, i:i+1]*rho); H = np.concatenate([(H*(-1.)**q)[:, :0:-1], H], 1)*np.exp(1j*np.arange(-2*N, 2*N+1)*ph)
        G[:, i] = (dw._from_exp(i, N).reshape(-1, 2*N+1)@H[:, idx]@dw._to_exp(i, N).reshape(2*N+1, -1)).reshape(len(K), N+1, 2, N+1, 2)
    return G


class Dress:
    """b = dress(y) of fm.Dress for sites {name: dict(pos, a, T, nT)}; y {name: (nb, C, No, 2, 3)}."""

    def __init__(self, S, K, No, margin=fm.M_INT):
        from scipy.special import jv
        self.S = S; self.names = list(S); self.No = No; self.T = {s: v['T'][:, :No] for s, v in S.items()}; self.R = None; self.rho = 0.
        if len(S) == 1: return
        nb = len(K); o = np.arange(da.NMAX+1); self.Tc = {s: im.decay_clean(v['T']*(o[None, :, None, None] <= v['nT'][:, None, None, None]), K, v['a'])[:, :No] for s, v in S.items()}
        self.w = {s: lb.weights(K, margin, a=v['a'])[:, :No] for s, v in S.items()}; N = No-1; m = 6*No; a, b = self.names; self.R = []; n = np.arange(No)
        for lo in range(0, nb, 8):
            q = slice(lo, min(lo+8, nb)); k = K[q]; nq = len(k); X = np.zeros((nq, 2*m, 2*m), complex); J = {s: np.where(self.w[s][q] > 0, jv(n[None, :, None], k[:, None, :]*S[s]['a']), 0.) for s in S}
            for x, (s, r) in enumerate(((a, b), (b, a))):
                g = _translate(k, np.asarray(S[r]['pos'])-np.asarray(S[s]['pos']), N); sq = np.sqrt(self.w[s][q]); inv = np.where(J[s] != 0, 1/np.where(J[s] != 0, J[s], 1.), 0.); TT = sq[:, :, :, None]*self.Tc[s][q]*(sq*inv)[:, :, None, :]
                Y = np.zeros((nq, No, 2, 3, No, 2, 3), complex)
                for j in range(3): Y[:, :, :, j] = (g[:, j]*J[r][:, :, j][:, :, None, None, None])[..., None]*TT[:, None, None, :, None, j, :]
                i, l = self.names.index(r), self.names.index(s); X[:, i*m:(i+1)*m, l*m:(l+1)*m] = Y.reshape(nq, m, m)
            js = np.concatenate([np.broadcast_to(J[s][:, :, None, :], (nq, No, 2, 3)).reshape(nq, m) for s in self.names], 1)
            for r in range(nq):
                on = np.flatnonzero(js[r] != 0); x = X[r][np.ix_(on, on)]; h = int((on < m).sum()); self.rho = max(self.rho, float(np.sqrt(np.abs(np.linalg.eigvals(x[h:, :h]@x[:h, h:])).max()))); d = js[r][on]
                self.R.append((on, (np.linalg.solve(np.eye(len(on))-x, x)*(d[None, :]/d[:, None])).astype(np.complex64)))
        if self.rho >= 1: raise ArithmeticError(f'interaction does not converge: radius {self.rho:.3f}')

    def __call__(self, y):
        b = {s: np.einsum('bnij,bcnfj->bcnfi', self.T[s], y[s], optimize=True) for s in self.names}
        if self.R is None: return b
        C = y[self.names[0]].shape[1]; m = 6*self.No; Y = np.concatenate([y[s].reshape(len(self.R), C, m) for s in self.names], 2); A = np.zeros_like(Y)
        for q, (on, R) in enumerate(self.R): A[q][:, on] = Y[q][:, on]@R.T
        for i, s in enumerate(self.names): b[s] = b[s]+np.einsum('bnij,bcnfj->bcnfi', self.Tc[s], self.w[s][:, None, :, None, :]*A[:, :, i*m:(i+1)*m].reshape(y[s].shape), optimize=True)
        return b


# ------------------------------------------------------------------------------------------------------------ plate
def plate(S, fit, volt, ids, dt, walls, CW, mat, cols=ALL, clock=None, keep=True, jmax=fm.JMAX, healthy=None):
    """S {name: dict(pos, a, T, nT)}; fit {(name, m, charge): (nb, 2, NMAX+1, 2, 3)}; walls(name, name, Nt_in, Nt_out) -> object with
    apply. cols: transmitter of every column. healthy(a, r): healthy record at r for transmitter a
    (needed for every transmitter except the one of `volt`; without it `volt` is used for all columns). Returns dict(signals {(tx, rx, fc): series}, J, change, met)."""
    ck = clock or Clock(); F, K = mat.f, np.asarray(mat.k); names = list(S); m = {s: pf.mask(K, v['a'], v['nT']) for s, v in S.items()}; No = int(max(v['nT'].max() for v in S.values()))+1; cw = CW[:, :No]
    w = {s: m[s][0][:, None, :No, None, :] for s in names}; D = Dress(S, K, No); ck('interaction set-up'); M = {(s, r): walls(s, r, m[s][1], m[r][1]) for s in names for r in names}; ck('walls')
    from examples import dsm_causal_band5 as c5
    Rw = c5.R_window(F); per = ra.period_of(pf.GRID); Pi = ra.Pi(F, per, **fm.WIN); T_ = (np.arange(len(volt))+1)*dt <= fm.T_END; vh = {x: volt[:, j] for j, x in enumerate(ids)}; rx = sorted({r for (_, r, c) in fit if c}, key=ALL.index)
    g2 = {(s, r): fit[(s, r, True)][:, :, :No] for s in names for r in rx}; g1 = {k: v.sum(1) for k, v in g2.items()}; inc = {s: np.stack([fit[(s, a, False)][:, :, :No] for a in cols], 1).astype(complex) for s in names}

    def pad(b): return np.concatenate([b, np.zeros(b.shape[:2]+(da.NMAX+1-No,)+b.shape[3:], b.dtype)], 2)

    def wall(b):
        a = {s: 0. for s in names}
        for (s, r), W in M.items(): a[r] = a[r]+W.apply(pad(b[s]))[:, :, :No]
        ck('walls: use'); return a

    def receive(b): P = np.stack([sum(np.einsum('bni,bcnfi,bnfi->cb', cw, b[s], g1[(s, r)], optimize=True) for s in names) for r in rx], 1); ck('spectra'); return P              # (C, rx, nb)

    def norms(P):
        """{(column, rx, fc): norm over 0-400 us}, one transmitter at a time."""
        out = {}
        for c, a in enumerate(cols):
            for (r, fc), y in series(P[c], a).items(): out[(c, r, fc)] = float(np.linalg.norm(y[T_]))
        ck('signals'); return out

    def series(P, a): X = dict(zip(rx, Rw*P)); return fs.series(F, {r: X[r] for r in rx if r != a}, X[a], {r: (healthy(a, r) if healthy else vh[r]) for r in rx if r != a}, dt, per)
    # first order: early x all + late x early (pairs_split), plus the interaction part of the total field
    y0 = {s: inc[s].sum(2) for s in names}; tot = np.zeros((len(cols), len(rx), len(F)), complex)
    for s in names:
        b = np.einsum('bnij,bcpnfj->bcpnfi', D.T[s], inc[s], optimize=True)
        for j, r in enumerate(rx): g = g2[(s, r)]; tot[:, j] += np.einsum('bni,bcnfi,bnfi->cb', cw, b[:, :, 0], g1[(s, r)], optimize=True)+np.einsum('bni,bcnfi,bnfi->cb', cw, b[:, :, 1], g[:, 0], optimize=True)
    del inc, b; b0 = D(y0)
    if len(names) > 1: tot += receive({s: b0[s]-np.einsum('bnij,bcnfj->bcnfi', D.T[s], y0[s], optimize=True) for s in names})
    ck('first order'); a = wall({s: w[s]*b0[s] for s in names}); cs = []; met = False
    for j in range(1, jmax+1):
        P = receive(D({s: w[s]*a[s] for s in names})); tot += P; n, t = norms(P), norms(tot); cs.append(max(n[k]/t[k] for k in n))
        if not np.isfinite(cs[-1]): raise ArithmeticError('non-finite signals')
        if j >= 2 and cs[-1] < fm.LIMIT and cs[-2] < fm.LIMIT: met = True; break
        x = {}
        for s in names: sq = np.sqrt(w[s]); z = sq*a[s]; x[s] = np.where(w[s] > 0, np.stack([Pi(pad(z[:, c:c+1])[:, 0])[:, :No] for c in range(len(cols))], 1), 0.)
        ck('time window'); b = D(x); ck('interaction'); a = wall({s: np.sqrt(w[s])*b[s] for s in names})
    Y = {(c, *k): v.astype(np.float32) for c, a_ in enumerate(cols) for k, v in series(tot[c], a_).items()} if keep else None; ck('signals'); return dict(signals=Y, J=j, change=cs, met=met, radius=D.rho, spectra=tot, rx=rx)
