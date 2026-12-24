"""Wall operator of one site pair stored as matrices (NEW module; the frozen Wall of dsm_plate_fast is unchanged and is the reference).

Wall.apply rebuilds the straight-edge and type-keeping-corner terms at every bounce although they do not depend on the input.
Here the same formulas give, once per bin, the matrix between the exponential orders of every type pair (i -> j); the
converting-corner part is already such a matrix. Applying a bounce is then one small product. No approximation is added
(entries are stored as complex64). The matrices depend only on positions, order limits and frequency, so they can be cached.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import hankel2

from examples import dsm_plate_fast as pf, dsm_rw_walls as rw
from traxis import dsm_walls_fast as wf

VERSION = 'wall-matrix-1'; PAIRS = ((0, 0), (0, 2), (2, 0), (2, 2), (1, 1)); CACHE = Path('outputs/dsm/wall_matrix')        # (i in, j out)


def straight_matrix(st, k, tab, weight, N, Dmax_type):
    """{(i, j): (2N+1 out, 2N+1 in)} of wf.Straight.apply between exponential coefficients."""
    nu = np.arange(-N, N+1); mi = (-1j)**nu; alt = (-1.)**nu; out = {p: np.zeros((2*N+1, 2*N+1), complex) for p in PAIRS}
    for i in range(3):
        phi, wq = st.contour(i, k, Dmax_type[i]); kt = k[i]*np.sin(phi); nr = int((phi.imag == 0).sum()); nl = (len(phi)-nr)//2; ktr = np.abs(kt[:nr].real)
        sg = np.where(kt.real >= 0, 1., -1.); types = (1,) if i == 1 else (0, 2)
        if i == 1:
            r = tab.a0(ktr); R = {(1, 1): np.r_[r, tab.leg_a0, tab.leg_a0]}
        else:
            r = tab.inplane(ktr); lg = tab.leg_in[0 if i == 0 else 1]; R = {q: np.r_[r[e], lg[e], lg[e]]*(1. if q[0] == q[1] else sg) for e, q in enumerate(wf.INP)}
        kn = {}
        for j in types:
            z = np.sqrt(k[j]**2-kt**2+0j); an = np.angle(z); kn[j] = np.where((an > -3*np.pi/4) & (an < np.pi/4), z, -z)
        kn[i] = k[i]*np.cos(phi); PW = (wf.powers(np.exp(1j*phi), N)*wq).T; E = {j: wf.powers((kn[j]+1j*kt)/k[j], N)[::-1] for j in types}
        for e, (psi, X, sn, sT, L) in st.words.items():
            v = {}; amp = {(j, p): 0. for j in types for p in (0, 1)}; cross = {j: np.exp(-1j*kn[j]*st.W[e]) for j in types} if len(L) > 1 else None; s = 1.
            for m, D, dn in L:
                if m == 1:
                    p0 = np.exp(-1j*kn[i]*X); v = {j: R[(j, i)]*p0 for j in types}
                else:
                    s = -s; u = {j: v[j]*cross[j] for j in types}; v = {j: sum(R[(j, q)]*(1. if j == q else s)*u[q] for q in types) for j in types}
                g = weight(D, i)
                if g == 0: continue
                o = X-sn if m % 2 else st.W[e]-X+sn
                for j in types: amp[(j, m % 2)] = amp[(j, m % 2)]+g*v[j]*np.exp(-1j*kn[j]*o)
            tr = np.exp(-1j*kt*sT) if sT != 0 else 1.; rot = np.exp(-1j*nu*psi)*mi; inn = (1j**nu)*np.exp(1j*nu*psi)
            for j in types:
                M = 0.
                if np.ndim(amp[(j, 0)]): M = M+(E[j]*(amp[(j, 0)]*tr))@PW
                if np.ndim(amp[(j, 1)]): M = M+((E[j]*(amp[(j, 1)]*tr))@PW)[::-1]*alt[:, None]
                if np.ndim(M): out[(i, j)] += rot[:, None]*M*inn[None, :]
    return out


def corner_matrix(co, k, tab, weight, N):
    """{i: (2N+1 out, 2N+1 in)} of wf.Corners.apply."""
    out = {}
    if not len(co.g): return out
    D, nx, ny, ux, uy, det, phA, rho, ph = co.g.T; nu = np.arange(-N, N+1); q = np.arange(0, 2*N+1); sq = (-1.)**q; idx = nu[None, :]-nu[:, None]+2*N; c = np.arange(-2*N, 2*N+1); alt = (-1.)**nu
    for i in range(3):
        g = np.array([weight(x, i) for x in D]); on = g != 0
        if not on.any(): continue
        R = (lambda kt: tab.a0(kt)) if i == 1 else (lambda kt, e=(0 if i == 0 else 3): tab.pair(np.full(kt.shape, e), kt))
        amp = g[on]*R(k[i]*uy[on])**nx[on]*R(k[i]*ux[on])**ny[on]; H = hankel2(q[None, :], k[i]*rho[on][:, None]); H = amp[:, None]*np.concatenate([(H*sq)[:, :0:-1], H], 1)*np.exp(1j*c[None, :]*ph[on][:, None])
        # sum over paths of H_p[n - m] e^{i n phA} e_n (even paths) and H_p[n - m] e^{-i n phA} (-1)^n e_{-n} (odd paths)
        A = np.exp(1j*nu[None, :]*phA[on][:, None]); dp = det[on] > 0; M = np.zeros((2*N+1, 2*N+1), complex)
        if dp.any(): M += _toep(H[dp], A[dp], idx)
        if (~dp).any(): M += _toep(H[~dp], (A[~dp]*alt)[:, ::-1], idx)[:, ::-1]
        out[i] = M
    return out


def _toep(H, A, idx):
    """sum_p H[p, idx[m, n]] A[p, n]."""
    S = A.T@H; return np.take_along_axis(S, idx.T, 1).T


class WallM:
    """Stored matrices {(i, j): (nb, 2 No_max + 1, 2 Ni_max + 1)} complex64; apply() has the interface of pf.Wall.apply."""

    def __init__(self, B, Nin, Nout): self.B, self.Nin, self.Nout = B, np.asarray(Nin), np.asarray(Nout); self.nb = len(self.Nin)

    @classmethod
    def from_wall(cls, W):
        mat = W.mat; nb = len(mat.f); I, O = W.Nin.max(0), W.Nout.max(0); B = {(i, j): np.zeros((nb, 2*O[j]+1, 2*I[i]+1), np.complex64) for i, j in PAIRS}
        for q in W.sel:
            Ni, No = W.Nin[q], W.Nout[q]; N = int(max(Ni.max(), No.max())); tab = mat.table(q); wt = pf.weight_of(mat.cg[q]); k = mat.k[q]
            S = straight_matrix(W.st, k, tab, wt, N, (pf.D_S, float(min(W.Dmax[q], mat.cg[q]*rw.CFG['tau2'])), pf.D_S)); Cc = corner_matrix(W.co, k, tab, wt, N)
            for i, j in PAIRS:
                M = S[(i, j)]+(Cc[i] if i == j and i in Cc else 0.); a, b = No[j], Ni[i]; M = M[N-a:N+a+1, N-b:N+b+1]
                if W.conv is not None and (i, j) in W.conv[int(q)]: x = W.conv[int(q)][(i, j)]; u, v = W.No[j], W.Ni[i]; M = M+x[u-a:u+a+1, v-b:v+b+1]
                B[(i, j)][q, O[j]-a:O[j]+a+1, I[i]-b:I[i]+b+1] = M
        return cls(B, W.Nin, W.Nout)

    def apply(self, cols):
        """cols (nb, C, NM, 2, 3), input-weighted -> output, orders <= Nout per type and bin."""
        out = np.zeros_like(cols); I, O = self.Nin.max(0), self.Nout.max(0); e = {}
        for i in range(3):
            b = cols[:, :, :I[i]+1, :, i]*(np.arange(I[i]+1)[None, :] <= self.Nin[:, i:i+1])[:, None, :, None]; e[i] = np.einsum('anc,qjnc->qja', wf.dw._to_exp(i, I[i]), b, optimize=True)
        for j in range(3):
            r = sum(np.matmul(e[i], M.transpose(0, 2, 1)) for (i, jj), M in self.B.items() if jj == j)
            f = np.einsum('mfa,qja->qjmf', wf.dw._from_exp(j, O[j]), r, optimize=True); out[:, :, :O[j]+1, :, j] = f*(np.arange(O[j]+1)[None, :] <= self.Nout[:, j:j+1])[:, None, :, None]
        return out

    def save(self, p, **meta):
        p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix('.tmp.npz'); np.savez(t, meta=json.dumps(meta), Nin=self.Nin, Nout=self.Nout, **{f'B{i}{j}': x for (i, j), x in self.B.items()}); os.replace(t, p)

    @classmethod
    def load(cls, p): z = np.load(p); return cls({(i, j): z[f'B{i}{j}'] for i, j in PAIRS}, z['Nin'], z['Nout'])


def key(src, rec, Nin, Nout, nodes, drop, kaR, extra=''):
    h = hashlib.sha256(json.dumps([VERSION, wf.VERSION, wf.AIRY, pf.TAU_MAX, np.round(src, 9).tolist(), np.round(rec, 9).tolist(), nodes, drop, kaR, extra, rw.CFG], default=str, sort_keys=True).encode()+np.asarray(Nin, np.int64).tobytes()+np.asarray(Nout, np.int64).tobytes()); return h.hexdigest()[:20]


def cached(mat, src, rec, Nin, Nout, nodes, drop, kaR, info=None):
    """WallM from the disk cache, or built with the frozen Wall and stored."""
    p = CACHE/f'{key(src, rec, Nin, Nout, nodes, drop, kaR)}.npz'
    if p.exists():
        if info is not None: info['hit'] = True
        return WallM.load(p)
    c = time.process_time(); W = pf.Wall(mat, src, rec, Nin, Nout, nodes=nodes, drop=drop, kaR=kaR); c1 = time.process_time(); M = WallM.from_wall(W); c2 = time.process_time(); M.save(p, src=list(src), rec=list(rec), parts=W.t)
    if info is not None: info.update(hit=False, setup_s=c1-c, matrix_s=c2-c1, parts=dict(W.t))
    return M
