"""Step 4: faster construction of the wall matrices (NEW module; reference = frozen L2 matrices of dsm_wall_matrix_build).

  exact:        straight-edge integrals only for the wave orders each type needs; +phi / -phi nodes share their powers
  approximate:  `nodes` coarse frequencies of the converting-corner matrices (L2: 160), `drop` (L2: 1e-3), no wall term above `fmax`
"""
import time

import numpy as np

from examples import dsm_plate_fast as pf, dsm_rw_walls as rw, dsm_wall_matrix as wm
from traxis import dsm_walls_fast as wf


def straight_blocks(st, k, tab, weight, Ni, No, Dmax_type):
    """{(i, j): (2 No[j] + 1, 2 Ni[i] + 1)}: wm.straight_matrix restricted to the orders in use."""
    out = {(i, j): np.zeros((2*No[j]+1, 2*Ni[i]+1), complex) for i, j in wm.PAIRS}; pw = lambda n: (-1j)**np.arange(-n, n+1)
    for i in range(3):
        phi, wq = st.contour(i, k, Dmax_type[i]); kt = k[i]*np.sin(phi); nr = int((phi.imag == 0).sum()); ktr = np.abs(kt[:nr].real); sg = np.where(kt.real >= 0, 1., -1.); types = (1,) if i == 1 else (0, 2)
        if i == 1: R = {(1, 1): np.r_[tab.a0(ktr), tab.leg_a0, tab.leg_a0]}
        else: r = tab.inplane(ktr); lg = tab.leg_in[0 if i == 0 else 1]; R = {q: np.r_[r[e], lg[e], lg[e]]*(1. if q[0] == q[1] else sg) for e, q in enumerate(wf.INP)}
        kn = {}
        for j in types:
            z = np.sqrt(k[j]**2-kt**2+0j); an = np.angle(z); kn[j] = np.where((an > -3*np.pi/4) & (an < np.pi/4), z, -z)
        kn[i] = k[i]*np.cos(phi); PW = (wf.powers(np.exp(1j*phi), Ni[i])*wq).T; E = {j: wf.powers((kn[j]+1j*kt)/k[j], No[j])[::-1] for j in types}; nu = np.arange(-Ni[i], Ni[i]+1)
        for e, (psi, X, sn, sT, L) in st.words.items():
            v = {}; amp = {(j, p): 0. for j in types for p in (0, 1)}; cross = {j: np.exp(-1j*kn[j]*st.W[e]) for j in types} if len(L) > 1 else None; s = 1.; fin = {(j, p): np.exp(-1j*kn[j]*((X-sn) if p else (st.W[e]-X+sn))) for j in types for p in (0, 1)}
            for m, D, dn in L:
                if m == 1: p0 = np.exp(-1j*kn[i]*X); v = {j: R[(j, i)]*p0 for j in types}
                else: s = -s; u = {j: v[j]*cross[j] for j in types}; v = {j: sum(R[(j, q)]*(1. if j == q else s)*u[q] for q in types) for j in types}
                g = weight(D, i)
                if g == 0: continue
                for j in types: amp[(j, m % 2)] = amp[(j, m % 2)]+g*v[j]*fin[(j, m % 2)]
            tr = np.exp(-1j*kt*sT) if sT != 0 else 1.; inn = (1j**nu)*np.exp(1j*nu*psi)
            for j in types:
                mu = np.arange(-No[j], No[j]+1); M = 0.
                if np.ndim(amp[(j, 0)]): M = M+(E[j]*(amp[(j, 0)]*tr))@PW
                if np.ndim(amp[(j, 1)]): M = M+((E[j]*(amp[(j, 1)]*tr))@PW)[::-1]*((-1.)**mu)[:, None]
                if np.ndim(M): out[(i, j)] += (np.exp(-1j*mu*psi)*pw(No[j]))[:, None]*M*inn[None, :]
    return out


def matrices(W, sel=None):
    """wm.WallM of a pf.Wall, with straight_blocks; bins outside sel stay zero."""
    mat = W.mat; nb = len(mat.f); I, O = W.Nin.max(0), W.Nout.max(0); B = {(i, j): np.zeros((nb, 2*O[j]+1, 2*I[i]+1), np.complex64) for i, j in wm.PAIRS}
    for q in (W.sel if sel is None else sel):
        Ni, No = W.Nin[q], W.Nout[q]; tab = mat.table(q); wt = pf.weight_of(mat.cg[q]); k = mat.k[q]; N = int(max(Ni.max(), No.max()))
        S = straight_blocks(W.st, k, tab, wt, Ni, No, (pf.D_S, float(min(W.Dmax[q], mat.cg[q]*rw.CFG['tau2'])), pf.D_S)); Cc = wm.corner_matrix(W.co, k, tab, wt, N)
        for i, j in wm.PAIRS:
            a, b = No[j], Ni[i]; M = S[(i, j)]
            if i == j and i in Cc: M = M+Cc[i][N-a:N+a+1, N-b:N+b+1]
            if W.conv is not None and (i, j) in W.conv[int(q)]: x = W.conv[int(q)][(i, j)]; u, v = W.No[j], W.Ni[i]; M = M+x[u-a:u+a+1, v-b:v+b+1]
            B[(i, j)][q, O[j]-a:O[j]+a+1, I[i]-b:I[i]+b+1] = M
    return wm.WallM(B, W.Nin, W.Nout)


def build(mat, src, rec, Nin, Nout, nodes, drop, kaR, fmax=None, info=None):
    c = time.process_time(); sel = None if fmax is None else np.flatnonzero(mat.f <= fmax); W = pf.Wall(mat, src, rec, Nin, Nout, nodes=nodes, drop=drop, kaR=kaR, sel=sel); c1 = time.process_time(); M = matrices(W)
    if info is not None: info.update(setup_s=c1-c, matrix_s=time.process_time()-c1, parts=dict(W.t), chains=sum(W.count.values()))
    return M
