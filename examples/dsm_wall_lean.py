"""Step 4: faster construction of the wall matrices (NEW module; reference = frozen L2 matrices of dsm_wall_matrix_build).

  same result:  straight-edge integrals only for the wave orders each type needs, single-precision products; interval ends found with 15 points per step
  approximate:  `drop` (L2: 1e-3), no wall term above `fmax`; `nodes` must stay at L2's 160 (fewer: 0.6-1.5 % in the signals)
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
        kn[i] = k[i]*np.cos(phi); PW = (wf.powers(np.exp(1j*phi), Ni[i])*wq).T.astype(np.complex64, order='C'); E = {j: wf.powers((kn[j]+1j*kt)/k[j], No[j])[::-1].astype(np.complex64, order='C') for j in types}; nu = np.arange(-Ni[i], Ni[i]+1)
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
                if np.ndim(amp[(j, 0)]): M = M+(E[j]*(amp[(j, 0)]*tr).astype(np.complex64))@PW
                if np.ndim(amp[(j, 1)]): M = M+((E[j]*(amp[(j, 1)]*tr).astype(np.complex64))@PW)[::-1]*((-1.)**mu)[:, None]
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


def intervals(g, k, P=161, m=15, steps=9):
    """wf.intervals with m points per step instead of 34 bisections: same end points to 1e-12 rad (161-point grid, then a factor 16 per step)."""
    K = len(g['D']); e = 1e-7; gr = e+(np.pi/2-2*e)*np.linspace(0, 1, P); ok = wf.walk(g, k, np.broadcast_to(gr, (K, P)), check=True)['ok']
    z = np.zeros((K, 1), bool); d = np.diff(np.concatenate([z, ok, z], 1).astype(np.int8), axis=1); best = np.zeros(K, int); s0 = np.zeros(K, int); r, st = np.nonzero(d == 1); r2, en = np.nonzero(d == -1); ln = en-st
    for q in np.argsort(ln): best[r[q]] = ln[q]; s0[r[q]] = st[q]
    has = best > 0; e0 = np.maximum(s0+best-1, 0); A, B = gr[s0].copy(), gr[e0].copy(); swa = np.zeros(K, bool); swb = np.zeros(K, bool); t = np.arange(1, m+1)/(m+1)
    for side in (0, 1):
        q = np.flatnonzero(has & ((s0 > 0) if side == 0 else (e0 < P-1)))
        if not len(q): continue
        gq = wf._sub(g, q); good = (A if side == 0 else B)[q].copy(); bad = gr[(s0[q]-1) if side == 0 else (e0[q]+1)].copy(); row = np.arange(len(q))
        for _ in range(steps):
            x = np.concatenate([good[:, None], good[:, None]+(bad-good)[:, None]*t, bad[:, None]], 1); o = wf.walk(gq, k, x[:, 1:-1], check=True)['ok']; c = np.where(o.all(1), m, np.argmin(o, 1)); good, bad = x[row, c], x[row, c+1]
        sw = wf.walk(gq, k, bad[:, None], check=True)['sw'][:, 0]
        if side == 0: A[q] = good; swa[q] = sw
        else: B[q] = good; swb[q] = sw
    return dict(ok=has & (B-A > 1e-9), a=A, b=B, swa=swa, swb=swb)


def rows(g, r): return dict(n=g['n'], **{x: g[x][r] for x in ('T', 'X', 'LN', 'Lx0', 'Ly0')})                    # wf._rows: only what walk() reads


def build(mat, src, rec, Nin, Nout, nodes, drop, kaR, fmax=None, info=None):
    """Wall matrices of one pair. The coarse frequencies are L2's (`nodes` over the whole band); those not needed below fmax are left out."""
    c = time.process_time(); F = mat.f; sel = None if fmax is None else np.flatnonzero(F <= fmax); old = wf.intervals, pf.coarse_nodes, wf._rows; qn = old[1](F, nodes)

    def nodes_of(f, n): return qn[:int(np.searchsorted(qn, len(f)-1))+2] if sel is not None else qn
    try:
        wf.intervals = intervals; pf.coarse_nodes = nodes_of; wf._rows = rows
        if sel is not None: full = sel; sel = np.arange(len(F))[:len(full)]
        W = _Wall(mat, src, rec, Nin, Nout, nodes=nodes, drop=drop, kaR=kaR, sel=sel)
    finally: wf.intervals, pf.coarse_nodes, wf._rows = old
    c1 = time.process_time(); M = matrices(W)
    if info is not None: info.update(setup_s=c1-c, matrix_s=time.process_time()-c1, parts=dict(W.t), coarse=W.nodes, chains=sum(W.count.values()))
    return M


class _Wall(pf.Wall):
    """pf.Wall whose coarse frequencies may lie just above the last bin in use (cubic interpolation keeps L2's four nodes)."""

    def _fill(self, nodes):
        if len(self.sel) == len(self.mat.f): return super()._fill(nodes)
        keep = self.sel
        idx = np.arange(len(self.mat.f)).view(_Bins); idx.use = keep; self.sel = idx
        try: super()._fill(nodes)
        finally: self.sel = keep


class _Bins(np.ndarray):
    """All bins when indexed (coarse frequencies), only the bins in use when looped over."""

    use = None

    def __iter__(self): return iter(np.asarray(self.use))
