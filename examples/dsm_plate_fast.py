"""Part B (registration of 2026-12-23): the whole one-defect chain with the lean wall operator. NEW module.

  python -m examples.dsm_plate_fast material [workers]     N1: material / frequency cache (once per plate material)
  python -m examples.dsm_plate_fast wall <case> [nodes]    first-bounce columns of a case (S1, S2, B) and comparison with the reference
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_rw_assemble as ra, dsm_rw_e as re, dsm_rw_walls as rw
from traxis import dsm_walls_fast as wf

VERSION = 'plate-fast-1'; GRID = 'g1800'; FR = re.FROZEN; NM = da.NMAX+1
CACHE = Path('outputs/dsm/plate_fast/material'); RES = Path('docs/research-results/dsm/plate_fast')
TAU_MAX = 415e-6; D_S = rw.CFG['D_s']


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ------------------------------------------------------------------------------------------------------------ N1 material cache
def _mat(f):
    from types import SimpleNamespace

    from examples import dsm_wall_tables as wt
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_edge2 as de2, dsm_method as dmm
    p = CACHE/f'{rw.fkey(f)}.npz'
    if p.exists() and str(np.load(p)['version']) == wf.VERSION: return 0.
    c0 = time.process_time(); pc = dmm.plate_cells(); cell = de.EdgeCell(pc); wv = dmm.Waves(pc, f, DT0); tab = dict(np.load(rw.EDGE/f'R_{rw.fkey(f)}.npz')); real = de2.RInterp3(tab); bad = [0]

    def leg(kt):                                             # as RBin on complex kt, with the A0 / in-plane decoupling of RBin2
        out = np.zeros((len(kt), 3, 3), complex)
        for q, z in enumerate(kt):
            try: out[q] = np.nan_to_num(de.EdgeReflection(cell, wv, complex(z) if z.real >= 0 else -complex(z), DT0).matrix())
            except ArithmeticError: bad[0] += 1
        return out
    class RB:
        def __call__(self, kt): return leg(kt)
    rb = RB(); rb.real = real; T = wf.build_edge_table(rb, np.real(wv.k)); cg = float(wt.cg_A0(pc, f, DT0)); CACHE.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix('.tmp.npz')
    np.savez(tmp, version=wf.VERSION, k=T.k, cg=cg, plane=T.plane.astype(np.complex64), flex=T.flex.astype(np.complex64), leg_in=T.leg_in, leg_a0=T.leg_a0, bad=bad[0], cpu=time.process_time()-c0)
    os.replace(tmp, p); return time.process_time()-c0


def material(workers=6):
    import multiprocessing as mp
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    F = [float(f) for f in rw.grid_freqs(GRID)]; t0 = time.time(); s = 0.
    with mp.get_context('spawn').Pool(workers) as P:
        for n, c in enumerate(P.imap_unordered(_mat, F, chunksize=4)):
            s += c
            if n % 100 == 0 or n == len(F)-1: print(f'material {n+1}/{len(F)} {time.time()-t0:.0f} s, CPU {s:.0f} s', flush=True)
    # one memory-mapped file set for fast loading
    Z = [np.load(CACHE/f'{rw.fkey(f)}.npz') for f in F]
    for key in ('k', 'cg', 'plane', 'flex', 'leg_in', 'leg_a0'): np.save(CACHE/f'all_{key}.npy', np.stack([z[key] for z in Z]))
    print('failed legs', sum(int(z['bad']) for z in Z), 'cache CPU-h', sum(float(z['cpu']) for z in Z)/3600, flush=True)


class Material:
    def __init__(self):
        self.f = rw.grid_freqs(GRID); self.a = {key: np.load(CACHE/f'all_{key}.npy', mmap_mode='r' if key in ('plane', 'flex') else None) for key in ('k', 'cg', 'plane', 'flex', 'leg_in', 'leg_a0')}
        self.k = self.a['k']; self.cg = self.a['cg']

    def table(self, q): return wf.EdgeTable(self.k[q], *(np.asarray(self.a[x][q]) for x in ('plane', 'flex', 'leg_in', 'leg_a0')))


# ------------------------------------------------------------------------------------------------------------ operator of one site pair
def weight_of(cg):
    def weight(D, i):
        if i != 1: return 1. if D <= D_S else 0.
        tau = D/cg
        if tau <= rw.CFG['tau1']: return 1.
        if tau >= rw.CFG['tau2']: return 0.
        return math.cos(.5*math.pi*(tau-rw.CFG['tau1'])/(rw.CFG['tau2']-rw.CFG['tau1']))**2
    return weight


def coarse_nodes(F, n): x = np.linspace(math.sqrt(F[0]), math.sqrt(F[-1]), n)**2; return np.unique([int(np.argmin(np.abs(F-y))) for y in x])


class Wall:
    """M (src -> rec) between the orders of the masks: apply(cols) for coefficient columns on all bins (nb, C, NMAX+1, 2, 3)."""

    def __init__(self, mat, src, rec, Nt_in, Nt_out, nodes=40, tau_max=TAU_MAX, L=rw.L, sel=None, conv=True, drop=0., kaR=.02):
        self.mat, self.Nin, self.Nout = mat, Nt_in, Nt_out; F = mat.f; self.sel = np.arange(len(F)) if sel is None else np.asarray(sel); self.t = {}; c0 = time.process_time()
        self.Dmax = np.maximum(D_S, mat.cg*rw.CFG['tau2']); D = float(self.Dmax.max()); self.st = wf.Straight(src, rec, *L, D); self.co = wf.Corners(src, rec, *L, D)
        if conv:
            ks = mat.k[[0, len(F)//2, -1]]; self.ch = wf.Converting(self.co, *L, list(ks), tau_max)
            if drop:
                qs = np.linspace(0, len(F)-1, 7).astype(int)[1:-1]; Nr = lambda q, Nt: [int(min(Nt[q][t], math.ceil(mat.k[q][t]*kaR)+1)) for t in range(3)]
                self.ch.prune([mat.k[q] for q in qs], [mat.table(q) for q in qs], [(Nr(q, Nt_out), Nr(q, Nt_in)) for q in qs], drop)
            self.t['setup'] = time.process_time()-c0; self.count = self.ch.ch.count; self._fill(nodes)
        else: self.conv = None

    def _fill(self, nodes):
        """N8: converting-corner matrices at every bin from the coarse nodes (cubic Lagrange in sqrt f on phase-free matrices)."""
        c0 = time.process_time(); F, k = self.mat.f, self.mat.k; qn = coarse_nodes(F[self.sel], nodes); qn = self.sel[qn]; x = np.sqrt(F); xn = x[qn]
        self.No = self.Nout.max(0); self.Ni = self.Nin.max(0); store = {}; self.conv = {}; pencil = 0.
        for q in self.sel:
            j = int(np.clip(np.searchsorted(xn, x[q], side='right')-2, 0, max(len(qn)-4, 0))); use = range(j, min(j+4, len(qn)))
            for s in list(store):
                if s < j: del store[s]
            for s in use:
                if s in store: continue
                c1 = time.process_time(); u = qn[s]; hi = min(len(F)-1, qn[min(s+3, len(qn)-1)]); lo = qn[max(s-3, 0)]; No = self.Nout[lo:hi+1].max(0); Ni = self.Nin[lo:hi+1].max(0)   # orders needed by the bins that use this node
                C = self.ch.coarse(k[u], self.mat.table(u), No, Ni); ph = self.ch.phase(k[u]); D = {}
                for key, c in C.items(): D[key] = _pad((c*np.conj(ph[key])[:, None, None]).astype(np.complex64), self.No[key[1]], self.Ni[key[0]])
                store[s] = D; pencil += time.process_time()-c1
            w = [np.prod([(x[q]-xn[b])/(xn[a]-xn[b]) for b in use if b != a]) for a in use]; ph = self.ch.phase(k[q]); M = {}
            for key in ph:
                y = sum(wa*(ph[key].astype(np.complex64)@store[a][key].reshape(len(ph[key]), -1)) for wa, a in zip(w, use)); M[key[:2]] = M.get(key[:2], 0.)+y
            self.conv[int(q)] = {key: v.reshape(2*self.No[key[1]]+1, 2*self.Ni[key[0]]+1) for key, v in M.items()}
        self.t['pencil'] = pencil; self.t['fill'] = time.process_time()-c0-pencil; self.nodes = len(qn)

    def apply(self, cols):
        """cols (nb, C, NMAX+1, 2, 3), already input-weighted; returns the unweighted output (orders <= mask limit per type)."""
        c0 = time.process_time(); out = np.zeros_like(cols); mat = self.mat; T = [0., 0., 0.]
        for q in self.sel:
            Ni, No = self.Nin[q], self.Nout[q]; N = int(max(Ni.max(), No.max())); b = cols[q][:, :N+1]; tab = mat.table(q); wt = weight_of(mat.cg[q]); k = mat.k[q]; c1 = time.process_time()
            a = self.st.apply(b, k, tab, wt, N, (D_S, float(min(self.Dmax[q], mat.cg[q]*rw.CFG['tau2'])), D_S)); c2 = time.process_time(); a += self.co.apply(b, k, tab, wt, N); c3 = time.process_time()
            if self.conv is not None:
                for (i, j), M in self.conv[int(q)].items():
                    Mi, Mj = min(N, self.Ni[i]), min(N, self.No[j]); e = wf.to_exp(b[:, :, :, i], i, N)[:, N-Mi:N+Mi+1]; r = np.zeros((len(b), 2*N+1), complex)
                    r[:, N-Mj:N+Mj+1] = e@M[self.No[j]-Mj:self.No[j]+Mj+1, self.Ni[i]-Mi:self.Ni[i]+Mi+1].T; a[:, :, :, j] += wf.from_exp(r, j, N)
            for j in range(3): out[q][:, :No[j]+1, :, j] = a[:, :No[j]+1, :, j]
            T[0] += c2-c1; T[1] += c3-c2; T[2] += time.process_time()-c3
        self.t['straight'], self.t['cray'], self.t['cconv_apply'] = (self.t.get(x, 0.)+y for x, y in zip(('straight', 'cray', 'cconv_apply'), T)); self.t['apply'] = self.t.get('apply', 0.)+time.process_time()-c0
        return out


def _pad(c, No, Ni):
    a, b = (c.shape[1]-1)//2, (c.shape[2]-1)//2
    if a == No and b == Ni: return c
    o = np.zeros((len(c), 2*No+1, 2*Ni+1), c.dtype); o[:, No-a:No+a+1, Ni-b:Ni+b+1] = c; return o


def mask(K, a, nT):
    """(w (nb, NMAX+1, 3), Nt (nb, 3)): frozen-e order weights limited to the table orders."""
    w = np.stack([re.mask_weights(k, NM-1, FR['margin'], FR['roll'], a=a).T for k in K]); w *= (np.arange(NM)[None, :, None] <= np.asarray(nT)[:, None, None])
    return w, np.array([[int(np.flatnonzero(w[q, :, t] > 0).max()) for t in range(3)] for q in range(len(K))])


# ------------------------------------------------------------------------------------------------------------ comparison with the reference columns
def case_inputs(case):
    """(pos, a, K, nT, b0 (nb, C, NM, 2, 3), reference first-bounce output columns (nb, C, NM, 2, 3), receive function)."""
    from examples import dsm_later_bounces as lb
    if case == 'B':
        from examples import dsm_rw_fast as fa
        inp = ra.inputs(GRID, 'P1'); T = inp['T']; F = inp['f']; b = da.scatter(T, inp['inc'].sum(1)[:, None]); ref = np.zeros_like(b); nT = np.zeros(len(F), int)
        ws = re.WallSet(F); w = lb.weights(np.asarray(inp['k']).real); A = lb.apply_M([ws.M[rw.fkey(f)] for f in F], w[:, :, None, :]*b[:, 0]); ref[:, 0] = w[:, :, None, :]*A
        nT = np.array([ws.nT(f) for f in F]); G, Gs = inp['G'], inp['Gs']; bsc = da.scatter(T, inp['inc']); pos, a = rw.POS['B'], .020
    else:
        from examples import dsm_holdout4_cmp as hc
        inp = hc.inputs(); z = np.load(hc.COLS); T = inp['T'][case]; b = z[f'{case}_{case}'][:, None]; ref = hc.load_walls(inp['f'], case, case, f'{case}_{case}')[:, None]; nT = z[f'nT_{case}']
        G = {m: inp[f'G_{case}_{m}'] for m in hc.RX}; Gs = inp[f'Gs_{case}']; bsc = da.scatter(T, inp[f'inc_{case}']); pos, a = hc.POS[case], hc.A_SITE[case]
    main = lb.series(inp, {m: da.pairs_split(inp['CW'], bsc, g) for m, g in G.items()}, da.pairs_split(inp['CW'], bsc, Gs))
    one = np.ones((len(inp['f']), NM, 3)); rec = lambda aw: lb.series(inp, *lb.receive(inp, aw, T, one, G, Gs))
    return dict(pos=pos, a=a, K=np.asarray(inp['k']).real, nT=nT, b0=b, ref=ref, main=main, receive=rec, inp=inp, T=T, G=G, Gs=Gs)


def compare(c, out, dt):
    y, r = c['receive'](out[:, 0]), c['receive'](c['ref'][:, 0]); t = (np.arange(len(next(iter(y.values()))))+1)*dt; W = t <= 400e-6; v = {}
    for key in y: tot = c['main'][key]+r[key]; v[f'{key[0]}_{key[1]/1e3:g}'] = float(np.linalg.norm((y[key]-r[key])[W])/np.linalg.norm(tot[W]))
    return v


def wall(case, nodes=40, tau_max=TAU_MAX):
    c = case_inputs(case); mat = Material(); w, Nt = mask(c['K'], c['a'], c['nT']); print('k match', float(np.abs(mat.k-c['K']).max()/c['K'].max()), flush=True); c0 = time.process_time(); t0 = time.time()
    cols = np.repeat(c['b0'], 8, 1)*w[:, None, :, None, :]                      # eight columns, as eight transmitters
    W = Wall(mat, c['pos'], c['pos'], Nt, Nt, nodes=nodes, tau_max=tau_max); a = W.apply(cols)*w[:, None, :, None, :]; cpu = time.process_time()-c0
    v = compare(c, a, c['inp']['dt']); res = dict(case=case, nodes=W.nodes, chains=W.count, cpu_s=cpu, wall_s=time.time()-t0, t=W.t, worst=max(v.values()), median=float(np.median(list(v.values()))), rows=v)
    print(json.dumps({x: y for x, y in res.items() if x != 'rows'}, default=float), flush=True); jdump(f'wall_{case}_n{nodes}.json', res); np.savez(CACHE.parent/f'wall_{case}_n{nodes}.npz', a=a[:, 0]); return res


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'material': material(*(int(x) for x in a[1:]))
    elif a[0] == 'wall': wall(a[1], *(int(x) for x in a[2:3]))
