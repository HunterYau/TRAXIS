"""Method L2 (registration C2, 2026-12-23): fast walls with later bounces, one or two recesses, masked interaction. NEW module.

    dress(y): solve a = y + G s6 T s6 a over the recesses; return T y + T w6 (a - y)
    b0 = dress(inc);  a1 = M w b0;  a(j+1) = M s dress(Pi s a_j);  bounce j received through dress(w a_j)

  python -m examples.dsm_full_method interaction        C2 check 1
  python -m examples.dsm_full_method cross              C2 check 3
  python -m examples.dsm_full_method build <case>       method signals with the bounce rule (S1, S2, S1S3, B_P1, B_P2); S1 also checks 2, 4, 5
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_fits_fast as ff, dsm_holdout4_cmp as hc, dsm_interact_masked as im, dsm_later_bounces as lb
from examples import dsm_plate_fast as pf, dsm_plate_run as pr, dsm_rw_assemble as ra, dsm_rw_walls as rw, dsm_stage6 as s6

VERSION = 'full-method-1'; NODES, DROP = 160, 1e-3; M_WALL, M_INT = 4, 6; LIMIT, JMAX = 5e-3, 40; NM = da.NMAX+1
OUT = Path('outputs/dsm/full_method'); RES = Path('docs/research-results/dsm/full_method')
WIN = dict(t0=420e-6, taper=20e-6, neg=40e-6); T_END = 400e-6
CASES = {'S1': (('S1',), 'P1'), 'S2': (('S2',), 'P1'), 'S1S3': (('S1', 'S3'), 'P1'), 'B_P1': (('B',), 'P1'), 'B_P2': (('B',), 'P2')}
POS = dict(hc.POS, B=tuple(float(x) for x in rw.POS['B'])); A = dict(hc.A_SITE, B=.020)
VARIANTS = {'end 410': dict(t0=410e-6), 'end 440': dict(t0=440e-6), 'end 520': dict(t0=520e-6), 'start -20': dict(neg=20e-6), 'start -80': dict(neg=80e-6),
            'taper 10': dict(taper=10e-6), 'taper 40': dict(taper=40e-6), 'no window': None}


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def sT(T, x): return np.einsum('bnij,bcnfj->bcnfi', T, x)


# ------------------------------------------------------------------------------------------------------------ inputs
def inputs(case):
    """Fast fits (N6), tables and constants of one case; keys as dsm_holdout4_cmp.inputs, plus rx, runs."""
    sites, tx = CASES[case]; mat = pf.Material(); F = mat.f; b = case.startswith('B'); p = OUT/f'fits_{case}.npz'
    runs = {s: s6.run(f'healthy_{s}_map') for s in ('P1', 'P2')} if b else {'P1': hc.hrun()}; rh = runs[tx]; rx = [m for m in pr.ALL if m != tx] if b else list(hc.RX)
    ctr = {'B': (300, 150)} if b else {s: tuple(hc.SITES[s][0]) for s in sites}; T = {s: hc.table_full('S1' if s == 'B' else s) for s in sites}
    if not p.exists():
        plain = ff.Plain(); keep = s6.group_at; s6.group_at = keep if b else hc.group_at
        try: fit = {(s, m, c): x for s in sites for (m, c), x in pr.fits(plain, runs, ctr[s], {tx: (False, True), **{m: (True,) for m in rx}}, []).items()}
        finally: s6.group_at = keep
        OUT.mkdir(parents=True, exist_ok=True); np.savez(p, **{f'{s}_{m}_{int(c)}': x for (s, m, c), x in fit.items()})
    z = np.load(p); g = lambda s, m, c: z[f'{s}_{m}_{int(c)}']
    return dict(case=case, f=F, k=mat.k, mat=mat, CW=pr.cw_table(F, rh['dt']), rh=rh, dt=rh['dt'], rx=rx, tx=tx, sites=sites, T=T, nT={s: np.array([hc.n_table(x) for x in T[s]]) for s in sites},
                inc={s: g(s, tx, False) for s in sites}, G={s: {m: g(s, m, True) for m in rx} for s in sites}, Gs={s: g(s, tx, True) for s in sites})


# ------------------------------------------------------------------------------------------------------------ interaction
class Dress:
    """dress(y) for the recesses of a case. One recess: T y. Two: per-bin solve in rim-scaled variables, margin 6, cleaned table."""

    def __init__(self, inp, margin=M_INT):
        self.sites = inp['sites']; self.T = inp['T']; K = self.K = inp['k']; nb = len(K); self.op = None
        if len(self.sites) == 1: return
        if tuple(self.sites) != im.SITES: raise ValueError('interaction set up for S1, S3 only')
        cut = lambda s: self.T[s]*(np.arange(NM)[None, :, None, None] <= inp['nT'][s][:, None, None, None])
        self.Tc = {s: im.decay_clean(cut(s), K, A[s]) for s in self.sites}; self.w = {s: lb.weights(K, margin, a=A[s]) for s in self.sites}; self.N = N = int(max(inp['nT'][s].max() for s in self.sites)); m = 6*(N+1); self.op = []; self.rho = np.zeros(nb)
        for lo in range(0, nb, 100):
            q = slice(lo, min(lo+100, nb)); sub = dict(f=inp['f'][q], k=K[q]); X, J = im.system(K[q], im.translations(sub, N), {s: self.Tc[s][q] for s in self.sites}, {s: self.w[s][q] for s in self.sites}, N)
            js = np.concatenate([np.broadcast_to(J[s][:, :, None, :], (len(X), N+1, 2, 3)).reshape(len(X), m) for s in self.sites], 1)
            for r, x in enumerate(X):
                on = np.flatnonzero(js[r] != 0); x = x[np.ix_(on, on)]; n1 = int((on < m).sum()); self.rho[lo+r] = np.sqrt(np.abs(np.linalg.eigvals(x[n1:, :n1]@x[:n1, n1:])).max()); self.op.append((on, js[r][on], x))

    def interaction(self, y):
        """a - y for y {s: (nb, C, NM, 2, 3)}."""
        N = self.N; m = 6*(N+1); C = y[self.sites[0]].shape[1]; out = {s: np.zeros_like(y[s]) for s in self.sites}
        for q, (on, j, X) in enumerate(self.op):
            v = np.concatenate([y[s][q][:, :N+1].reshape(C, m) for s in self.sites], 1).T[on]*j[:, None]; d = np.linalg.solve(np.eye(len(on))-X, X@v)/j[:, None]; z = np.zeros((2*m, C), complex); z[on] = d
            for i, s in enumerate(self.sites): out[s][q][:, :N+1] = z[i*m:(i+1)*m].T.reshape(C, N+1, 2, 3)
        return out

    def __call__(self, y):
        b = {s: sT(self.T[s], y[s]) for s in self.sites}
        if self.op is None: return b
        a = self.interaction(y); return {s: b[s]+sT(self.Tc[s], self.w[s][:, None, :, None, :]*a[s]) for s in self.sites}


# ------------------------------------------------------------------------------------------------------------ method
class Method:
    def __init__(self, case, nodes=NODES, drop=DROP, inp=None):
        c0 = time.process_time(); self.inp = inp = inp or inputs(case); self.case = case; self.sites = inp['sites']; K = inp['k']; self.cpu = {}; self.dress = Dress(inp); self.cpu['inputs + interaction'] = time.process_time()-c0
        c0 = time.process_time(); m = {s: pf.mask(K, A[s], inp['nT'][s]) for s in self.sites}; self.w = {s: m[s][0][:, None, :, None, :] for s in self.sites}; self.Nt = {s: m[s][1] for s in self.sites}
        self.M = {(s, r): pf.Wall(inp['mat'], np.array(POS[s]), np.array(POS[r]), self.Nt[s], self.Nt[r], nodes=nodes, drop=drop, kaR=max(A[s], A[r])) for s in self.sites for r in self.sites}; self.cpu['wall set-up'] = time.process_time()-c0
        inc = {s: inp['inc'][s].sum(1)[:, None] for s in self.sites}; self.b0 = self.dress(inc); self.t = (np.arange(len(inp['rh']['volt']))+1)*inp['dt']; self.W = self.t <= T_END
        b1 = {s: da.scatter(inp['T'][s], inp['inc'][s]) for s in self.sites}; P = {q: sum(da.pairs_split(inp['CW'], b1[s], inp['G'][s][q]) for s in self.sites) for q in inp['rx']}; Ps = sum(da.pairs_split(inp['CW'], b1[s], inp['Gs'][s]) for s in self.sites)
        self.main = lb.series(inp, P, Ps)
        if len(self.sites) > 1: self.main = lb.add(self.main, self.receive({s: self.b0[s]-sT(inp['T'][s], inc[s]) for s in self.sites}))

    def wall(self, b):
        """a (output orders within the masks) from masked input columns b {s: (nb, C, ...)}."""
        return {r: sum(self.M[(s, r)].apply(b[s]) for s in self.sites) for r in self.sites}

    def receive(self, b, c=0, V=None):
        i = self.inp; P = {q: sum(da.pair(i['CW'], b[s][:, c], i['G'][s][q].sum(1)) for s in self.sites) for q in i['rx']}; return lb.series(i, P, sum(da.pair(i['CW'], b[s][:, c], i['Gs'][s].sum(1)) for s in self.sites), V=V)

    def bounces(self, windows=(WIN,), limit=LIMIT, jmax=JMAX, V=None, log=True):
        """Signals Y[column][j] of the bounces; the rule acts on column 0. Returns (Y, c, stopped)."""
        i = self.inp; per = ra.period_of(pf.GRID); Pi = [None if w is None else ra.Pi(i['f'], per, **w) for w in windows]; C = len(windows); rep = lambda x: np.repeat(x, C, 1)
        a = self.wall({s: self.w[s]*self.b0[s] for s in self.sites}); a = {s: rep(a[s]) for s in self.sites}; Y = [[] for _ in windows]; self.YV = [[] for _ in windows]; cs = []; tot = self.main; n = np.linalg.norm
        for j in range(1, jmax+1):
            br = self.dress({s: self.w[s]*a[s] for s in self.sites})
            for c in range(C):
                Y[c].append(self.receive(br, c))
                if V is not None: self.YV[c].append(self.receive(br, c, V=V))
            tot = lb.add(tot, Y[0][-1]); v = {k: float(n(Y[0][-1][k][self.W])/n(tot[k][self.W])) for k in tot}; cs.append(dict(worst=max(v.values()), median=float(np.median(list(v.values()))), at=str(max(v, key=v.get))))
            if log: print(f'{self.case} bounce {j}: change worst {cs[-1]["worst"]:.2e} median {cs[-1]["median"]:.2e} at {cs[-1]["at"]}', flush=True)
            if j >= 2 and cs[-1]['worst'] < limit and cs[-2]['worst'] < limit: return Y, cs, True
            x = {}
            for s in self.sites:
                sq = np.sqrt(self.w[s]); y = sq*a[s]; z = np.zeros_like(y)
                for c in range(C): z[:, c] = y[:, c] if Pi[c] is None else Pi[c](y[:, c])
                x[s] = np.where(self.w[s] > 0, z, 0.)
            b = self.dress(x); a = self.wall({s: np.sqrt(self.w[s])*b[s] for s in self.sites})
        return Y, cs, False


def tmin(case, m, j):
    """Earliest arrival (S0, rim to rim) of bounce j; two recesses: the shortest over the recesses."""
    from examples import dsm_stage6_second_hits as sh
    P = lambda q: np.array(sh.PZT8[q], float)/1e3; sites, tx = CASES[case]; pts = {s: np.array(POS[s]) for s in sites}; e = {s: min(*pts[s], *(.5-pts[s]))-A[s] for s in sites}
    out = [(np.linalg.norm(P(tx)-pts[s])-A[s]-ra.R_PZT+j*2*min(e.values())+np.linalg.norm(P(m)-pts[r])-A[r]-ra.R_PZT)/ra.C_S0 for s in sites for r in sites]; return min(out)


def build(case):
    t0 = time.time(); c0 = time.process_time(); M = Method(case); lab = list(VARIANTS) if case == 'S1' else ['end 520', 'no window']; win = [WIN]+[None if VARIANTS[x] is None else dict(WIN, **VARIANTS[x]) for x in lab]
    print(case, 'set-up', {k: round(v) for k, v in M.cpu.items()}, f'{time.time()-t0:.0f} s', flush=True); Y, cs, ok = M.bounces(win, V=lb.Vband(M.inp['f']) if case == 'S1' else None); J = len(cs); tot = lb.add(M.main, *Y[0]); W = M.W; t = M.t; n = np.linalg.norm
    q = lambda D: max(float(n(D[k][W])/n(tot[k][W])) for k in tot); res = dict(version=VERSION, case=case, J=J, rule_met=ok, change=cs, cpu_s=time.process_time()-c0)
    res['window_change_total'] = {x: q(lb.diff(lb.add(*Y[c+1]), lb.add(*Y[0]))) for c, x in enumerate(lab)}
    fl = {}
    res['bounces'] = [{'bounce': j+1, 'size_worst': q(Y[0][j]), 'wrap_no_window': q(lb.diff(Y[1+lab.index('no window')][j], Y[0][j])), 'end_420_vs_520': q(lb.diff(Y[1+lab.index('end 520')][j], Y[0][j])),
                       'earliest_us': min(tmin(case, m, j+1) for m in M.inp['rx'])*1e6, 'pre_arrival': max(float(n(Y[0][j][k][t < min(tmin(case, k[0], j+1)-10e-6, T_END)])/n(tot[k][W])) for k in tot)} for j in range(J)]
    if case == 'S1': res['band_vs_dense'] = band_check(M, t)
    res['t_s'] = time.time()-t0; OUT.mkdir(parents=True, exist_ok=True); keys = list(M.main); np.savez(OUT/f'signals_{case}.npz', keys=np.array([f'{a}|{b}' for a, b in keys]), main=np.stack([M.main[k] for k in keys]), bounces=np.stack([[y[k] for k in keys] for y in Y[0]]), dt=M.inp['dt'], J=J)
    jdump(f'build_{case}.json', res); print(json.dumps(res, indent=1, default=float)); return res


def band_check(M, t):
    """Check 2: bounces 1-3 in the 150 kHz band against the dense matrices of Part A (stored method series, no direct run)."""
    z = np.load(lb.OUT/'match_series.npz'); n = len(z['t']); W = z['t'] <= T_END; q = np.linalg.norm; out = {}
    for m in hc.RX:
        tot = z[f'fe_{m}']+z[f'b2_{m}']+z[f'b3_{m}']
        for j in (1, 2, 3):
            if j <= len(M.YV[0]): out[f'{m}_b{j}'] = float(q((M.YV[0][j-1][(m, lb.FC)][:n]-z[f'b{j}_{m}'])[W])/q(tot[W]))
    return out


def interaction():
    t0 = time.time(); inp = inputs('S1S3'); d6, d8 = Dress(inp, 6), Dress(inp, 8); F = inp['f']; inc = {s: inp['inc'][s].sum(1)[:, None] for s in d6.sites}; m = 6*(d6.N+1); it_rel = inc_last = 0.; steps = 0
    a6 = d6.interaction(inc)
    for q, (on, j, X) in enumerate(d6.op):
        v = np.concatenate([inc[s][q][:, :d6.N+1].reshape(1, m) for s in d6.sites], 1).T[on]*j[:, None]; ref = np.linalg.solve(np.eye(len(on))-X, v); y = v.copy()
        for it in range(200):
            new = v+X@y; dy = np.linalg.norm(new-y)/np.linalg.norm(v); y = new
            if dy < 1e-10: break
        steps = max(steps, it+1); inc_last = max(inc_last, dy); it_rel = max(it_rel, np.linalg.norm(y-ref)/np.linalg.norm(ref))
    def sig(d):
        b = d(inc); i = inp; P = {q: sum(da.pair(i['CW'], b[s][:, 0], i['G'][s][q].sum(1)) for s in d.sites) for q in i['rx']}; return lb.series(i, P, sum(da.pair(i['CW'], b[s][:, 0], i['Gs'][s].sum(1)) for s in d.sites))
    y6, y8 = sig(d6), sig(d8); t = (np.arange(len(inp['rh']['volt']))+1)*inp['dt']; W = t <= T_END; keep = lb.weights; lb.weights = lambda k, margin=6, **kw: keep(k, margin, **kw)
    try: rim = im.rim_check(inp, np.concatenate([(a6[s]+inc[s])[:, 0, :d6.N+1].reshape(len(F), m) for s in d6.sites], 1), d6.Tc, d6.N, inp['k'])
    finally: lb.weights = keep
    r = dict(version=VERSION, margin=6, radius_max=float(d6.rho.max()), at_kHz=float(F[d6.rho.argmax()]/1e3), radius_median=float(np.median(d6.rho)), steps=steps, last_increment=float(inc_last), iteration_vs_solve=float(it_rel), margin8_vs_6=lb.worst(lb.diff(y8, y6), y6, W), translation=rim, translation_worst=max(x['rel'] for x in rim))
    r['passed'] = bool(r['radius_max'] < 1 and r['iteration_vs_solve'] <= 1e-6 and r['margin8_vs_6'] <= 5e-3 and r['translation_worst'] <= 5e-3); r['t_s'] = time.time()-t0; jdump('C2_1_interaction_m6.json', r); print(json.dumps({k: v for k, v in r.items() if k != 'translation'}, indent=1)); return r


def _cross(q):
    z = np.load(hc.COLS); F = z['f']; mat = pf.Material(); K = z['k']; out = []
    for s, r in (('S1', 'S3'), ('S3', 'S1')):
        ws, Ns = pf.mask(K, A[s], z[f'nT_{s}']); wr, Nr = pf.mask(K, A[r], z[f'nT_{r}']); g = np.random.default_rng(q); b = np.zeros((1, NM, 2, 3), complex); T = {x: hc.table_full(x)[q] for x in (s, r)}
        from scipy.special import jv
        n = np.arange(NM); x = (g.standard_normal(b.shape)+1j*g.standard_normal(b.shape))*(n[None, :, None, None] <= int(z[f'nT_{s}'][q])); b = np.einsum('nij,cnfj->cnfi', T[s], x); b[:, 0, 1] = 0
        ref, _ = hc.first_bounce_gen(float(F[q]), b, src_pos=hc.POS[s], rec_pos=hc.POS[r], nT_in=int(z[f'nT_{s}'][q]), nT_out=int(z[f'nT_{r}'][q]), a_in=A[s], a_out=A[r], k_mask=K[q])
        W = pf.Wall(mat, np.array(hc.POS[s]), np.array(hc.POS[r]), Ns, Nr, sel=[q], conv=False); W.ch = pf.wf.Converting(W.co, *rw.L, [mat.k[q]], None); W.No, W.Ni = Nr.max(0), Ns.max(0); M = {}
        for key, c in W.ch.coarse(mat.k[q], mat.table(q), Nr[q], Ns[q]).items(): M[key[:2]] = M.get(key[:2], 0)+c.sum(0)[None]
        W.conv = {q: {key: pf._pad(m, W.No[key[1]], W.Ni[key[0]])[0] for key, m in M.items()}}; cols = np.zeros((len(F), 1, NM, 2, 3), complex); cols[q] = b*ws[q][None, :, None, :]; a = W.apply(cols)[q]*wr[q][None, :, None, :]
        sc = lambda v: np.einsum('nij,cnfj->cnfi', T[r], v); e = lambda u, v: float(np.linalg.norm(u-v)/np.linalg.norm(v)); out.append(dict(kHz=float(F[q]/1e3), pair=f'{s}->{r}', A0=e(sc(a)[..., 1], sc(ref)[..., 1]), A0_in=e(a[..., 1], ref[..., 1]), total=e(sc(a), sc(ref))))
    return out


def cross(workers=4):
    import multiprocessing as mp
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    with mp.get_context('spawn').Pool(workers) as P: L = sum(P.map(_cross, lb.rep_bins(), chunksize=1), [])
    r = dict(version=VERSION, rows=L, passed=bool(max(x['A0_in'] for x in L) <= 1e-2 and max(x['total'] for x in L) <= 5e-2)); jdump('C2_3_cross.json', r); print(json.dumps(r, indent=1))


if __name__ == '__main__':
    a = sys.argv[1:]; {'interaction': interaction, 'cross': cross, 'build': lambda: build(a[1])}[a[0]]()
