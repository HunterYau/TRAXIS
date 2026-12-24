"""CPU time of whole plates with the frozen method L2, 8 transmitter columns, one thread (timing only; no direct run is read).

  python -m examples.dsm_plate_timing one     spot B, 8 real transmitters (all fits, walls, bounces by the rule, 392 signals)
  python -m examples.dsm_plate_timing two     S1 + S3: maps exist only for 4 transmitters, so P1, P3, P5, P7 are used twice;
                                              the fits of the 8 distinct transmitters are timed as 2 x those 4
"""
import json
import sys
import time

import numpy as np

from examples import dsm_full_method as fm, dsm_fits_fast as ff, dsm_later_bounces as lb, dsm_plate_fast as pf, dsm_plate_run as pr, dsm_rw_assemble as ra, dsm_stage6 as s6, dsm_holdout4_cmp as hc, dsm_assemble as da


def run(which):
    from examples import dsm_causal_band5 as c5, dsm_fast_signals as fs
    t = {'imports': time.process_time()}; t0 = time.time(); mark = lambda k, c: t.__setitem__(k, t.get(k, 0.)+time.process_time()-c); two = which == 'two'; sites = ('S1', 'S3') if two else ('B',)
    c = time.process_time(); mat = pf.Material(); F, K = mat.f, mat.k; T = {s: hc.table_full('S1' if s == 'B' else s) for s in sites}; nT = {s: np.array([hc.n_table(x) for x in T[s]]) for s in sites}; tx = ['P1', 'P3', 'P5', 'P7'] if two else list(pr.ALL)
    runs = {'P1': hc.hrun()} if two else {s: s6.run(f'healthy_{s}_map') for s in ('P1', 'P2')}; CW = pr.cw_table(F, runs['P1']['dt']); plain = ff.Plain(); plain.pinvs(); mark('loading', c)
    c = time.process_time(); keep = s6.group_at
    if two: s6.group_at = hc.group_at
    ft = []; fit = {(s, m, q): x for s in sites for (m, q), x in pr.fits(plain, runs, tuple(hc.SITES[s][0]) if two else (300, 150), {m: (False, True) for m in tx}, ft).items()}; s6.group_at = keep; mark('fits', c)
    if two: t['fits'] *= 2
    cols = tx*2 if two else tx; c = time.process_time(); inc = {s: np.stack([fit[(s, m, False)] for m in cols], 1) for s in sites}; i = dict(sites=sites, T=T, nT=nT, k=K, f=F); D = fm.Dress(i); mark('interaction', c)
    c = time.process_time(); m = {s: pf.mask(K, fm.A[s], nT[s]) for s in sites}; w = {s: m[s][0][:, None, :, None, :] for s in sites}; M = {(s, r): pf.Wall(mat, np.array(fm.POS[s]), np.array(fm.POS[r]), m[s][1], m[r][1], nodes=fm.NODES, drop=fm.DROP, kaR=max(fm.A[s], fm.A[r])) for s in sites for r in sites}; mark('wall set-up', c)
    R = c5.R_window(F); dt = runs['P1']['dt']; h = runs['P1']['volt']; Tn = (np.arange(len(h))+1)*dt <= fm.T_END; Pi = ra.Pi(F, ra.period_of(pf.GRID), **fm.WIN); V = {x: h[:, j] for j, x in enumerate(runs['P1']['ids'])}
    def signals(b, parts=None):
        c = time.process_time(); Y = {}
        for q, a in enumerate(cols):
            G = lambda s, r: fit[(s, r if (s, r, True) in fit else tx[pr.ALL.index(r) % len(tx)], True)]; X = {r: R*sum(da.pair(CW, b[s][:, q], G(s, r).sum(1)) for s in sites) for r in pr.ALL}; me = pr.ALL[q]
            Y.update({(me, *k): v for k, v in fs.series(F, {r: X[r] for r in pr.ALL if r != me}, X[me], {r: V[r] for r in pr.ALL if r != me}, dt, ra.period_of(pf.GRID)).items()})
        mark('signals', c); return Y
    def wall(b):
        c = time.process_time(); a = {r: sum(M[(s, r)].apply(b[s]) for s in sites) for r in sites}; mark('wall application', c); return a
    def dress(y): c = time.process_time(); b = D(y); mark('interaction', c); return b
    b0 = dress({s: inc[s].sum(2) for s in sites}); tot = signals(b0); a = wall({s: w[s]*b0[s] for s in sites}); cs = []; n = np.linalg.norm
    for j in range(1, 41):
        y = signals(dress({s: w[s]*a[s] for s in sites})); tot = lb.add(tot, y); cs.append(max(float(n(y[k][Tn])/n(tot[k][Tn])) for k in y))
        if j >= 2 and cs[-1] < fm.LIMIT and cs[-2] < fm.LIMIT: break
        c = time.process_time(); x = {}
        for s in sites:
            sq = np.sqrt(w[s]); z = sq*a[s]; x[s] = np.where(w[s] > 0, np.stack([Pi(z[:, q]) for q in range(len(cols))], 1), 0.)
        mark('time window', c); b = dress(x); a = wall({s: np.sqrt(w[s])*b[s] for s in sites})
    tot_s = sum(t.values()); r = dict(case=which, bounces=j, change=cs, signals=len(tot), cpu_s=tot_s, cpu_h=tot_s/3600, process_cpu_s=time.process_time(), wall_clock_s=time.time()-t0, parts_s=t, fits=ft); fm.jdump(f'timing_{which}.json', r); print(json.dumps(r, indent=1, default=float))


if __name__ == '__main__': run(sys.argv[1])
