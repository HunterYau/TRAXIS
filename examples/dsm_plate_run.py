"""Part B: one-defect plate, end to end, with the fast fits (N6), walls (N1-N5, N8) and synthesis (N7). NEW module.

  python -m examples.dsm_plate_run plate [nodes drop]           spot B, all 8 transmitters, measured CPU time from process start
  python -m examples.dsm_plate_run total <S1|S2|B> [nodes drop] registered acceptance: fits + walls + synthesis against the reference
"""
import json
import os
import sys
import time

import numpy as np

from examples import dsm_assemble as da, dsm_fits_fast as ff, dsm_plate_fast as pf, dsm_stage6 as s6

ALL = tuple(f'P{i}' for i in range(1, 9)); NODES, DROP = 160, 1e-3; VERSION = 'plate-run-1'


def transform(j):
    if j == 0: return None
    R, t = s6.OPS[j]; R = np.asarray(R, float); t = np.asarray(t, float)/1e3; return R, lambda xy: (R@xy.T).T+t


def fits(plain, runs, centre_mm, want, tim):
    """{(m, charge): (nb, parts, NM, 2, 3)} for want = {m: charges}; runs {P1: run, ...}. Patches of the same mesh patch and
    image are solved together (same nodes, several transmitters)."""
    out = {}; jobs = {}
    for m, ch in want.items():
        s, j = s6.source_of(m); g = s6.group_at(runs[s], s6.g_inv(j, centre_mm)); jobs.setdefault((g, j), []).append((m, s, ch))
    for (g, j), L in jobs.items():
        c0 = time.process_time(); info = {}; R = ff.fit(plain, [(runs[s], ch) for m, s, ch in L], g, np.asarray(centre_mm, float)/1e3, t_split=s6.T_SPLIT, transform=transform(j), info=info)
        for (m, s, ch), r in zip(L, R):
            for c, x in zip(ch, r): out[(m, c)] = x
        tim.append(('+'.join(x[0] for x in L), g, info[g], sum(len(x[2]) for x in L), round(time.process_time()-c0, 2)))
    return out


def wall_part(mat, pos, a, nT, b0, nodes, drop, T):
    """b0 (nb, C, NM, 2, 3) scattered columns -> first wall bounce a (nb, C, ...), output-weighted."""
    w, Nt = pf.mask(mat.k, a, nT); W = pf.Wall(mat, pos, pos, Nt, Nt, nodes=nodes, drop=drop, kaR=a); return W.apply(b0*w[:, None, :, None, :])*w[:, None, :, None, :], W


def plate(nodes=NODES, drop=DROP, centre=(300, 150), a=.020):
    c00 = time.process_time(); t0 = time.time(); t = {'python + imports': c00}
    from examples import dsm_fast_signals as fs, dsm_rw_assemble as ra, dsm_rw_walls as rw, dsm_causal_band5 as c5
    from examples.dsm_holdout4_cmp import n_table, table_full
    mark = lambda k, c0: t.__setitem__(k, t.get(k, 0.)+time.process_time()-c0)
    c0 = time.process_time(); mat = pf.Material(); F = mat.f; runs = {s: s6.run(f'healthy_{s}_map') for s in ('P1', 'P2')}; T = table_full('S1'); nT = np.array([n_table(x) for x in T]); CW = cw_table(F, runs['P1']['dt']); mark('load tables', c0)       # S1 and spot B have the same 40 x 2 mm recess
    c0 = time.process_time(); plain = ff.Plain(); plain.pinvs(); mark('load fit data', c0)
    c0 = time.process_time(); ftim = []; fit = fits(plain, runs, centre, {m: (False, True) for m in ALL}, ftim); mark('fits', c0)
    c0 = time.process_time(); inc = np.stack([fit[(m, False)] for m in ALL], 1); bsc = np.einsum('bnij,bcpnfj->bcpnfi', T, inc); mark('scattering', c0)
    c0 = time.process_time(); aw, W = wall_part(mat, np.array(centre)/1e3, a, nT, bsc.sum(2), nodes, drop, T); mark('walls', c0)
    c0 = time.process_time(); b1 = np.einsum('bnij,bcnfj->bcnfi', T, aw); R = c5.R_window(F); Y = {}; P = {}
    for c, m in enumerate(ALL):
        s, j = s6.source_of(m); inv = {x: next(y for y in ALL if np.allclose(s6.g_apply(j, s6.PZT8[y]), s6.PZT8[x])) for x in ALL}; X = {x: da.pairs_split(CW, bsc[:, c], fit[(x, True)])+da.pair(CW, b1[:, c], fit[(x, True)].sum(1)) for x in ALL}
        vh = {x: runs[s]['volt'][:, runs[s]['ids'].index(inv[x])] for x in ALL if x != m}; Y[m] = fs.series(F, {x: R*X[x] for x in ALL if x != m}, R*X[m], vh, runs[s]['dt'], ra.period_of(pf.GRID)); P[m] = X
    mark('assembly + synthesis', c0); tot = time.process_time()
    rec = [float(np.linalg.norm(P[a_][b_]-P[b_][a_])/np.linalg.norm(P[a_][b_])) for a_ in ALL for b_ in ALL if a_ < b_]
    res = dict(version=VERSION, case=f'spot B {centre}, 8 transmitters', nodes=W.nodes, drop=drop, chains=W.count, cpu_s=tot, cpu_h=tot/3600, wall_clock_s=time.time()-t0, parts_s=t, wall_parts_s=W.t, fits_each=ftim, signals=sum(len(y) for y in Y.values()), reciprocity=dict(worst=max(rec), median=float(np.median(rec))))
    print(json.dumps(res, indent=1, default=float)); pf.jdump('plate_B_8tx.json', res); return res, Y


def cw_table(F, dt):
    """Pairing constants W on the 1800 us grid, cached (material and transducer only)."""
    p = pf.CACHE.parent/'CW.npy'
    if p.exists(): return np.load(p)
    from examples import dsm_grid1800 as g
    fr, W = [np.asarray(da.BINS, float)], [da.W_table(dt)]
    from examples import dsm_holdout4_cmp as hc
    for key in ('a', 'b'):
        g.use_band(key)
        try: W.append(g.W_mid(dt)); fr.append(hc._bins(key))
        finally: g.use_band('a')
    fr = np.concatenate(fr); o = np.argsort(fr); C = np.concatenate(W)[o]
    if np.abs(fr[o]-F).max() > 1e-3: raise RuntimeError('bins')
    np.save(p, C); return C


def total(case, nodes=NODES, drop=DROP):
    from examples import dsm_holdout4_cmp as hc, dsm_later_bounces as lb
    c = pf.case_inputs(case); inp = c['inp']; mat = pf.Material(); plain = ff.Plain(); T = c['T']; rx = list(c['G']); ref = {k: c['main'][k]+v for k, v in c['receive'](c['ref'][:, 0]).items()}
    runs = {s: s6.run(f'healthy_{s}_map') for s in ('P1', 'P2')} if case == 'B' else {'P1': inp['rh']}; ctr = (300, 150) if case == 'B' else tuple(hc.SITES[case][0]); tim = []; ga = s6.group_at
    if case != 'B': s6.group_at = hc.group_at
    fit = fits(plain, runs, ctr, {'P1': (False, True), **{m: (True,) for m in rx}}, tim); s6.group_at = ga; b = da.scatter(T, fit[('P1', False)]); aw, W = wall_part(mat, c['pos'], c['a'], c['nT'], b.sum(1)[:, None], nodes, drop, T)
    G = {m: fit[(m, True)] for m in rx}; Gs = fit[('P1', True)]; one = np.ones((len(mat.f), pf.NM, 3)); main = lb.series(inp, {m: da.pairs_split(inp['CW'], b, g) for m, g in G.items()}, da.pairs_split(inp['CW'], b, Gs)); wl = lb.series(inp, *lb.receive(inp, aw[:, 0], T, one, G, Gs))
    dt = inp['dt']; t = (np.arange(len(next(iter(main.values()))))+1)*dt; Q = t <= 400e-6; n = np.linalg.norm; v = {f'{k[0]}_{k[1]/1e3:g}': float(n((main[k]+wl[k]-ref[k])[Q])/n(ref[k][Q])) for k in ref}; vf = {k: float(n((main[k]-c['main'][k])[Q])/n(ref[k][Q])) for k in ref}
    top = sorted(v.items(), key=lambda q: -q[1])[:5]; res = dict(version=VERSION, case=case, nodes=W.nodes, drop=drop, worst=max(v.values()), median=float(np.median(list(v.values()))), over=int(sum(x > 5e-3 for x in v.values())), rows=len(v), fits_only_worst=max(vf.values()), top=top, fits_each=tim, passed=bool(max(v.values()) <= 5e-3))
    print(json.dumps(res, default=float), flush=True); pf.jdump(f'total_{case}.json', dict(res, all=v)); return res


if __name__ == '__main__':
    a = sys.argv[1:]; num = lambda x: float(x) if '.' in x or 'e' in x else int(x)
    if a[0] == 'plate': plate(*(num(x) for x in a[1:]))
    elif a[0] == 'total': total(a[1], *(num(x) for x in a[2:]))
