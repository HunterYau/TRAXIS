"""Amendment 3 checks of the wall matrices v3 at single bins (docs/dsm-stage5-amendment3.md; free plate, recesses A, B):
  python -m examples.dsm_walls3_checks k0 <bin>    -> docs/research-results/dsm/stage5/walls3/k0_<bin>.json
  python -m examples.dsm_walls3_checks bin <bin>   -> docs/research-results/dsm/stage5/walls3/check_<bin>.json
The main builds (B->B, A->B, B->A) are saved, versioned, in outputs/dsm/walls3 and reused by the full build.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import hankel2, jv

from examples import dsm_walls3_tables as w3
from examples.dsm_assemble import BINS, load_table

OUT = Path('docs/research-results/dsm/stage5/walls3')
ONE = lambda p: not (p[1] and p[2]); COR = lambda p: bool(p[1] and p[2]); LAB = 'S0 A0 SH0'.split()


def jdump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def rho(T, bi, M, waves):
    n = M.shape[0]; TM = np.einsum('mij,mfjngk->mfingk', T[bi, :n], M); K = np.zeros((n, 2, 3), bool)
    for i in waves: K[:, :, i] = True
    K[0, 1, :] = False; idx = np.flatnonzero(K.ravel()); A = TM.reshape(n*6, n*6)[np.ix_(idx, idx)]
    return float(np.abs(np.linalg.eigvals(A)).max())


def blocks(M, NO=2):
    out = {}
    for a in range(3):
        for b in range(3):
            v = float(np.abs(M[:NO+1, :, a, :NO+1, :, b]).max())
            if v > 1e-12: out[f'{LAB[a]}<-{LAB[b]}'] = v
    return out


def ident(kt, nopole=None):
    return np.broadcast_to(np.eye(3, dtype=complex), (len(np.atleast_1d(kt)), 3, 3)).copy()


def k0(bi):
    """R = identity: full v3 operator vs exact image fields (60 points within 20 mm), per path, type, source order."""
    from examples import dsm_wall_tables as wt
    from examples.dsm_stage1 import DT0
    from traxis import dsm_method as dmm, dsm_walls as dw, dsm_walls3 as dw3
    t0 = time.time(); T, _ = load_table(); nT = wt.n_table(T[bi]); c = wt.CFG['free']
    k = dmm.Waves(dmm.plate_cells(), BINS[bi], DT0).k.real.astype(float)
    rng = np.random.default_rng(0); rr = .02*np.sqrt(rng.random(60)); th = 2*np.pi*rng.random(60); px, py = rr*np.cos(th), rr*np.sin(th)
    def basis(fam, i, n, x, y, kind):
        r = np.hypot(x, y); t = np.arctan2(y, x); Z = hankel2(n, k[i]*r) if kind == 'H' else jv(n, k[i]*r)
        return Z*dw._trig(fam, i, n, t)
    orders = sorted({0, 3, 12, nT} & set(range(nT+1)) | {nT}); res = {}; worst = {}; coef = 0.
    for s, r in (('B', 'B'), ('A', 'B')):
        src, rec = c['pos'][s], c['pos'][r]; wp = dw3.WallPaths3(src, rec, *c['L'], 1.52, nT, guards=False, corner_parts=('ray',)); E = wp.E   # R = identity: no converting chains
        def mirror(e, x, y):
            psi, X = E[e]; nx, ny = math.cos(psi), math.sin(psi); d = x*nx+y*ny-X; return x-2*d*nx, y-2*d*ny
        for path in wp.paths:
            D, xw, yw, gap = path; key = 'corner' if (xw and yw) else 'one-axis'
            for i in range(3):
                for n in orders:
                    for fam in (0, 1):
                        if n == 0 and fam == 1: continue
                        b = np.zeros((1, nT+1, 2, 3), complex); b[0, n, fam, i] = 1.
                        a = wp.apply(b, k, ident, [nT]*3, paths=[path])[0]
                        f = sum(a[m, fm, i]*basis(fm, i, m, px, py, 'J') for m in range(nT+1) for fm in (0, 1))
                        qx, qy = px+rec[0]-src[0], py+rec[1]-src[1]
                        for e in reversed(xw+yw): qx, qy = mirror(e, qx, qy)
                        ref = basis(fam, i, n, qx, qy, 'H'); err = float(np.linalg.norm(f-ref)/np.linalg.norm(ref))
                        kk = f'{key} n={n}'; worst[kk] = max(worst.get(kk, 0.), err)
            if xw and yw and D < 1.0:          # corner G vs v2 spectral with R = identity (report)
                old = dw.WallPaths(src, rec, *c['L'], 1.52, nT)
                for i in range(3):
                    G = dw3.image_graf(E, xw, yw, wp.shift, k[i], i, nT)
                    cols = [(n, f) for n in range(nT+1) for f in (0, 1) if not (n == 0 and f == 1)]
                    bb = np.zeros((len(cols), nT+1, 2, 3), complex)
                    for j, (n, f) in enumerate(cols): bb[j, n, f, i] = 1.
                    A = old.apply(bb, k, ident, [nT]*3, paths=[path])
                    X = np.array([[G[m, fm, n, f] for (n, f) in cols] for m in range(nT+1) for fm in (0, 1) if not (i == 2 and m == 0 and fm == 1)])
                    Y = np.array([[A[j, m, fm, i] for j in range(len(cols))] for m in range(nT+1) for fm in (0, 1) if not (i == 2 and m == 0 and fm == 1)])
                    coef = max(coef, float(np.abs(X-Y).max()/np.abs(X).max()))
        res[f'{s}->{r}'] = dict(paths=len(wp.paths))
    passed = max(worst.values()) <= 1e-6
    out = dict(test='K0 (amendment 3): v3 operator with R = identity vs exact image fields; 60 points within 20 mm; limit 1e-6',
               bin=bi, f_kHz=round(BINS[bi]/1e3, 2), k=k, nT=nT, orders=orders, worst_by_class_and_order=worst, worst=max(worst.values()),
               passed=passed, report_corner_G_vs_v2_spectral_coef_rel=coef, pairs=res, t_s=time.time()-t0)
    jdump(f'k0_{bi:03d}.json', out); print(json.dumps(out, indent=1, default=str)); return out


def k0fix(bi):
    """K0 as fixed in amendment 3 addendum A (limit 1e-6): K0a Graf (N = 60) vs pointwise exact image field (60 points within
    20 mm), every path / type, source orders 0, 3, 12, nT; K0b v3 operator (R = identity) coefficients, orders <= nT, vs
    the exact image coefficients, every path / type, by order block (relative to the block max)."""
    from examples import dsm_wall_tables as wt
    from examples.dsm_stage1 import DT0
    from traxis import dsm_method as dmm, dsm_walls as dw, dsm_walls3 as dw3
    t0 = time.time(); T, _ = load_table(); nT = wt.n_table(T[bi]); c = wt.CFG['free']; NB = 60
    k = dmm.Waves(dmm.plate_cells(), BINS[bi], DT0).k.real.astype(float)
    rng = np.random.default_rng(0); rr = .02*np.sqrt(rng.random(60)); th = 2*np.pi*rng.random(60); px, py = rr*np.cos(th), rr*np.sin(th)
    def basis(fam, i, n, x, y, kind):
        r = np.hypot(x, y); t = np.arctan2(y, x); Z = hankel2(n, k[i]*r) if kind == 'H' else jv(n, k[i]*r)
        return Z*dw._trig(fam, i, n, t)
    orders = sorted({0, 3, 12, nT} & set(range(nT+1)) | {nT}); a_w = {}; b_w = {}
    for s, r in (('B', 'B'), ('A', 'B')):
        src, rec = c['pos'][s], c['pos'][r]; wp = dw3.WallPaths3(src, rec, *c['L'], 1.52, nT, guards=False, corner_parts=('ray',)); E = wp.E
        def mirror(e, x, y):
            psi, X = E[e]; nx, ny = math.cos(psi), math.sin(psi); d = x*nx+y*ny-X; return x-2*d*nx, y-2*d*ny
        for path in wp.paths:
            D, xw, yw, gap = path; key = 'corner' if (xw and yw) else 'one-axis'
            for i in range(3):
                G = dw3.image_graf(E, xw, yw, wp.shift, k[i], i, NB)
                for n in orders:
                    for fam in (0, 1):
                        if n == 0 and fam == 1: continue
                        qx, qy = px+wp.shift[0], py+wp.shift[1]
                        for e in reversed(xw+yw): qx, qy = mirror(e, qx, qy)
                        ref = basis(fam, i, n, qx, qy, 'H'); f = sum(G[m, fm, n, fam]*basis(fm, i, m, px, py, 'J') for m in range(NB+1) for fm in (0, 1))
                        kk = f'{key} n={n}'; a_w[kk] = max(a_w.get(kk, 0.), float(np.linalg.norm(f-ref)/np.linalg.norm(ref)))
                Gt = dw3.image_graf(E, xw, yw, wp.shift, k[i], i, nT)
                cols = [(n, f) for n in range(nT+1) for f in (0, 1) if not (n == 0 and f == 1)]
                bb = np.zeros((len(cols), nT+1, 2, 3), complex)
                for j, (n, f) in enumerate(cols): bb[j, n, f, i] = 1.
                A = wp.apply(bb, k, ident, [nT]*3, paths=[path])
                blocks = [(lo, min(hi, nT)) for lo, hi in ((0, 4), (5, 8), (9, nT)) if lo <= nT]
                for rlo, rhi in blocks:              # receiver block x source block, all 9 combinations (Codex review)
                    for slo, shi in blocks:
                        X = np.array([[Gt[m, fm, n, f] for (n, f) in cols if slo <= n <= shi] for m in range(rlo, rhi+1) for fm in (0, 1)])
                        Y = np.array([[A[j, m, fm, i] for j, (n, f) in enumerate(cols) if slo <= n <= shi] for m in range(rlo, rhi+1) for fm in (0, 1)])
                        kk = f'{key} orders {rlo}-{rhi}' if (rlo, rhi) == (slo, shi) else f'{key} rec {rlo}-{rhi} <- src {slo}-{shi}'
                        b_w[kk] = max(b_w.get(kk, 0.), float(np.abs(X-Y).max()/max(np.abs(X).max(), 1e-300)))
    worst = max(list(a_w.values())+list(b_w.values()))
    out = dict(test='K0 fixed (amendment 3 addendum A): K0a Graf N=60 vs pointwise exact; K0b v3 coefficients vs exact image coefficients; limit 1e-6',
               bin=bi, f_kHz=round(BINS[bi]/1e3, 2), nT=nT, K0a=a_w, K0b=b_w, worst=worst, passed=worst <= 1e-6, t_s=time.time()-t0)
    jdump(f'k0fix_{bi:03d}.json', out); print(json.dumps(out, indent=1, default=str)); return out


def check(bi):
    T, _ = load_table(); t0 = time.time(); ctx = {}; res = dict(bin=bi, f_kHz=round(BINS[bi]/1e3, 2)); runs = {}; guards = []

    def run(name, *a, **kw):
        t = time.time()
        try:
            out = w3.build_bin(*a, T=T, ctx=ctx, **kw)
        except Exception as e:
            guards.append(f'{name}: {type(e).__name__}: {e}'); runs[name] = dict(error=str(e)); return None
        info = out if isinstance(out, dict) else out[0]
        runs[name] = {k: info.get(k) for k in ('t_s', 'peak_alloc_MB', 'rss_MB', 'paths', 'corner_paths', 'nT', 'g1_max', 'g2_max',
                                               'gain_max', 'e1_dropped', 'switches', 'finite', 'direct_R_failures', 'cached')}
        runs[name]['wall_s'] = time.time()-t
        return out

    # main builds (saved, reused later); then load M and M_corr
    for s, r in (('B', 'B'), ('A', 'B'), ('B', 'A')): run(f'main {s}->{r}', 'free', s, r, bi)
    if guards:                                       # a failed main build: record the K1 failure, never load an older file
        res.update({'K1 guard errors': guards, 'K1 passed': False, 'runs': runs, 't_s': time.time()-t0}); jdump(f'check_{bi:03d}.json', res); return res
    def load(s, r):
        return w3.load_parts('free', s, r, bi)        # version-checked (Codex review)
    parts = {}
    for s, r in (('B', 'B'), ('A', 'B'), ('B', 'A')):
        M, Mc = load(s, r)
        o = run(f'one-axis {s}->{r}', 'free', s, r, bi, save=False, paths=ONE)
        y = run(f'corner ray {s}->{r}', 'free', s, r, bi, save=False, paths=COR, corner_parts=('ray',), correction=False)
        if o is None or y is None: continue
        Mo = o[1][0] if isinstance(o[1], tuple) else o[1]; My = y[1]
        parts[(s, r)] = {'one-axis': Mo, 'corner ray': My, 'corner conv': M-Mo-My, 'corr': Mc, 'main': M, 'main + corr': M+Mc}
    # K2
    if ('B', 'B') in parts:
        res['K2 B->B'] = {k: dict(rho_all=rho(T, bi, X, (0, 1, 2)), rho_S0SH0=rho(T, bi, X, (0, 2)), rho_A0=rho(T, bi, X, (1,)),
                                   max_low_blocks=blocks(X)) for k, X in parts[('B', 'B')].items()}
        X = parts[('B', 'B')]; lo = lambda Z, n: np.abs(Z[:n+1, :, :, :n+1]).max()
        res['corr / ray (B->B)'] = {f'orders<={n}': dict(corr=float(lo(X['corr'], n)), ray=float(lo(X['corner ray'], n)),
                                                         conv=float(lo(X['corner conv'], n)), one_axis=float(lo(X['one-axis'], n)))
                                    for n in (0, 2, 4, X['main'].shape[0]-1)}
    # K3: corner real segment, nalpha_per 4 / nmin 256 vs 2 / 128; taper 0.15 vs 0
    if ('B', 'B') in parts:
        k3 = {}; ref_conv, ref_corr = parts[('B', 'B')]['corner conv'], parts[('B', 'B')]['corr']
        for name, kw in (('nalpha 4 / nmin 256', dict(nalpha_per=4., nmin=256)), ('taper 0.15', dict(taper=.15))):
            z = run(f'K3 {name}', 'free', 'B', 'B', bi, save=False, paths=COR, corner_parts=('conv',), **kw)
            if z is None: continue
            Mconv, Mcorr = z[1]
            for lab, X, Y in (('conv', Mconv, ref_conv), ('corr', Mcorr, ref_corr)):
                sc = np.abs(Y[:5, :, :, :5]).max(); d = np.abs((X-Y)[:5, :, :, :5]).max()
                k3[f'{name}: {lab}'] = dict(rel_low=float(d/sc), rel_all=float(np.abs(X-Y).max()/np.abs(Y).max()), blocks_diff=blocks(X-Y))
        res['K3'] = k3
    # K4: reciprocity A->B vs B->A, orders <= 4, eps-normalised, by class
    if ('A', 'B') in parts and ('B', 'A') in parts:
        NO = 4; ep = np.where(np.arange(NO+1) == 0, 1., 2.); k4 = {}
        for name in ('one-axis', 'corner ray', 'corner conv', 'corr', 'main', 'main + corr'):
            MAB = parts[('A', 'B')][name][:NO+1, :, :, :NO+1]; MBA = parts[('B', 'A')][name][:NO+1, :, :, :NO+1]
            X = MAB/ep[:, None, None, None, None, None]; Y = np.transpose(MBA, (3, 4, 5, 0, 1, 2))/ep[None, None, None, :, None, None]
            msk = np.ones(X.shape, bool); msk[0, 1] = False; msk[:, :, :, 0, 1] = False; sc = np.abs(X[msk]).max()
            bl = {}
            for a_ in range(3):
                for b_ in range(3):
                    xa, ya = X[:, :, a_, :, :, b_], Y[:, :, a_, :, :, b_]
                    if np.abs(xa).max() > 1e-6*sc: bl[f'{LAB[a_]}<-{LAB[b_]}'] = float(np.abs(xa-ya).max()/sc)
            k4[name] = dict(asym=float(np.abs(X-Y)[msk].max()/sc), max_abs=float(sc), blocks=bl)
        res['K4 reciprocity A<->B (orders <= 4)'] = k4
    res['K1 guard errors'] = guards; res['K1 passed'] = not guards; res['runs'] = runs; res['t_s'] = time.time()-t0
    jdump(f'check_{bi:03d}.json', res); print(json.dumps({k: v for k, v in res.items() if k != 'runs'}, indent=1, default=str)); return res


if __name__ == '__main__':
    {'k0': k0, 'k0fix': k0fix, 'bin': check}[sys.argv[1]](int(sys.argv[2]))
