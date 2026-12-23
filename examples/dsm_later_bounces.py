"""Part A of the 2026-12-23 registration: later wall bounces (method L). NEW module; frozen e and everything imported unchanged.

    a1 = M w b0,  a_(j+1) = M s T s a_j,  received through T w a_j       (s = sqrt(w), w = frozen-e order weights)

  python -m examples.dsm_later_bounces spotB            A1, A3, A4 on spot B, P1 (cached dense matrices)
  python -m examples.dsm_later_bounces screen           A2 screen at S1 (margin-8 dense matrices, representative bins)
  python -m examples.dsm_later_bounces band [workers]   A2 dense margin-4 matrices at S1, 75-225 kHz bins
  python -m examples.dsm_later_bounces match            A2 match against the case (b) residual, A3 / A4 at S1
"""
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_causal_band5 as c5, dsm_rw_assemble as ra, dsm_rw_e as re, dsm_rw_walls as rw

VERSION = 'later-bounces-1'; GRID = 'g1800'; FR = re.FROZEN; NM = da.NMAX+1
OUT = Path('outputs/dsm/later_bounces'); RES = Path('docs/research-results/dsm/later_bounces')
REP_KHZ = [30, 100, 150, 200, 300, 400, 460]; BAND = (75e3, 85e3, 215e3, 225e3); FC = 150e3


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ------------------------------------------------------------------------------------------------------------ method
def clean_T(T, floor=1e-11):
    """Table with the rounding floor removed: per bin and entry (i, j), zero above the last order with |T| >= floor."""
    n = np.arange(T.shape[1]); big = np.abs(T) >= floor; last = np.where(big.any(1), T.shape[1]-1-np.argmax(big[:, ::-1], axis=1), -1)
    return np.where(n[None, :, None, None] <= last[:, None], T, 0.)


def weights(K, margin=4, roll=3, a=.020, hard=False):
    """(nb, NMAX+1, 3) order weights; margin None: ones. hard: 1 wherever the rolled weight is > 0."""
    if margin is None: return np.ones((len(K), NM, 3))
    w = np.stack([re.mask_weights(k, NM-1, margin, roll, a=a).T for k in K]); return (w > 0).astype(float) if hard else w


def scT(T, a): return np.einsum('bnij,bnfj->bnfi', T, a)


def apply_M(Ms, b):
    out = np.zeros_like(b)
    for q, M in enumerate(Ms):
        n = M.shape[0]; out[q, :n] = np.einsum('mfinge,nge->mfi', M, b[q, :n])
    return out


def bounces(Ms, T, b0, w, J, *, repeated=False, window=None):
    """Regular coefficients a_1 .. a_J at the recess (received through T w a_j). repeated: naive (w M w) at every bounce."""
    s = np.sqrt(w)[:, :, None, :]; W = w[:, :, None, :]; on = W > 0; A = []
    a = apply_M(Ms, W*b0); A.append(a)
    for _ in range(1, J):
        x = (W if repeated else s)*a
        if window is not None: x = np.where(on, window(x), 0.)
        b = scT(T, x); a = apply_M(Ms, (W if repeated else s)*b); A.append(a)
    return A


def radius(Ms, T, w, bins=None):
    """Spectral radius of s T s M per bin (orders with w > 0)."""
    out = []
    for q in (range(len(Ms)) if bins is None else bins):
        M = Ms[q]; n = M.shape[0]; s = np.sqrt(w[q, :n]); X = M*s[:, None, :, None, None, None]*s[None, None, None, :, None, :]
        X = np.einsum('mij,mfjnge->mfinge', T[q, :n], X)*1.
        idx = np.broadcast_to((w[q, :n] > 0)[:, None, :], (n, 2, 3)).ravel()
        X = X.reshape(6*n, 6*n)[np.ix_(idx, idx)]; out.append(float(np.abs(np.linalg.eigvals(X)).max()))
    return np.array(out)


# ------------------------------------------------------------------------------------------------------------ signals
def series(inp, spec, spec_self, V=None):
    """{(m, fc): processed signal} of one received spectrum per receiver (P1b route), optionally band-weighted by V."""
    from examples import dsm_fast_signals as fs
    f = inp['f']; R = c5.R_window(f)*(1. if V is None else V); rh = inp['rh']
    return fs.series(f, {m: R*X for m, X in spec.items()}, R*spec_self, {m: rh['volt'][:, rh['ids'].index(m)] for m in spec}, inp['dt'], ra.period_of(GRID))


def receive(inp, a, T, w, G, Gs):
    b = scT(T, w[:, :, None, :]*a); CW = inp['CW']
    return {m: da.pair(CW, b, g.sum(1)) for m, g in G.items()}, da.pair(CW, b, Gs.sum(1))


def ratio(y, ref, W): return float(np.linalg.norm(y[:len(W)][W])/np.linalg.norm(ref[:len(W)][W]))


def worst(Y, ref, W): return max(ratio(Y[k], ref[k], W) for k in Y)


def diff(a, b): return {k: a[k]-b[k] for k in a}


def add(*ys): return {k: sum(y[k] for y in ys) for k in ys[0]}


# ------------------------------------------------------------------------------------------------------------ spot B
def spotB():
    t0 = time.time(); inp = ra.inputs(GRID, 'P1'); T = inp['T']; F = inp['f']; rx = inp['rx']; K = np.asarray(inp['k']).real
    ws = re.WallSet(F); Ms = [ws.M[rw.fkey(f)] for f in F]; print(f'loaded {time.time()-t0:.0f} s', flush=True)
    b0 = da.scatter(T, inp['inc'].sum(1)[:, None])[:, 0]; Pi = ra.Pi(F, ra.period_of(GRID)); PiW = ra.Pi(F, ra.period_of(GRID), t0=520e-6)
    Tc = clean_T(T); ones = weights(K, None); w4 = weights(K)
    cfg = dict(L=dict(T=T, w=w4), rep=dict(T=T, w=w4, repeated=True), m6=dict(T=T, w=weights(K, 6)), m8=dict(T=T, w=weights(K, 8)),
               hard=dict(T=T, w=weights(K, hard=True)), clean=dict(T=Tc, w=ones), L_pi=dict(T=T, w=w4, window=Pi), L_pi520=dict(T=T, w=w4, window=PiW))
    J = 3; Y = {}
    for lab, c in cfg.items():
        A = bounces(Ms, c['T'], b0, c['w'], J, repeated=c.get('repeated', False), window=c.get('window'))
        Y[lab] = [series(inp, *receive(inp, a, c['T'], c['w'], inp['G'], inp['Gs'])) for a in A]; print(f'{lab} {time.time()-t0:.0f} s', flush=True)
    bsc = da.scatter(T, inp['inc']); main = series(inp, {m: da.pairs_split(inp['CW'], bsc, inp['G'][m]) for m in rx}, da.pairs_split(inp['CW'], bsc, inp['Gs']))
    D, dt = ra.direct('P1', rx); n = min(len(next(iter(D.values()))), len(next(iter(main.values())))); t = (np.arange(n)+1)*dt; W = t <= 400e-6
    out = dict(version=VERSION, spot='B', tx='P1')
    # frozen e reproduced by bounce 1
    A_e = re.e_assembly(inp, ws, FR['margin'], FR['roll'], 'P1'); ye = ra.signals(A_e, GRID); out['bounce1_equals_frozen_e'] = worst(diff(add(main, Y['L'][0]), ye), ye, W)
    out['A3'] = {lab: {f'bounce{j+1}': worst(diff(Y[lab][j], Y['L'][j]), D, W) for j in range(J)} for lab in ('rep', 'm6', 'm8', 'hard', 'clean')}
    out['size_vs_total'] = {f'bounce{j+1}': dict(worst=worst(Y['L'][j], D, W), median=float(np.median([ratio(Y['L'][j][k], D[k], W) for k in D]))) for j in range(J)}
    rho = {lab: radius(Ms, c['T'], c['w']) for lab, c in cfg.items() if lab in ('L', 'm6', 'm8', 'hard', 'clean')}
    rho['unmasked_raw_table'] = radius(Ms, T, ones)
    out['radius'] = {lab: dict(max=float(r.max()), at_kHz=float(F[r.argmax()]/1e3), median=float(np.median(r)), over1=int((r > 1).sum()),
                               worst_rel_to_L=float(np.abs(r/rho['L']-1).max()), median_rel_to_L=float(np.median(np.abs(r/rho['L']-1)))) for lab, r in rho.items()}
    out['A4'] = causality(inp, Y, D, t, W, 'P1', rx, J, lambda m, j: ra.wall_tmin('P1', m, j))
    cmp = {}
    for lab in ('L', 'L_pi'):
        for q in range(0, J+1):
            sig = add(main, *Y[lab][:q]); rr = ra.rows(sig, D, dt, 'P1', rx, f'{lab}_{q}'); sm = ra.summary(rr); v = re.verdicts(sm)
            cmp[f'{lab}_{q}'] = dict(verdicts=v, env={f"{r['rx']}_{r['fc_kHz']:g}": r['cum']['400']['envelope'] for r in rr if r['cum']['400']['counted']},
                                     windows={k: x for k, x in sm.items() if k.startswith(('cum', 'slice'))})
            print(lab, q, {k: (round(x, 5) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
    out['compare'] = cmp
    for lab in ('L', 'L_pi'):
        e1, e2 = cmp[f'{lab}_1']['env'], cmp[f'{lab}_2']['env']; v1, v2 = cmp[f'{lab}_1']['verdicts'], cmp[f'{lab}_2']['verdicts']
        out[f'A1_{lab}'] = dict(max_row_worsening=max(e2[k]-e1[k] for k in e1), worst=(v1['worst_envelope'], v2['worst_envelope']), median=(v1['median_envelope'], v2['median_envelope']),
                                verified=bool(v2['worst_envelope'] < v1['worst_envelope'] and v2['median_envelope'] < v1['median_envelope'] and max(e2[k]-e1[k] for k in e1) <= 5e-3))
    out['t_s'] = time.time()-t0; jdump('A_spotB.json', out)
    print(json.dumps({k: v for k, v in out.items() if k not in ('compare',)}, indent=1, default=str)); return out


def causality(inp, Y, D, t, W, tx, rx, J, tmin, V=None):
    """A4: pre-arrival content and wrap per bounce, as fractions of the total defect signal and of the bounce."""
    from traxis import dsm_method as dmm
    f = inp['f']; R = c5.R_window(f)*(1. if V is None else V); res = {}; n = len(t); fcs = sorted({k[1] for k in D})
    for j in range(1, J+1):
        fl = {}
        for m in rx:
            tau = tmin(m, j); y = dmm.synth(R*np.exp(-2j*np.pi*f*tau), f, ra.period_of(GRID), t, inp['dt'])
            for fc, z in c5.direct_b(y, inp['dt'], c5.BURSTS).items():
                q = np.linalg.norm(z[W]); fl[(m, fc)] = float(np.linalg.norm(z[t < tau-10e-6])/q) if q else 0.
        r = {}
        for lab in ('L', 'L_pi'):
            pre = {k: Y[lab][j-1][k][:n]*(t < tmin(k[0], j)-10e-6) for k in D}
            own = {k: float(np.linalg.norm(pre[k])/max(np.linalg.norm(Y[lab][j-1][k][:n][W]), 1e-300)) for k in D}
            r[lab] = dict(pre_of_total=max(float(np.linalg.norm(pre[k][W])/np.linalg.norm(D[k][:n][W])) for k in D), pre_of_bounce_worst=max(own.values()),
                          pre_of_bounce_minus_filter=max(own[k]-fl[k] for k in D))
        r['wrap_no_window_of_total'] = worst(diff(Y['L'][j-1], Y['L_pi'][j-1]), D, W)
        r['window_420_vs_520_of_total'] = worst(diff(Y['L_pi520'][j-1], Y['L_pi'][j-1]), D, W); res[f'bounce{j}'] = r
    return res


# ------------------------------------------------------------------------------------------------------------ dense masked matrices at a site
def dense_masked(f, pos, nT, k_mask, margin, a=.020, nmin_chain=5000):
    """Unweighted M between the orders allowed by (margin, roll) at a site: (N+1, 2, 3, N+1, 2, 3), entries outside zero."""
    from examples import dsm_holdout4_cmp as hc, dsm_rw_fast as fa
    wt, DT0, de, dmm, pen, dw3 = fa._mods(); S, ts = hc.setup_f(f); wv, cg, k = S['wv'], S['cg'], S['k']; rb = copy.copy(S['rb']); rb.zones = []
    w = re.mask_weights(k_mask, nT, margin, FR['roll'], a=a); Nt = [int(np.flatnonzero(w[t] > 0).max()) for t in range(3)]; N = max(Nt)
    weight = fa._weight(cg); Dmax = max(rw.CFG['D_s'], cg*rw.CFG['tau2']); tim = dict(setup=ts)
    wp = dw3.WallPaths3(pos, pos, rw.L[0], rw.L[1], Dmax, N, split_switches=True, taper=0., correction=False, corner_parts=('ray',))
    one = [q for q in wp.paths if not (q[1] and q[2])]; cor = [q for q in wp.paths if q[1] and q[2]]
    M = np.zeros((N+1, 2, 3, N+1, 2, 3), complex); kw = dict(chunk=20000, path_weight=weight, nweights=1, nalpha_per=2., nmin=128)
    for lab, paths in (('one', one), ('cray', cor)):
        t = time.perf_counter()
        for i in range(3):
            cols = [(n, fm) for n in range(Nt[i]+1) for fm in (0, 1) if not (n == 0 and fm == 1)]; bb = np.zeros((len(cols), N+1, 2, 3), complex)
            for j, (n, fm) in enumerate(cols): bb[j, n, fm, i] = 1.
            y = wp.apply(bb, wv.k, rb, [N]*3, paths=paths, **kw)
            for j, (n, fm) in enumerate(cols): M[:, :, :, n, fm, i] += y[j]
        tim[lab] = time.perf_counter()-t
    t = time.perf_counter(); C = {}
    for D, xw, yw, gap in cor:
        for i in (0, 2):
            g = weight(D, i)
            if g == 0: continue
            for ch in pen.chains(wp, xw, yw, k, rb, i, pen.grid(wp, xw, yw, k, nmin=nmin_chain)):
                if ch['conv']: C[(i, ch['tj'])] = C.get((i, ch['tj']), 0.)+g*pen.pencil_exp_fast(ch, N, mu_max=Nt[ch['tj']], nu_max=Nt[i])[0]
    for (i, tj), c in C.items(): M[:, :, tj, :, :, i] += pen.pencil_basis(c, i, tj, N)
    tim['cconv'] = time.perf_counter()-t
    on = (w[:, :N+1] > 0).T[:, None, :]; M = M*on[:, :, :, None, None, None]*on[None, None, None]
    if not np.isfinite(M).all(): raise ArithmeticError('non-finite')
    hc._SET.pop(rw.fkey(f), None); return M, dict(f=float(f), N=N, Nt=Nt, t=tim, mb=M.nbytes/1e6)


def _mpath(site, margin, f): return OUT/f'{site}_m{margin}'/f'{rw.fkey(f)}.npz'


def _dense_worker(args):
    site, q, f, margin = args; from examples import dsm_holdout4_cmp as hc
    p = _mpath(site, margin, f)
    try:
        if p.exists(): return dict(f=f, cached=True)
        import psutil
        z = np.load(hc.COLS); M, info = dense_masked(f, hc.POS[site], int(z[f'nT_{site}'][q]), z['k'][q], margin, a=hc.A_SITE[site])
        info['rss_mb'] = psutil.Process().memory_info().peak_wset/1e6
        p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix('.tmp.npz'); np.savez(tmp, M=M, info=json.dumps(info), version=VERSION); os.replace(tmp, p); return info
    except Exception as e: return dict(f=f, error=f'{type(e).__name__}: {e}')


def build(site, margin, freqs_sel, workers):
    import multiprocessing as mp
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    F = rw.grid_freqs(GRID); args = [(site, int(q), float(F[q]), margin) for q in sorted(freqs_sel, key=lambda q: -F[q])]; t0 = time.time(); bad = 0
    with mp.get_context('spawn').Pool(workers) as P:
        for n, r in enumerate(P.imap_unordered(_dense_worker, args)):
            bad += 'error' in r
            if 'error' in r or n % 20 == 0 or n == len(args)-1: print(f'{site} m{margin} {n+1}/{len(args)} {time.time()-t0:.0f} s {json.dumps(r)[:260]}', flush=True)
    print('done', bad, 'errors', f'{time.time()-t0:.0f} s', flush=True); return bad


def rep_bins(): F = rw.grid_freqs(GRID); return [int(np.argmin(np.abs(F-x*1e3))) for x in REP_KHZ]


def band_bins(): F = rw.grid_freqs(GRID); return np.flatnonzero((F > BAND[0]) & (F < BAND[3]))


def screen(workers=4):
    from examples import dsm_holdout4_cmp as hc
    build('S1', 8, rep_bins(), workers); z = np.load(hc.COLS); F = z['f']; T = hc.table_full('S1'); out = []
    for q in rep_bins():
        d = np.load(_mpath('S1', 8, F[q])); M = d['M']; K = z['k'][q][None]; row = json.loads(str(d['info']))
        for mg in (4, 6, 8): row[f'rho_m{mg}'] = float(radius([M], T[q][None], weights(K, mg))[0])
        row['rho_clean_table_m8_hard'] = float(radius([M], clean_T(T[q][None]), weights(K, 8, hard=True))[0]); row['rho_raw_table_m8_hard'] = float(radius([M], T[q][None], weights(K, 8, hard=True))[0])
        out.append(row); print(json.dumps(row), flush=True)
    jdump('A2_screen_S1.json', dict(version=VERSION, rows=out)); return out


def Vband(f):
    a, b, c, d = BAND; f = np.asarray(f, float); v = np.where((f >= b) & (f <= c), 1., 0.)
    m = (f > a) & (f < b); v[m] = .5*(1-np.cos(np.pi*(f[m]-a)/(b-a))); m = (f > c) & (f < d); v[m] = .5*(1+np.cos(np.pi*(f[m]-c)/(d-c))); return v


def tmin_S1(m, j):
    from examples import dsm_holdout4_cmp as hc, dsm_stage6_second_hits as sh
    c = np.array(hc.POS['S1']); P = lambda q: np.array(sh.PZT8[q], float)/1e3; e = min(c[0], c[1], .5-c[0], .5-c[1]); r = hc.A_SITE['S1']
    return ((np.linalg.norm(P('P1')-c)-r-ra.R_PZT)+j*2*(e-r)+(np.linalg.norm(P(m)-c)-r-ra.R_PZT))/ra.C_S0


def band_filter(y, dt):
    """Zero-phase band window V on a time record (the direct signal's counterpart of the weight on the method spectra)."""
    n = len(y); N = 8*n; X = np.fft.rfft(y, N); return np.fft.irfft(X*Vband(np.fft.rfftfreq(N, dt)), N)[:n]


def match(J=3):
    from scipy.signal import correlate
    from examples import dsm_holdout4_cmp as hc
    t0 = time.time(); inp = hc.inputs(); z = np.load(hc.COLS); F = inp['f']; T = inp['T']['S1']; K = z['k']; b0 = z['S1_S1']; sel = band_bins()
    Ms = [np.zeros((1, 2, 3, 1, 2, 3), complex)]*len(F)
    for q in sel: Ms[q] = np.load(_mpath('S1', 4, F[q]))['M']
    V = Vband(F); G = {m: inp[f'G_S1_{m}'] for m in hc.RX}; Gs = inp['Gs_S1']; w4 = weights(K); Pi = ra.Pi(F, ra.period_of(GRID)); PiW = ra.Pi(F, ra.period_of(GRID), t0=520e-6)
    cfg = dict(L={}, rep=dict(repeated=True), hard=dict(w=weights(K, hard=True)), L_pi=dict(window=Pi), L_pi520=dict(window=PiW)); Y = {}
    for lab, c in cfg.items():
        w = c.get('w', w4); A = bounces(Ms, T, b0, w, J, repeated=c.get('repeated', False), window=c.get('window'))
        Y[lab] = [{k: y for k, y in series(inp, *receive(inp, a, T, w, G, Gs), V=V).items() if k[1] == FC} for a in A]
    P, Ps = hc.spectra(inp, 'S1', True); fe = {k: y for k, y in series(inp, P, Ps, V=V).items() if k[1] == FC}
    P0, Ps0 = hc.spectra(inp, 'S1', False); main = {k: y for k, y in series(inp, P0, Ps0, V=V).items() if k[1] == FC}
    D, dt = hc.direct('S1'); D = {k: band_filter(y, dt) for k, y in D.items() if k[1] == FC}; n = min(len(next(iter(D.values()))), len(next(iter(fe.values()))))
    t = (np.arange(n)+1)*dt; W = t <= 400e-6; out = dict(version=VERSION, fc_kHz=FC/1e3, bins=len(sel), rx={})
    out['bounce1_equals_frozen_e'] = worst(diff(add(main, Y['L'][0]), fe), fe, W); L1 = int(round(1/FC/dt))
    for m in hc.RX:
        k = (m, FC); d = D[k][:n][W]; r = (D[k][:n]-fe[k][:n])[W]; row = dict(residual_of_total=float(np.linalg.norm(r)/np.linalg.norm(d)))
        for lab in ('L', 'L_pi'):
            for q in range(2, J+1):
                x = sum(Y[lab][j][k][:n] for j in range(1, q))[W]; c = correlate(r, x, mode='full', method='fft'); mid = len(r)-1; seg = c[mid-L1:mid+L1+1]
                row[f'{lab}_J{q}'] = dict(left=float(np.linalg.norm(r-x)/np.linalg.norm(r)), corr=float(np.vdot(r, x)/np.linalg.norm(r)/np.linalg.norm(x)),
                                          lag_periods=float((int(np.argmax(seg))-L1)*dt*FC), size=float(np.vdot(x, r)/np.vdot(x, x)), error_of_total_after=float(np.linalg.norm(r-x)/np.linalg.norm(d)))
        row['slices'] = {f'{a}-{b}': dict(residual=float(np.linalg.norm(r[(t[W]*1e6 > a) & (t[W]*1e6 <= b)])/np.linalg.norm(d)),
                                          after=float(np.linalg.norm((r-sum(Y['L_pi'][j][k][:n] for j in range(1, J))[W])[(t[W]*1e6 > a) & (t[W]*1e6 <= b)])/np.linalg.norm(d)))
                         for a, b in ((0, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 400))}
        out['rx'][m] = row
    ok = lambda x: bool(x['left'] <= .5 and x['corr'] >= .85 and abs(x['lag_periods']) <= .1 and .8 <= x['size'] <= 1.2)
    out['match'] = {f'{lab}_J{q}': all(ok(out['rx'][m][f'{lab}_J{q}']) for m in hc.RX) for lab in ('L', 'L_pi') for q in range(2, J+1)}
    out['third_needed'] = {m: out['rx'][m]['L_pi_J3']['left'] < .9*out['rx'][m]['L_pi_J2']['left'] for m in hc.RX}
    out['A3'] = {lab: {f'bounce{j+1}': worst(diff(Y[lab][j], Y['L'][j]), D, W) for j in range(J)} for lab in ('rep', 'hard')}
    out['size_of_total'] = {f'bounce{j+1}': worst(Y['L'][j], D, W) for j in range(J)}
    rho = radius([Ms[q] for q in sel], T[sel], w4[sel]); out['radius_band'] = dict(max=float(rho.max()), at_kHz=float(F[sel][rho.argmax()]/1e3), median=float(np.median(rho)), over1=int((rho > 1).sum()))
    out['A4'] = causality(inp, Y, D, t, W, 'P1', hc.RX, J, tmin_S1, V=V)
    np.savez(OUT/'match_series.npz', t=t, **{f'd_{m}': D[(m, FC)][:n] for m in hc.RX}, **{f'fe_{m}': fe[(m, FC)][:n] for m in hc.RX},
             **{f'b{j+1}_{m}': Y['L_pi'][j][(m, FC)][:n] for m in hc.RX for j in range(J)})
    out['t_s'] = time.time()-t0; jdump('A2_match_S1.json', out); print(json.dumps(out, indent=1)); return out


if __name__ == '__main__':
    a = sys.argv[1:]
    {'spotB': spotB, 'screen': lambda: screen(*(int(x) for x in a[1:])), 'band': lambda: build('S1', 4, band_bins(), *([int(x) for x in a[1:]] or [5])), 'match': match}[a[0]]()
