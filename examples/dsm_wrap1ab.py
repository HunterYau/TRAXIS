"""Tests 1a (per-round end tapers) and 1b (order weight smooth in frequency) on the 900 us grid
(docs/dsm-stage6-ray-walls-protocol.md, registered in 8a0b78d). NEW module; processing = the b-P1b route."""
import json
import sys
import time

import numpy as np
from scipy.fft import irfft, rfft

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_stage6 as s6, dsm_causal_band5 as c5, dsm_interact2 as i2
from examples import dsm_stage6_second_hits as sh
from examples import dsm_wrap_remedies as wr
from examples.dsm_expwin import KIDX, NC, TC

VERSION = 'wrap1ab-1'; RAMP = 20e-6; A_REC = .020


# ------------------------------------------------------------------------------------------------------------ 1b
def order_weight(dt):
    """w_n(f) = erfc((n - n_c(f)) / 1) / 2, n_c = 1.21 k_A0 a + 6.4 (a = 20 mm): (bins, NMAX+1)."""
    from scipy.special import erfc
    k = aw.wave_k(dt)[:, 1]; nc = 1.21*k*A_REC+6.4; n = np.arange(da.NMAX+1)
    return .5*erfc((n[None, :]-nc[:, None])/1.0)


def weighted_table(T, dt):
    return T*order_weight(dt)[:, :, None, None]


# ------------------------------------------------------------------------------------------------------------ 1a
def limits(tx, receivers, cen, j):
    P = {k: np.asarray(v, float) for k, v in sh.PZT8.items()}; c = {s: np.asarray(cen[s])*1e3 for s in cen}
    hop = (np.linalg.norm(c['A']-c['B'])-40.)/1e3/5400.
    out_min = min(np.linalg.norm(c[s]-P[m])-23.5 for s in c for m in list(receivers)+[tx])/1e3/5400.
    in_min = min(np.linalg.norm(P[tx]-c[s])-23.5 for s in c)/1e3/5400.
    return 400e-6-j*hop-out_min, 400e-6-j*hop-in_min


def taper_coef(C, X, R):
    s_ = C.shape; Y = R[:, None]*C.reshape(s_[0], -1); F = np.zeros((NC//2+1, Y.shape[1]), complex); F[KIDX] = Y
    x = irfft(F, n=NC, axis=0); u = np.clip((TC-X)/RAMP, 0, 1); w = np.cos(.5*np.pi*u)**2
    return rfft(x*w[:, None], axis=0)[KIDX].reshape(s_)


def assemble_tapered(tx, receivers, K, M, *, T=None, sites=('A', 'B'), log=print):
    """Spectra P[m] (K+1, bins) and Ps with the end terms of round j tapered at X(j) + M (no cuts inside the chain)."""
    t0 = time.time(); rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']
    if T is None: T, _ = da.load_table()
    CW = da.W_table(dt); cen = i2.centres(list(sites)); nb = len(da.BINS); R = c5.R_window(da.BINS)
    inc = {s: i2.tx_fit(tx, s, charge=False)['coef'] for s in sites}
    G = {m: {s: i2.site_fit(m, s, charge=True)['coef'] for s in sites} for m in receivers}
    G['_self'] = {s: i2.tx_fit(tx, s, charge=True)['coef'] for s in sites}; keys = list(receivers)+['_self']
    ops, S, nT = i2.L_ops(T, list(sites), cen, dt); P = {m: np.zeros((K+1, nb), complex) for m in keys}; Xs = []
    for j in range(K+1):
        Xi, Xr = limits(tx, receivers, cen, j); Xs.append((Xi, Xr))
        a = {s: taper_coef(inc[s], Xi+M, R) for s in sites}; g = {m: {s: taper_coef(G[m][s], Xr+M, R) for s in sites} for m in keys}
        if j == 0:
            for s in sites:
                bsc = da.scatter(T, a[s])
                for m in keys: P[m][0] += da.pairs_split(CW, bsc, g[m][s])
            continue
        for b in range(nb):
            n = nT[b]; d = (n+1)*6; Lb = {key: S[b][:, None]*L[b]/S[b][None, :] for key, L in ops.items()}
            for p in (0, 1):
                beta = {s: S[b]*(np.einsum('nij,nfj->nfi', T[b, :n+1], a[s][b, p, :n+1])).reshape(d) for s in sites}
                for _ in range(j): beta = {s: sum(Lb[(r, s)]@beta[r] for r in sites if r != s) for s in sites}
                for s in sites:
                    bj = (beta[s]/S[b]).reshape(n+1, 2, 3)
                    for m in keys:
                        gg = g[m][s][b, 0, :n+1]+(g[m][s][b, 1, :n+1] if p == 0 else 0.)
                        P[m][j, b] += np.einsum('ni,nfi,nfi->', CW[b, :n+1], bj, gg)
    log(f'tapered assembly {tx} M {M*1e6:g} us: K {K}, X_inc(0) {Xs[0][0]*1e6:.0f} us, X_rx(0) {Xs[0][1]*1e6:.0f} us, '
        f'X_inc(K) {Xs[-1][0]*1e6:.0f} us; {time.time()-t0:.0f} s', flush=True)
    return dict(P={m: P[m] for m in receivers}, Ps=P['_self'], dt=dt, run=rh, X=Xs)


# ------------------------------------------------------------------------------------------------------------ metrics
def final_signals(A, rounds, receivers, freqs=c5.BURSTS):
    """b-P1b route on the sum of the listed rounds: {(m, fc): y}."""
    rh = A['run']; dt = A['dt']; n = len(rh['volt']); js = list(rounds); Ps = A['Ps'][js].sum(0); out = {}
    for m in receivers:
        v = rh['volt'][:, rh['ids'].index(m)]
        for fc, z in wr.process(A['P'][m][js].sum(0), Ps, v, dt, n, 'V5b', list(freqs)).items(): out[(m, fc)] = z
    return out


def r1_metrics(tx, A, K, freqs=c5.BURSTS):
    """R1 as registered: per round pre-arrival content (before t_min(j) - 10 us) over the 0-400 us norm of the all-round
    signal; receivers and the self term."""
    rh = A['run']; dt = A['dt']; n = len(rh['volt']); t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; rx = list(A['P'])
    cen = i2.centres(['A', 'B']); fr = list(freqs); res = {}
    for m in rx+['_self']:
        v = None if m == '_self' else rh['volt'][:, rh['ids'].index(m)]; sig = []
        for j in range(K+1):
            sig.append(wr.process_self(A['Ps'][j], dt, n, 'V5b', fr) if m == '_self' else wr.process(A['P'][m][j], A['Ps'][j], v, dt, n, 'V5b', fr))
        tt = ts if m == '_self' else t; res[m] = {}
        for fc in fr:
            tot = sum(s[fc] for s in sig); ref = np.linalg.norm(tot[tt <= 400e-6]); pre = []
            for j in range(K+1):
                tm = i2.t_min_round(tx, tx if m == '_self' else m, ['A', 'B'], cen, j)-10e-6
                pre.append(float(np.linalg.norm(sig[j][fc][tt < tm])/ref))
            res[m][f'{fc/1e3:g}'] = dict(pre_sum=sum(pre), pre_main=pre[0], pre_rounds=sum(pre[1:]), pre=pre)
    worst = {fc: max(res[m][fc]['pre_sum'] for m in res) for fc in res['_self']}
    return res, worst, {fc: max(res, key=lambda m: res[m][fc]['pre_sum']) for fc in worst}


def rel_all(a, b, dt):
    return {f'{m}_{fc/1e3:g}': i2.rel_window(a[(m, fc)], b[(m, fc)], dt) for (m, fc) in b}


# ------------------------------------------------------------------------------------------------------------ drivers
def test_1a(tx='P1'):
    rx = [m for m in sh.PZT8 if m != tx]; cen = i2.centres(['A', 'B']); K = i2.K_rounds(tx, rx, ['A', 'B'], cen, 50e-6)
    A30 = assemble_tapered(tx, rx, K, 30e-6); A80 = assemble_tapered(tx, rx, K, 80e-6)
    e1 = rel_all(final_signals(A80, range(K+1), rx), final_signals(A30, range(K+1), rx), A30['dt'])
    w = max(e1, key=e1.get); print('E1 worst', e1[w], w, flush=True)
    res, worst, at = r1_metrics(tx, A30, K); print('R1', json.dumps({k: f'{v:.1e}' for k, v in worst.items()}), at, flush=True)
    out = dict(test='Test 1a (registered 8a0b78d): per-round end tapers; E1 margin insensitivity, R1', version=VERSION, tx=tx, K=K,
               X_us=[[x*1e6 for x in xx] for xx in A30['X']], E1_worst=e1[w], E1_at=w, E1_passed=bool(e1[w] <= 1e-3), E1=e1,
               R1_worst=worst, R1_at=at, R1_passed=bool(max(worst.values()) <= 1e-3), R1=res)
    i2.jdump(f'test1a_{tx}.json', out)
    np.savez(f'outputs/dsm/stage6/test1a_{tx}_M30.npz', **{f'P_{m}': A30['P'][m] for m in rx}, Ps=A30['Ps'], K=K); return out


def test_1b(tx='P1', taper=False):
    rx = [m for m in sh.PZT8 if m != tx]; cen = i2.centres(['A', 'B']); K = i2.K_rounds(tx, rx, ['A', 'B'], cen, 50e-6)
    T0, _ = da.load_table(); dt = s6.run(f'healthy_{tx}_map')['dt']; Tw = weighted_table(T0, dt)
    e1 = None
    if taper:
        A = assemble_tapered(tx, rx, K, 30e-6, T=Tw); A80 = assemble_tapered(tx, rx, K, 80e-6, T=Tw)
        e1 = rel_all(final_signals(A80, range(K+1), rx), final_signals(A, range(K+1), rx), A['dt']); w1 = max(e1, key=e1.get)
        print('E1 worst', e1[w1], w1, flush=True)
    else:
        A = i2.assemble2(tx, rx, K=K, T=Tw)
    P, Ps, _, _ = wr.load_spectra(tx); A0 = dict(P={m: P[m][:1] for m in rx}, Ps=Ps[:1], dt=A['dt'], run=A['run'])   # untapered, unweighted
    e2 = rel_all(final_signals(A, [0], rx), final_signals(A0, [0], rx), A['dt']); w = max(e2, key=e2.get); print('E2 worst', e2[w], w, flush=True)
    res, worst, at = r1_metrics(tx, A, K); print('R1', json.dumps({k: f'{v:.1e}' for k, v in worst.items()}), at, flush=True)
    lab = 'test1ab' if taper else 'test1b'
    out = dict(test=f'Test {lab} (registered 8a0b78d): smooth order weight{" + end tapers" if taper else ""}; E2 accuracy guard, R1',
               version=VERSION, tx=tx, K=K, E1_worst=None if e1 is None else max(e1.values()), E1_passed=None if e1 is None else bool(max(e1.values()) <= 1e-3),
               E2_worst=e2[w], E2_at=w, E2_passed=bool(e2[w] <= 1e-3), E2=e2,
               R1_worst=worst, R1_at=at, R1_passed=bool(max(worst.values()) <= 1e-3), R1=res)
    i2.jdump(f'{lab}_{tx}.json', out)
    np.savez(f'outputs/dsm/stage6/{lab}_{tx}.npz', **{f'P_{m}': A['P'][m] for m in rx}, Ps=A['Ps'], K=K); return out


if __name__ == '__main__':
    {'1a': lambda: test_1a(*sys.argv[2:]), '1b': lambda: test_1b(*sys.argv[2:]), '1ab': lambda: test_1b(*sys.argv[2:], taper=True)}[sys.argv[1]]()
