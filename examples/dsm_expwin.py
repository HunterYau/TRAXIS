"""Remedy (d): exponential window on the A <-> B interaction rounds (docs/dsm-stage6-ray-walls-protocol.md, registered in
9fd3478). NEW module.

Round j = E_out . L^j . beta0 per bin and pairing part, with beta0_s = S T a_s, L_rs = S T G_rs S^-1, E_out = CW g / S (S
cancels: exact). Every factor is multiplied by the reconstruction window R (R^k W5b == W5b), synthesised on the 900 us grid
(1800 points) on the time window [-TAU, 900 - TAU), multiplied by exp(-sigma t) and transformed back to the bins (rfft). The
rounds are assembled from the damped factors, synthesised on the record grid and multiplied by exp(+sigma t); the main term
keeps the b-P1b route. No complex-frequency tables, no new simulations.
"""
import json
import sys
import time

import numpy as np
from scipy.fft import irfft, rfft

from examples import dsm_assemble as da, dsm_stage6 as s6, dsm_causal_band5 as c5, dsm_interact2 as i2
from examples import dsm_stage6_second_hits as sh
from examples import dsm_wrap_remedies as wr

NC = 1800; DTC = da.PERIOD/NC; TAU = 150e-6; GUARD = 50e-6; VERSION = 'expwin-1'
KIDX = np.rint(da.BINS*da.PERIOD).astype(int)
TC = np.where(np.arange(NC)*DTC < da.PERIOD-TAU, np.arange(NC)*DTC, np.arange(NC)*DTC-da.PERIOD)     # signed times
GMASK = (TC < -TAU+GUARD) | (TC >= da.PERIOD-TAU-GUARD)


class Guard:
    def __init__(self): self.worst = 0.; self.where = None

    def update(self, x, label):
        """x (NC, entries) real time responses."""
        pk = np.abs(x).max(0); big = pk >= 1e-6*max(pk.max(), 1e-300)
        if not big.any(): return
        g = np.abs(x[GMASK][:, big]).max(0)/pk[big]; w = float(g.max())
        if w > self.worst: self.worst, self.where = w, label


def damp(X, sigma, R, guard=None, label='', chunk=6000):
    """X (bins, ...) -> damped spectra at the bins (same shape): R X -> time on [-TAU, 900 - TAU) -> * exp(-sigma t) -> rfft."""
    sh_ = X.shape; Y = (R[:, None]*X.reshape(sh_[0], -1)); out = np.zeros_like(Y); e = np.exp(-sigma*TC)[:, None]
    for c0 in range(0, Y.shape[1], chunk):
        F = np.zeros((NC//2+1, min(chunk, Y.shape[1]-c0)), complex); F[KIDX] = Y[:, c0:c0+chunk]
        x = irfft(F, n=NC, axis=0)
        if guard is not None: guard.update(x, label)
        out[:, c0:c0+chunk] = rfft(x*e, axis=0)[KIDX]
    return out.reshape(sh_)


def damped_rounds(tx, receivers, K, sigma, *, sites=('A', 'B'), T=None, log=print):
    """Damped round spectra (j = 1..K) per receiver and for the self term: dict(P={m: (K+1, bins)}, Ps, guard, ...); row 0 = 0."""
    t0 = time.time(); rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']
    if T is None: T, _ = da.load_table()
    CW = da.W_table(dt); cen = i2.centres(list(sites)); nb = len(da.BINS); R = c5.R_window(da.BINS); c5.check_R(da.BINS)
    inc = {s: i2.tx_fit(tx, s, charge=False)['coef'] for s in sites}
    gA = {s: i2.tx_fit(tx, s, charge=True)['coef'] for s in sites}
    gm = {m: {s: i2.site_fit(m, s, charge=True)['coef'] for s in sites} for m in receivers}
    G = dict(gm, _self=gA); keys = list(receivers)+['_self']
    ops, S, nT = i2.L_ops(T, list(sites), cen, dt); nmax = max(nT); d = (nmax+1)*6; guard = Guard()
    # padded factors
    Lp = {}
    for key in ops:
        A = np.zeros((nb, d, d), complex)
        for b in range(nb):
            db = (nT[b]+1)*6; A[b, :db, :db] = S[b][:, None]*ops[key][b]/S[b][None, :]
        Lp[key] = damp(A, sigma, R, guard, f'L{key}'); del A
    B0 = {}; E = {}
    for s in sites:
        for p in (0, 1):
            x = np.zeros((nb, d), complex)
            for b in range(nb):
                n = nT[b]; x[b, :(n+1)*6] = S[b]*np.einsum('nij,nfj->nfi', T[b, :n+1], inc[s][b, p, :n+1]).reshape(-1)
            B0[(s, p)] = damp(x, sigma, R, guard, f'beta0 {s}{p}')
            for m in keys:
                e = np.zeros((nb, d), complex)
                for b in range(nb):
                    n = nT[b]; g = G[m][s][b, 0, :n+1]+(G[m][s][b, 1, :n+1] if p == 0 else 0.)
                    e[b, :(n+1)*6] = (CW[b, :n+1, None, :]*g).reshape(-1)/S[b]
                E[(m, s, p)] = damp(e, sigma, R, guard, f'E {m} {s}{p}')
    t1 = time.time(); P = {m: np.zeros((K+1, nb), complex) for m in keys}
    for b in range(nb):
        for p in (0, 1):
            beta = {s: B0[(s, p)][b] for s in sites}
            for j in range(1, K+1):
                beta = {s: sum(Lp[(r, s)][b]@beta[r] for r in sites if r != s) for s in sites}
                for s in sites:
                    for m in keys: P[m][j, b] += E[(m, s, p)][b]@beta[s]
    info = dict(sigma=sigma, K=K, nmax=nmax, guard_worst=guard.worst, guard_at=guard.where, t_factors_s=t1-t0, t_rounds_s=time.time()-t1)
    log(f'damped rounds {tx} sigma {sigma:g}: guard {guard.worst:.1e} at {guard.where}; {info["t_factors_s"]:.0f} + {info["t_rounds_s"]:.0f} s', flush=True)
    return dict(P={m: P[m] for m in receivers}, Ps=P['_self'], dt=dt, run=rh, info=info)


# ------------------------------------------------------------------------------------------------------------ processing
def recon(Pd, sigma, t, dt):
    from traxis import dsm_method as dmm
    return dmm.synth(Pd, da.BINS, da.PERIOD, t, dt)*np.exp(sigma*t)


def signals(tx, receivers, D, rounds, P0=None, Ps0=None, freqs=c5.BURSTS):
    """Final processed signals {(m, fc)} of: main term (b-P1b route, if P0 given) + damped rounds in `rounds`; and the self
    term alone (key ('_self', fc)). D from damped_rounds."""
    from scipy.signal import fftconvolve
    rh = D['run']; dt = D['dt']; n = len(rh['volt']); t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; sigma = D['info']['sigma']
    js = list(rounds); R = c5.R_window(da.BINS); out = {}
    from traxis import dsm_method as dmm
    rho = recon(D['Ps'][js].sum(0), sigma, ts, dt) if js else np.zeros(n)
    if Ps0 is not None: rho = rho+dmm.synth(R*Ps0, da.BINS, da.PERIOD, ts, dt)
    for fc, z in c5.direct_b(rho, dt, freqs).items(): out[('_self', fc)] = z
    for m in receivers:
        y = recon(D['P'][m][js].sum(0), sigma, t, dt) if js else np.zeros(n)
        if P0 is not None: y = y+dmm.synth(R*P0[m], da.BINS, da.PERIOD, t, dt)
        v = rh['volt'][:, rh['ids'].index(m)]; y = y-fftconvolve(rho, np.asarray(v, float)[:n])[:n]
        for fc, z in c5.direct_b(y, dt, freqs).items(): out[(m, fc)] = z
    return out


def r1(tx='P1', sigma=5.0e3):
    """R1 for candidate (d): per round j (j = 0 from the b-P1b route, j >= 1 damped), pre-arrival content relative to the
    0-400 us norm of the all-round signal."""
    P, Ps, Kb, rx = wr.load_spectra(tx); D = damped_rounds(tx, rx, Kb, sigma); cen = i2.centres(['A', 'B'])
    dt = D['dt']; n = len(D['run']['volt']); t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; fr = list(c5.BURSTS)
    P0 = {m: P[m][0] for m in rx}; per_round = {}; tot = None
    for j in range(Kb+1):
        sig = signals(tx, rx, D, [] if j == 0 else [j], P0 if j == 0 else None, Ps[0] if j == 0 else None, fr)
        per_round[j] = sig; tot = sig if tot is None else {k: tot[k]+sig[k] for k in sig}
    res = {}
    for m in rx+['_self']:
        tt = ts if m == '_self' else t; res[m] = {}
        for fc in fr:
            ref = np.linalg.norm(tot[(m, fc)][tt <= 400e-6]); pre = []; size = []
            for j in range(Kb+1):
                tm = i2.t_min_round(tx, tx if m == '_self' else m, ['A', 'B'], cen, j)-10e-6; y = per_round[j][(m, fc)]
                pre.append(float(np.linalg.norm(y[tt < tm])/ref)); size.append(float(np.linalg.norm(y[tt <= 400e-6])/ref))
            res[m][f'{fc/1e3:g}'] = dict(pre_sum=sum(pre), pre_main=pre[0], pre_rounds=sum(pre[1:]), pre=pre, size=size)
        print(tx, m, ' '.join(f'{k}:{v["pre_sum"]:.1e}' for k, v in res[m].items()), flush=True)
    worst = {fc: max(res[m][fc]['pre_sum'] for m in res) for fc in res['_self']}
    guard_ok = D['info']['guard_worst'] <= 1e-4
    out = dict(test='R1 (registered 9fd3478): candidate (d) exponential window on rounds', version=VERSION, filter=c5.VERSION_B, tx=tx,
               sigma=sigma, K_base=Kb, info=D['info'], guard_ok=guard_ok, per=res, worst=worst,
               worst_at={fc: max(res, key=lambda m: res[m][fc]['pre_sum']) for fc in worst},
               passed=bool(guard_ok and max(worst.values()) <= 1e-3))
    i2.jdump(f'wrap_d_R1_{tx}_s{sigma:g}.json', out)
    np.savez(f'outputs/dsm/stage6/expwin_{tx}_s{sigma:g}.npz', **{f'P_{m}': D['P'][m] for m in rx}, Ps=D['Ps'], Kb=Kb)
    print(json.dumps({k: out[k] for k in ('worst', 'worst_at', 'guard_ok', 'passed')}, default=float), flush=True); return out


def check0(tx='P1', K=3):
    """Implementation check: sigma = 0 must reproduce the saved undamped rounds times R^(j+2)."""
    P, Ps, Kb, rx = wr.load_spectra(tx); D = damped_rounds(tx, rx, K, 0.); R = c5.R_window(da.BINS); out = {}
    for j in range(1, K+1):
        e = max(float(np.abs(D['P'][m][j]-P[m][j]*R**(j+2)).max()/np.abs(P[m][j]).max()) for m in rx)
        e = max(e, float(np.abs(D['Ps'][j]-Ps[j]*R**(j+2)).max()/np.abs(Ps[j]).max())); out[j] = e
    print('sigma=0 reproduction, max rel deviation per round:', out, flush=True); return out


if __name__ == '__main__':
    {'r1': lambda: r1(sys.argv[2], float(sys.argv[3])), 'check0': lambda: check0(*sys.argv[2:])}[sys.argv[1]]()
