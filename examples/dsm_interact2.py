"""Stable defect-defect interaction (Part 1 of docs/dsm-stage6-ray-walls-protocol.md): no intermediate time cuts, matrix
balancing, bounded interaction rounds, causal processing (P0). NEW module; dsm_assemble_walls is unchanged.

Per bin, outgoing coefficients b_s of recess s: b_s^0 = T a_s (a_s: healthy incident map fit, early / late parts kept
separate), b_s^{j+1} = T sum_{r != s} G_{r->s} b_r^j (G: free-space Graf translation). Iterated in balanced coordinates
beta = S b, S = |H_n^(2)(k_i r0)| (r0 = 30 mm), so every operator entry is O(1). Rounds j = 1..K are paired with the receiver
maps exactly as the main term: (early inc x all rx) + (late inc x early rx); the final receiver spectra are the only thing cut.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_stage6 as s6
from examples import dsm_stage6_second_hits as sh          # sets da.MAP_V2 and s6.T_SPLIT (Stage 6 settings)

RES = Path('docs/research-results/dsm/stage6/ray_walls'); R0 = .030; SIX = (4, 13, 26, 71, 197, 341)
VERSION = 'interact2-1'


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else (float(o) if np.isscalar(o) else str(o))))


# ------------------------------------------------------------------------------------------------------------ inputs
def site_fit(m, site, *, charge, shift_mm=None):
    """s6.site_fit with an optional shifted centre (negative control; distinct cache label as the second-hits driver)."""
    if shift_mm is None or site != 'B': return s6.site_fit(m, site, charge=charge)
    sh_ = np.asarray(shift_mm, float); lab = f'shift{sh_[0]:g}_{sh_[1]:g}'; c0 = np.array(sh.REC500[site], float); c = c0+sh_
    if m in ('P1', 'P2'):
        r = s6.run(f'healthy_{m}_map')
        return da.fit_position(r, s6.group_at(r, c0), c/1e3, charge=charge, t_split=s6.T_SPLIT, transform=(np.eye(2), lambda xy: xy, lab))
    s, j = s6.source_of(m); r = s6.run(f'healthy_{s}_map'); R = s6.OPS[j][0].astype(float)
    fpt = lambda xy, j=j: (s6.OPS[j][0]@(xy.T*1e3)).T/1e3+np.asarray(s6.OPS[j][1], float)/1e3
    return da.fit_position(r, s6.group_at(r, s6.g_inv(j, c0)), c/1e3, charge=charge, t_split=s6.T_SPLIT, transform=(R, fpt, f'g{j}to{site}_{lab}'))


def tx_fit(tx, site, *, charge, shift_mm=None):
    rh = s6.run(f'healthy_{tx}_map'); c0 = np.array(sh.REC500[site], float)
    if shift_mm is None or site != 'B':
        return da.fit_position(rh, f'{site}0', c0/1e3, charge=charge, t_split=s6.T_SPLIT)
    sh_ = np.asarray(shift_mm, float); lab = f'shift{sh_[0]:g}_{sh_[1]:g}'
    return da.fit_position(rh, f'{site}0', (c0+sh_)/1e3, charge=charge, t_split=s6.T_SPLIT, transform=(np.eye(2), lambda xy: xy, lab))


def centres(sites, shift_mm=None):
    return {s: (np.array(sh.REC500[s], float)+(np.asarray(shift_mm, float) if (shift_mm is not None and s == 'B') else 0.))/1e3 for s in sites}


def nT_of(T):
    return [max([n for n in range(T.shape[1]) if np.any(T[b, n])]) for b in range(T.shape[0])]


def S_bal(k, n):
    """|H_n^(2)(k_i r0)| as (n+1, 2, 3)."""
    from scipy.special import hankel2
    s = np.abs(hankel2(np.arange(n+1)[:, None], np.asarray(k)[None, :]*R0))
    return np.repeat(s[:, None, :], 2, axis=1)


def mat_T(Tb, n):
    """T of one bin as a ((n+1) 2 3)^2 matrix (block diagonal in (order, family))."""
    d = (n+1)*6; M = np.zeros((n+1, 2, 3, n+1, 2, 3), complex)
    for q in range(n+1):
        for f in range(2): M[q, f, :, q, f, :] = Tb[q]
    return M.reshape(d, d)


def L_ops(T, sites, cen, dt, bins=None):
    """{(r, s): [L_bin = T G_{r->s} as matrices]} and S per bin (flattened), for the listed bins (default all)."""
    k = aw.wave_k(dt); nT = nT_of(T); bins = range(len(da.BINS)) if bins is None else bins; out = {}; S = {}
    from traxis import dsm_walls as dw
    for b in bins:
        n = nT[b]; d = (n+1)*6; Tm = mat_T(T[b], n); S[b] = S_bal(k[b], n).reshape(d)
        for r in sites:
            for s in sites:
                if r == s: continue
                g = dw.direct_translation(cen[r], cen[s], k[b], n); G = np.zeros((n+1, 2, 3, n+1, 2, 3), complex)
                for i in range(3): G[:, :, i, :, :, i] = g[i]
                out.setdefault((r, s), {})[b] = Tm@G.reshape(d, d)
    return out, S, nT


# ------------------------------------------------------------------------------------------------------------ step 1
def codex_check(tx='P1'):
    """Reproduce Codex's e441a4f diagnostic: (i) relative norms of the cut chains (all bins, as Codex) and per bin at six bins;
    (ii) per bin at six bins (and the max over all bins): largest |entry| of L = D T G_AB vs L_bal = S L S^-1, spectral radii,
    and the coupled two-site solution with and without balancing (same answer)."""
    from examples.dataset_step2_axisym import band_weight_v4
    T, _ = da.load_table(); dt = s6.run(f'healthy_{tx}_map')['dt']; cen = centres(['A', 'B']); nT = nT_of(T)
    a = tx_fit(tx, 'A', charge=False); W4 = band_weight_v4(da.BINS)[:, None, None, None]
    x = W4*da.scatter(T, a['coef'].sum(1)[:, None])[:, 0]                       # (bins, NMAX+1, 2, 3)
    G = aw.graf_ops(cen['A'], cen['B'], aw.wave_k(dt), nT); P = aw.Trunc(420e-6)
    Tx = lambda y: da.scatter(T, y[:, None])[:, 0]; Gx = lambda y: aw.apply_op(G, y)
    Px = P(x); den = np.linalg.norm(Px)
    chains = {'P T P G P x': P(Tx(P(Gx(Px)))), 'P T G P x': P(Tx(Gx(Px))), 'P T P G x': P(Tx(P(Gx(x)))), 'P T G x': P(Tx(Gx(x)))}
    glob = {k: float(np.linalg.norm(v)/den) for k, v in chains.items()}
    per = {f'{da.BINS[b]/1e3:.2f}': {k: float(np.linalg.norm(v[b])/max(np.linalg.norm(Px[b]), 1e-300)) for k, v in chains.items()} for b in SIX}
    # balancing
    k = aw.wave_k(dt); bal = {}; worst = dict(max_L=0., max_Lbal=0., rho_max=0., rho_at=None, drho=0.)
    from traxis import dsm_walls as dw
    for b in range(len(da.BINS)):
        n = nT[b]; d = (n+1)*6; g = dw.direct_translation(cen['A'], cen['B'], k[b], n); Gm = np.zeros((n+1, 2, 3, n+1, 2, 3), complex)
        for i in range(3): Gm[:, :, i, :, :, i] = g[i]
        Dg = np.repeat(np.repeat(((-1.)**np.arange(n+1))[:, None], 2, 1)[:, :, None], 3, 2).reshape(d)
        L = Dg[:, None]*(mat_T(T[b], n)@Gm.reshape(d, d)); S = S_bal(k[b], n).reshape(d); Lb = S[:, None]*L/S[None, :]
        ev = np.abs(np.linalg.eigvals(L)); evb = np.abs(np.linalg.eigvals(Lb)); r1, r2 = float(ev.max()), float(evb.max())
        worst['max_L'] = max(worst['max_L'], float(np.abs(L).max())); worst['max_Lbal'] = max(worst['max_Lbal'], float(np.abs(Lb).max()))
        if r2 > worst['rho_max']: worst['rho_max'], worst['rho_at'] = r2, float(da.BINS[b]/1e3)
        worst['drho'] = max(worst['drho'], abs(r1-r2)/max(r2, 1e-300))
        if b in SIX:
            # two-site coupled solve with x as the A source: [b_A; b_B] = [x; 0] + [[0, L_BA],[L_AB, 0]] [b_A; b_B]
            LAB = mat_T(T[b], n)@Gm.reshape(d, d); LBA = LAB.copy()                 # identical by symmetry only after D; use direct op
            gBA = dw.direct_translation(cen['B'], cen['A'], k[b], n); Gm2 = np.zeros_like(Gm)
            for i in range(3): Gm2[:, :, i, :, :, i] = gBA[i]
            LBA = mat_T(T[b], n)@Gm2.reshape(d, d)
            Z = np.zeros((d, d), complex); Lf = np.block([[Z, LBA], [LAB, Z]]); rhs = np.r_[x[b, :n+1].reshape(d), np.zeros(d)]
            sol = np.linalg.solve(np.eye(2*d)-Lf, rhs); SS = np.r_[S, S]
            solb = np.linalg.solve(np.eye(2*d)-SS[:, None]*Lf/SS[None, :], SS*rhs)/SS
            res = np.linalg.norm((np.eye(2*d)-Lf)@solb-rhs)/np.linalg.norm(rhs)
            bal[f'{da.BINS[b]/1e3:.2f}'] = dict(nT=n, max_L=float(np.abs(L).max()), max_Lbal=float(np.abs(Lb).max()), rho=r1, rho_bal=r2,
                                               cond=float(np.linalg.cond(np.eye(2*d)-Lf)), cond_bal=float(np.linalg.cond(np.eye(2*d)-SS[:, None]*Lf/SS[None, :])),
                                               same_answer=float(np.linalg.norm(sol-solb)/np.linalg.norm(solb)), residual_bal=float(res))
    out = dict(test='Part 1 step 1: Codex e441a4f diagnostic reproduced (P1, A fit, top-convention table, all orders)',
               codex=dict(chain_norms={'P T P G P x': 4.528e35, 'P T G P x': 8.797e8, 'P T P G x': 9.383e5, 'P T G x': .1755},
                          max_L=1.61e25, max_Lbal=1.73, rho_max=.32042, rho_at_kHz=45.56),
               chain_norms_all_bins=glob, chain_norms_six=per, balancing_all_bins=worst, six=bal)
    jdump('part1_step1_codex_check.json', out); print(json.dumps({k: v for k, v in out.items() if k != 'chain_norms_six'}, indent=1, default=float)); return out


# ------------------------------------------------------------------------------------------------------------ assembly
R_REC, R_PZT, C_FRONT = 20., 3.5, 5400.


def t_min_round(tx, rx, sites, cen, j):
    """Earliest possible arrival (s) of interaction round j at rx (rim-to-rim, PZT edges, c = 5400 m/s); j = 0: main term."""
    P = {k: np.asarray(v, float) for k, v in sh.PZT8.items()}; c = {s: np.asarray(cen[s])*1e3 for s in sites}; best = np.inf
    for s0 in sites:
        path = [s0]
        for _ in range(j): path.append([s for s in sites if s != path[-1]][0])
        L = np.linalg.norm(P[tx]-c[s0])-R_REC-R_PZT+sum(np.linalg.norm(c[path[q+1]]-c[path[q]])-2*R_REC for q in range(j))
        L += np.linalg.norm(c[path[-1]]-P[rx])-R_REC-R_PZT; best = min(best, L)
    return best/1e3/C_FRONT


def K_rounds(tx, receivers, sites, cen, M):
    j = 0
    while min(t_min_round(tx, m, sites, cen, j+1) for m in receivers) <= 400e-6+M: j += 1
    return j


def assemble2(tx, receivers, *, sites=('A', 'B'), K, T=None, shift_mm=None, log=None):
    """Spectra (bins,) per receiver and for the transmitter self term: main term P[m][0] and rounds P[m][j], j = 1..K (no W4,
    no H_t). Returns dict(P=..., Ps=..., dt, run, info)."""
    rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']
    if T is None: T, _ = da.load_table()
    CW = da.W_table(dt); cen = centres(sites, shift_mm); nb = len(da.BINS)
    inc = {s: tx_fit(tx, s, charge=False, shift_mm=shift_mm)['coef'] for s in sites}
    gA = {s: tx_fit(tx, s, charge=True, shift_mm=shift_mm)['coef'] for s in sites}
    gm = {m: {s: site_fit(m, s, charge=True, shift_mm=shift_mm)['coef'] for s in sites} for m in receivers}
    G = dict(gm, _self=gA); keys = list(receivers)+['_self']
    P = {m: np.zeros((K+1, nb), complex) for m in keys}
    for s in sites:
        bsc = da.scatter(T, inc[s])
        for m in keys: P[m][0] += da.pairs_split(CW, bsc, G[m][s])
    t0 = time.time(); ops, S, nT = L_ops(T, sites, cen, dt); info = dict(K=K, increments=np.zeros((nb, K+1)), t_ops_s=time.time()-t0)
    for b in range(nb):
        n = nT[b]; d = (n+1)*6; Lb = {key: S[b][:, None]*L[b]/S[b][None, :] for key, L in ops.items()}
        for p in (0, 1):
            beta = {s: S[b]*(np.einsum('nij,nfj->nfi', T[b, :n+1], inc[s][b, p, :n+1])).reshape(d) for s in sites}
            nrm0 = max(np.linalg.norm(beta[s]) for s in sites)
            for j in range(1, K+1):
                beta = {s: sum(Lb[(r, s)]@beta[r] for r in sites if r != s) for s in sites}
                info['increments'][b, j] = max(info['increments'][b, j], max(np.linalg.norm(beta[s]) for s in sites)/max(nrm0, 1e-300))
                for s in sites:
                    bj = (beta[s]/S[b]).reshape(n+1, 2, 3)
                    for m in keys:
                        g = G[m][s][b, 0, :n+1]+(G[m][s][b, 1, :n+1] if p == 0 else 0.)
                        P[m][j, b] += np.einsum('ni,nfi,nfi->', CW[b, :n+1], bj, g)
    info['t_s'] = time.time()-t0
    return dict(P={m: P[m] for m in receivers}, Ps=P['_self'], dt=dt, run=rh, info=info, cen=cen)


def to_signals(A, rounds, receivers, freqs=None):
    """P0-processed receiver waveforms for the round set `rounds` (iterable of j): {(m, fc): y}."""
    from examples import dsm_causal_band as cb, dsm_compare as dc
    freqs = freqs or dc.BURSTS; dt = A['dt']; rh = A['run']; H = cb.H_bins(dt); steps = len(rh['volt']); out = {}
    js = list(rounds); Ps = A['Ps'][js].sum(0)
    for m in receivers:
        v = rh['volt'][:, rh['ids'].index(m)]; y, _ = aw.to_time_w(H*A['P'][m][js].sum(0), H*Ps, v, dt, steps)
        for fc, z in da.bursts_of(y, dt, freqs).items(): out[(m, fc)] = z
    return out


def coarse(X, N=1800):
    """Periodic synthesis on the 900 us period, N points (0.5 us), of bin spectra X (..., bins)."""
    from scipy.fft import irfft
    k = np.rint(da.BINS*da.PERIOD).astype(int); F = np.zeros(X.shape[:-1]+(N//2+1,), complex); F[..., k] = X
    return irfft(F, n=N, axis=-1)

# ------------------------------------------------------------------------------------------------------------ steps 2-3
def rel_window(a, b, dt, W=400e-6):
    t = (np.arange(len(b))+1)*dt; m = t <= W
    return float(np.linalg.norm(a[:len(b)][m]-b[m])/max(np.linalg.norm(b[m]), 1e-300))


def step2(txs=('P1', 'P2')):
    from examples import dsm_causal_band as cb
    from traxis import dsm_walls as dw
    sites = ['A', 'B']; out = dict(test='Part 1 step 2 (registered): bounded uncut balanced interaction, wrap / insensitivity / '
                                        'convergence / reciprocity', version=VERSION, per_tx={})
    passed = True
    for tx in txs:
        rx = [m for m in sh.PZT8 if m != tx]; cen = centres(sites)
        Kb = K_rounds(tx, rx, sites, cen, 50e-6); K150 = K_rounds(tx, rx, sites, cen, 150e-6); Kmax = max(Kb+2, K150)
        A = assemble2(tx, rx, K=Kmax); dt = A['dt']; H = cb.H_bins(dt); tc = np.arange(1800)*.5e-6
        # (a) wrap
        wrap = {}
        for m in rx+['_self']:
            Pm = A['Ps'] if m == '_self' else A['P'][m]; y = coarse(H[None, :]*Pm[:Kb+1]); full = y.sum(0)
            ref = np.linalg.norm(full[tc <= 400e-6]); mm = tx if m == '_self' else m
            pre = [float(np.linalg.norm(y[j][tc <= t_min_round(tx, mm, sites, cen, j)-10e-6])/ref) for j in range(Kb+1)]
            tail = [float(np.linalg.norm(y[j][tc >= 800e-6])/ref) for j in range(Kb+1)]
            size = [float(np.linalg.norm(y[j][tc <= 400e-6])/ref) for j in range(Kb+1)]
            wrap[m] = dict(pre_sum=sum(pre), tail_sum=sum(tail), pre=pre, tail=tail, round_size=size,
                           passed=bool(sum(pre) <= 1e-4 and sum(tail) <= 1e-4))
        # (b) insensitivity
        base = to_signals(A, range(Kb+1), rx); v2 = to_signals(A, range(Kb+3), rx); v150 = to_signals(A, range(K150+1), rx)
        ins = {k: dict(Kplus2=rel_window(v2[k], base[k], dt), M150=rel_window(v150[k], base[k], dt)) for k in base}
        worst_ins = max(max(v.values()) for v in ins.values())
        # (c) convergence at the six bins: K-round sum vs the direct balanced solve (rounds only), receiver spectra
        T, _ = da.load_table(); CW = da.W_table(dt); ops, S, nT = L_ops(T, sites, cen, dt, bins=SIX)
        inc = {s: tx_fit(tx, s, charge=False)['coef'] for s in sites}; gm = {m: {s: site_fit(m, s, charge=True)['coef'] for s in sites} for m in rx}
        conv = {}
        for b in SIX:
            n = nT[b]; d = (n+1)*6; Z = np.zeros((d, d), complex)
            Lf = np.block([[Z, S[b][:, None]*ops[('B', 'A')][b]/S[b][None, :]], [S[b][:, None]*ops[('A', 'B')][b]/S[b][None, :], Z]])
            dev = 0.
            for m in rx[:3]:
                Pd = 0.
                for p in (0, 1):
                    b0 = np.r_[*(S[b]*np.einsum('nij,nfj->nfi', T[b, :n+1], inc[s][b, p, :n+1]).reshape(d) for s in sites)]
                    bt = np.linalg.solve(np.eye(2*d)-Lf, b0)-b0
                    for q, s in enumerate(sites):
                        bj = (bt[q*d:(q+1)*d]/S[b]).reshape(n+1, 2, 3); g = gm[m][s][b, 0, :n+1]+(gm[m][s][b, 1, :n+1] if p == 0 else 0.)
                        Pd += np.einsum('ni,nfi,nfi->', CW[b, :n+1], bj, g)
                Pk = A['P'][m][1:Kb+1, b].sum(); dev = max(dev, float(abs(Pk-Pd)/max(abs(Pd), 1e-300)))
            conv[f'{da.BINS[b]/1e3:.2f}'] = dict(Ksum_vs_direct=dev, increment_at_K=float(A['info']['increments'][b, Kb]))
        # (d) reciprocity
        rng = np.random.default_rng(7); k = aw.wave_k(dt); rec = {}
        for b in SIX:
            n = nT[b]; gAB = dw.direct_translation(cen['A'], cen['B'], k[b], n); gBA = dw.direct_translation(cen['B'], cen['A'], k[b], n)
            u = rng.standard_normal((n+1, 2, 3))+1j*rng.standard_normal((n+1, 2, 3)); v = rng.standard_normal((n+1, 2, 3))+1j*rng.standard_normal((n+1, 2, 3))
            u /= S_bal(k[b], n); v /= S_bal(k[b], n)                                          # physically scaled outgoing waves
            Gu = np.stack([np.einsum('mfnc,nc->mf', gAB[i], u[:, :, i]) for i in range(3)], -1)
            Gv = np.stack([np.einsum('mfnc,nc->mf', gBA[i], v[:, :, i]) for i in range(3)], -1)
            p1 = np.einsum('ni,nfi,nfi->', CW[b, :n+1], v, Gu); p2 = np.einsum('ni,nfi,nfi->', CW[b, :n+1], u, Gv)
            rec[f'{da.BINS[b]/1e3:.2f}'] = float(abs(p1-p2)/max(abs(p1), 1e-300))
        ok = all(w['passed'] for w in wrap.values()) and worst_ins <= 1e-3 and max(rec.values()) <= 1e-8
        passed &= ok
        out['per_tx'][tx] = dict(K_base=Kb, K_M150=K150, K_plus2=Kb+2, t_assembly_s=A['info']['t_s'], wrap=wrap,
                                 wrap_worst=dict(pre=max(w['pre_sum'] for w in wrap.values()), tail=max(w['tail_sum'] for w in wrap.values())),
                                 insensitivity_worst=worst_ins, insensitivity={f'{m}_{fc/1e3:g}': v for (m, fc), v in ins.items()},
                                 convergence_six=conv, reciprocity_six=rec, passed=ok)
        print(tx, json.dumps({k: v for k, v in out['per_tx'][tx].items() if k in ('K_base', 'wrap_worst', 'insensitivity_worst', 'convergence_six', 'reciprocity_six', 'passed', 't_assembly_s')}, default=float), flush=True)
        np.savez(Path('outputs/dsm/stage6')/f'interact2_{tx}_spectra.npz', **{f'P_{m}': A['P'][m] for m in rx}, Ps=A['Ps'], Kb=Kb)
    out['passed'] = passed; jdump('part1_step2.json', out); return out


def step3(txs=('P1', 'P2')):
    T0, _ = da.load_table(); floor = (np.abs(T0) < 1e-11) & (T0 != 0); out = dict(test='Part 1 step 3 (registered): noise-floor perturbation',
                                                                              n_perturbed=int(floor.sum()), n_entries=int((T0 != 0).sum()), per=[])
    worst = 0.
    for tx in txs:
        rx = [m for m in sh.PZT8 if m != tx]; cen = centres(['A', 'B']); Kb = K_rounds(tx, rx, ['A', 'B'], cen, 50e-6)
        A0 = assemble2(tx, rx, K=Kb, T=T0); base = to_signals(A0, range(Kb+1), rx)
        for seed in (1, 2, 3):
            rng = np.random.default_rng(seed); xi = (rng.standard_normal(T0.shape)+1j*rng.standard_normal(T0.shape))/np.sqrt(2)
            T1 = T0+np.where(floor, np.abs(T0)*xi, 0.); A1 = assemble2(tx, rx, K=Kb, T=T1); sig = to_signals(A1, range(Kb+1), rx)
            d = {f'{m}_{fc/1e3:g}': rel_window(sig[(m, fc)], base[(m, fc)], A0['dt']) for (m, fc) in base}
            w = max(d.values()); worst = max(worst, w); kk = max(d, key=d.get)
            out['per'].append(dict(tx=tx, seed=seed, worst=w, at=kk, median=float(np.median(list(d.values())))))
            print(tx, seed, w, kk, flush=True)
    out['worst'] = worst; out['passed'] = worst <= 1e-3; jdump('part1_step3_noise.json', out); print(json.dumps({k: v for k, v in out.items()}, default=float)); return out

# ------------------------------------------------------------------------------------------------------------ step 2b: multi-part fits
SPLITS = (112.5e-6, 225e-6, 337.5e-6); STARTS = (0., 87.5e-6, 200e-6, 312.5e-6)


def _windows_multi(t, splits, T_rec):
    """Parts with cos^2 ramps (half-width MAP_V2 ramp) at each split, times the v2 end taper; they sum to the v2 window."""
    e0 = da.MAP_V2['end']; we = np.ones_like(t); m = t > e0; we[m] = np.cos(.5*np.pi*np.clip((t[m]-e0)/(T_rec-e0), 0, 1))**2
    d = da.MAP_V2['ramp']; cum = []
    for s in splits:
        w = np.ones_like(t); m = t > s-d; w[m] = np.cos(.5*np.pi*np.clip((t[m]-s+d)/(2*d), 0, 1))**2; cum.append(w)    # 1 before s
    parts = [cum[0]]+[cum[i]-cum[i-1] for i in range(1, len(splits))]+[1-cum[-1]]
    return tuple(p*we for p in parts)


class multi_fits:
    """Context: da.fit_position(..., t_split=SPLITS) fits the 4 parts (distinct cache tags)."""
    def __enter__(self):
        self.mw, self.ft = da.map_windows, da._fit_tag
        def mw(t, t_split, T_rec):
            return _windows_multi(t, t_split, T_rec) if isinstance(t_split, tuple) else self.mw(t, t_split, T_rec)
        def ft(run, name, charge, t_split, transform):
            if not isinstance(t_split, tuple): return self.ft(run, name, charge, t_split, transform)
            return self.ft(run, name, charge, None, transform).replace('_all', '_ms'+'-'.join(f'{s*1e6:g}' for s in t_split))
        da.map_windows, da._fit_tag = mw, ft; return self

    def __exit__(self, *a):
        da.map_windows, da._fit_tag = self.mw, self.ft

if __name__ == '__main__':
    {'codex': codex_check, 'step2': step2, 'step3': step3}[sys.argv[1]]()
