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


if __name__ == '__main__':
    {'codex': codex_check}[sys.argv[1]]()
