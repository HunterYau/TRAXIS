"""Modal pencil (ray-tube) evaluation of wall-path chains (NEW research module; Stage 6 ray walls, Part 2).

Standard theory, implemented without the papers (doi 10.1016/j.ultras.2020.106078, 10.1016/j.ndteint.2021.102598 were
not available). The pencil method follows a ray tube through every edge reflection and mode conversion and gets the
amplitude from the tube's spreading. In 2D this is exactly the leading stationary-phase term of the chain's plane-wave
integral (Sommerfeld / Weyl), because the tube spreading through the chain is the second derivative of the chain phase
with respect to the launch angle:
    straight leg:        q -> q + l
    reflection k1 -> k2: q -> q k2 cos^2(th2) / (k1 cos^2(th1))    (flat edge, Snell k1 sin th1 = k2 sin th2)
and Phi''(alpha0) = k1 q_final (q_final measured in launch-angle units). Here Phi'' is taken directly from the exact chain
phase (dsm_walls2 propagation), so the chaining of propagation and reflection matrices is the same one the image and
spectral methods use.

Conventions (dsm_walls): an outgoing exponential wave H_nu(k r) e^{i nu theta} at the source is
    (1 / pi) int i^nu e^{i nu alpha} e^{-i k d(alpha).x} d alpha,
and a plane wave e^{-i k d(beta).x} at the receiver has regular exponential coefficients (-i)^mu e^{-i mu beta}. For one
chain (fixed edge order and wave types) with amplitude A(alpha) (product of edge reflection coefficients), chain phase
theta(alpha) (source -> receiver centre) and final direction beta(alpha):
    C[mu, nu] = (1 / pi) int i^nu (-i)^mu A(alpha) exp(i Phi(alpha)) d alpha,   Phi = theta + nu alpha - mu beta,
and the pencil value is the sum over the real stationary points Phi'(alpha0) = 0 of
    (1 / pi) i^nu (-i)^mu A(alpha0) sqrt(2 pi / |Phi''|) exp(i Phi(alpha0) + i sgn(Phi'') pi / 4).
The orders nu and mu are kept in the phase (uniform in the order: the Debye form of H_q for a straight path), so the
error is O(1 / (k L)) per chain, not O(n^2 / (k L)).

Applies to fully propagating chains only (real stationary points). Spreading is counted once: these values replace the
whole plane-wave integral of a chain; they are never multiplied with an image (Hankel) solution.
"""
import math

import numpy as np
from scipy.interpolate import CubicSpline

from traxis import dsm_walls as dw, dsm_walls3 as dw3

VERSION = 'pencil-stationary-2'


def _sig_digits(s):
    out = []; s = int(s)
    while s: out.append(s % 10); s //= 10
    return out[::-1]


def chains(wp, xw, yw, k, rint, i, alpha, amp_tol=0., guards=True):
    """Fully propagating chains of path (xw, yw), initial type i, on the real angles alpha (increasing): list of dict(types,
    sig, a (angles of one contiguous run), A, theta, beta, tj, conv). One entry per contiguous run of constant edge order.
    guards (default on, Codex 2026-12-21): the WallPaths2 guards G1 / G2 run on this propagation (every reflection and
    every evanescent component on these real angles), so a violation raises here as in the other wall parts."""
    g = wp.guards; wp.guards = guards; wp.debug = True
    try: res = wp._propagate(xw, yw, k, rint, alpha.astype(complex), i)
    finally: wp.guards = g
    out = []
    for (amp, tj, beta, ph), sig in zip(res, wp.last_hist):
        tr = -k[tj]*(np.cos(beta)*wp.shift[0]+np.sin(beta)*wp.shift[1]); th = ph+tr
        ok = (amp != 0) & (np.abs(beta.imag) < 1e-12) & (np.abs(th.imag) < 1e-9*max(1., np.abs(th.real).max()))
        if not ok.any(): continue
        s = np.where(ok, sig, -1)
        # contiguous runs of constant signature
        br = np.flatnonzero(np.diff(s) != 0)+1; st = np.r_[0, br]; en = np.r_[br, len(s)]
        for a0, a1 in zip(st, en):
            if s[a0] < 0 or a1-a0 < 8 or np.abs(amp[a0:a1]).max() <= amp_tol: continue
            d = _sig_digits(s[a0]); types = [(x-1) % 3 for x in d]
            # an end is an order switch when the neighbouring angle carries a live chain of the same wave (types) with
            # another edge order: the integrand jumps there and the run integral is truncated at that end
            sw = (a0 > 0 and s[a0-1] >= 0, a1 < len(s) and s[a1] >= 0)
            out.append(dict(sig=int(s[a0]), types=types, tj=tj, conv=any(t != i for t in types), a=alpha[a0:a1].real.copy(),
                            A=amp[a0:a1].copy(), theta=th[a0:a1].real.copy(), beta=np.unwrap(beta[a0:a1].real), switch=sw))
    return out


def _fresnel_part(P2, x0, lo, hi):
    """int_lo^hi exp(i P2 (x - x0)^2 / 2) dx (lo / hi may be -inf / inf), vectorised."""
    from scipy.special import fresnel
    c = np.sqrt(np.abs(P2)/math.pi)
    def F(x):
        t = np.clip((x-x0)*c, -1e8, 1e8); S, C = fresnel(t); return C+1j*S
    v = (F(hi)-F(lo))/c
    return np.where(P2 > 0, v, np.conj(v))


def pencil_exp(ch, N, T=8., nbr=2500):
    """C (2N+1, 2N+1) [mu, nu] exponential-basis pencil values of one chain (one run [a, b] of constant edge order), plus
    diagnostics. Uniform leading-order evaluation of the run integral int_a^b A exp(i Phi), with the quadratic expansion
    at a stationary point x0 (Phi'(x0) = 0):
        int_a^b ~ A0 exp(i Phi0) [ Full (H(b - x0) - H(a - x0)) + Tail(b) - Tail(a) ],
        Full = sqrt(2 pi / |P2|) exp(i sgn(P2) pi / 4),  Tail(x) = int_x0^x exp(i P2 (s - x0)^2 / 2) ds - sgn(x - x0) Full / 2.
      * every stationary point inside the run gives Full (the pencil value of the ray);
      * an order-switch end e (the integrand jumps there) gives the endpoint function Tail(e) of the stationary point
        nearest to it (inside the run, or beyond e by the linear extrapolation of Phi' from e), scaled by kappa so that
        far from x0 it equals the exact leading endpoint term A(e) exp(i Phi(e)) / (i Phi'(e)); with no stationary point
        within T widths (w = sqrt(2 pi / |Phi''|)) the exact endpoint term is used;
      * ends that are not order switches (critical angles, segment ends) are not truncated and give no term.
    For an integrand continuous across a switch (type-preserving chains) the two runs' end terms cancel and their Full /
    Tail parts recombine into one Gaussian, so the split is invisible. For converting chains they are the GO jump of the
    edge order at a corner ray (corner diffraction is not modelled)."""
    af = ch['a']; sth = CubicSpline(af, ch['theta']); sbe = CubicSpline(af, ch['beta'])
    sAr = CubicSpline(af, ch['A'].real); sAi = CubicSpline(af, ch['A'].imag)
    Af = lambda x: sAr(x)+1j*sAi(x)
    # bracketing grid: at most `nbr` points (the splines keep the full resolution); always includes both ends
    step = max(1, (len(af)-1)//nbr); a = np.r_[af[:-1:step], af[-1]]
    swl, swr = ch.get('switch', (False, False))
    nu = np.arange(-N, N+1); M = 2*N+1
    pref = (1/math.pi)*((-1j)**nu)[:, None]*(1j**nu)[None, :]            # [mu, nu]
    C = np.zeros((M, M), complex); info = dict(n_stationary=0, min_end_distance_widths=np.inf, n_endpoint_terms=0, n_uniform=0)
    t1 = sth(a, 1); b1 = sbe(a, 1)
    G = t1[:, None]-nu[None, :]*b1[:, None]                                  # Phi' = G(a; mu) + nu   [a, mu]
    # roots: for each mu, invert G along its monotone pieces at the levels -nu (O(n M), not O(n M^2))
    Q, IM, IV = [], [], []
    for jm in range(M):
        g = G[:, jm]; d = np.sign(np.diff(g)); d[d == 0] = 1
        cut = np.flatnonzero(d[1:] != d[:-1])+1; st = np.r_[0, cut]; en = np.r_[cut, len(g)-1]
        for s0, s1 in zip(st, en):
            seg = g[s0:s1+1]
            if d[s0] < 0: seg = seg[::-1]
            lev = -nu.astype(float); m = (lev >= seg[0]) & (lev <= seg[-1])     # closed: a root on a sample / end counts
            if not m.any(): continue
            pos = np.maximum(np.searchsorted(seg, lev[m]), 1)                 # seg[pos-1] <= lev <= seg[pos]
            idx = (s0+pos-1) if d[s0] > 0 else (s1-pos)
            Q.append(idx); IM.append(np.full(len(idx), jm)); IV.append(np.flatnonzero(m))
    q = np.concatenate(Q) if Q else np.array([], int); im = np.concatenate(IM) if IM else q; iv = np.concatenate(IV) if IV else q
    F = None
    xs = np.array([]); MU = NU = np.array([], int)
    if len(q):
        MU, NU = nu[im], nu[iv]; lo, hi = a[q], a[q+1]
        flo = G[q, im]+NU; fhi = G[q+1, im]+NU; x = lo-flo*(hi-lo)/np.where(fhi != flo, fhi-flo, 1.)   # secant start
        for _ in range(12):
            f = sth(x, 1)+NU-MU*sbe(x, 1); fp = sth(x, 2)-MU*sbe(x, 2)
            left = (f > 0) == (flo > 0); lo = np.where(left, x, lo); hi = np.where(left, hi, x); flo = np.where(left, f, flo)
            xn = x-f/np.where(fp != 0, fp, 1.); bad = (xn < lo) | (xn > hi) | ~np.isfinite(xn)
            x = np.where(f == 0, x, np.where(bad, .5*(lo+hi), xn))
        # the same root reached from two monotone pieces (exactly on a shared sample): keep one
        key = np.round(x/(a[-1]-a[0]+1e-300)*1e12)
        _, uq = np.unique(np.stack([im, iv, key]), axis=1, return_index=True); uq = np.sort(uq)
        x, im, iv, MU, NU = x[uq], im[uq], iv[uq], MU[uq], NU[uq]
        xs = x; P2 = sth(x, 2)-MU*sbe(x, 2); Ph = sth(x)+NU*x-MU*sbe(x); w = np.sqrt(2*math.pi/np.abs(P2))
        Full = w*np.exp(1j*np.sign(P2)*math.pi/4)
        # a root exactly on an order-switch end: half the Gaussian (H(0) = 1/2); its Tail there is 0 (sgn(0) = 0)
        tol = 1e-12*w; half = (swl & (np.abs(x-a[0]) <= tol)) | (swr & (np.abs(x-a[-1]) <= tol))
        np.add.at(C, (im, iv), np.where(half, .5, 1.)*pref[im, iv]*Af(x)*np.exp(1j*Ph)*Full); info['n_stationary'] = len(x)
        info['n_on_switch_end'] = int(half.sum())
        dl = np.where(swl, np.inf, (x-a[0])/w); dr = np.where(swr, np.inf, (a[-1]-x)/w)
        info['min_end_distance_widths'] = float(np.minimum(dl, dr).min())
    for e, on, se in ((0, swl, -1.), (1, swr, 1.)):
        if not on: continue
        xe = a[0] if e == 0 else a[-1]; fe = G[0 if e == 0 else -1][:, None]+nu[None, :]   # (mu, nu)
        fpe = (sth(xe, 2)-nu*sbe(xe, 2))[:, None]*np.ones((1, M))
        Pe = sth(xe)+nu[None, :]*xe-nu[:, None]*sbe(xe); ge = complex(Af(xe))
        fz = fe == 0                                                                    # stationary exactly at the end
        val = np.where(fz, 0., se*ge*np.exp(1j*Pe)/(1j*np.where(fz, 1., fe)))          # exact leading endpoint terms
        x0 = np.full((M, M), np.nan)
        if len(xs):
            order = np.argsort(-np.abs(xs-xe)); x0[im[order], iv[order]] = xs[order]   # nearest interior root wins
        xe0 = xe-fe/np.where(fpe != 0, fpe, 1e-300); beyond = ((xe0-xe)*(1 if e == 1 else -1) > 0) & ~fz
        x0 = np.where(np.isnan(x0) & beyond, xe0, x0)
        ok = ~np.isnan(x0)
        if ok.any():
            ii, jj = np.nonzero(ok); x0o = x0[ii, jj]; muo, nuo = nu[ii], nu[jj]
            inside = (x0o >= a[0]) & (x0o <= a[-1]); xc = np.clip(x0o, a[0], a[-1])
            P2 = np.where(inside, sth(xc, 2)-muo*sbe(xc, 2), fpe[ii, jj])
            wv = np.sqrt(2*math.pi/np.abs(P2)); tt = (xe-x0o)/wv; use = np.abs(tt) <= T
            if use.any():
                ii, jj, xu, P2u, tu, mu_u, nu_u, xcu = ii[use], jj[use], x0o[use], P2[use], tt[use], muo[use], nuo[use], xc[use]
                dx = xu-xcu
                Ph0 = sth(xcu)+nu_u*xcu-mu_u*sbe(xcu)+(sth(xcu, 1)+nu_u-mu_u*sbe(xcu, 1))*dx+.5*P2u*dx**2
                g0 = Af(xcu); Fu = np.sqrt(2*math.pi/np.abs(P2u))*np.exp(1j*np.sign(P2u)*math.pi/4)
                Tail = _fresnel_part(P2u, xu, xu, np.full(len(xu), xe))-np.sign(xe-xu)*Fu/2
                q_e = Ph0+.5*P2u*(xe-xu)**2; fq = P2u*(xe-xu); big = np.abs(tu) > 1e-3
                fes = np.where(big, fe[ii, jj], 1.); fqs = np.where(big, fq, 1.)
                kap = np.where(big, (ge*np.exp(1j*Pe[ii, jj])/fes)/(g0*np.exp(1j*q_e)/fqs), 1.)
                val[ii, jj] = se*g0*np.exp(1j*Ph0)*Tail*kap; info['n_uniform'] += int(use.sum())
        C += pref*val; info['n_endpoint_terms'] += M*M
    return C, info


def pencil_basis(C, i, tj, N):
    """Exponential-basis chain values -> (N+1, 2, N+1, 2) [m, fm, n, fn] in the dsm_method basis."""
    return np.einsum('mfa,ab,bnc->mfnc', dw._from_exp(tj, N), C, dw._to_exp(i, N))


def grid(wp, xw, yw, k, n_per_rad=None, nmin=20000):
    """Real angles of the path's propagating segment: the corner quadrant (corner paths) or the half plane (one-axis)."""
    if xw and yw: a, b = wp._segment(xw, yw)
    else:
        psi, _ = wp.E[(xw or yw)[0]]; a, b = psi-math.pi/2, psi+math.pi/2
    n = max(nmin, int((b-a)*(n_per_rad or 0)))
    e = 1e-7*(b-a); return np.linspace(a+e, b-e, n)


def pencil_exp_fast(ch, N, T=8., nbr=2500, mu_max=None, nu_max=None):
    """pencil_exp (pencil-stationary-2) with the same mathematics, faster (Part 2b speed-up B, change 1):
      * one CubicSpline on the stacked (theta, beta, Re A, Im A) instead of four;
      * the root brackets of Phi' = theta' + nu - mu beta' found for all (mu, nu) at once: on each bracketing interval
        [a_j, a_j+1] and for each mu, the crossed integer levels nu form the contiguous range between -G(a_j; mu) and
        -G(a_j+1; mu) (closed ends) -> one vectorised range expansion, no Python loop over mu or monotone pieces.
    Duplicate roots (a level exactly on a shared sample) are removed as in pencil_exp. Returns (C, info) like pencil_exp.
    mu_max / nu_max (change F2): only the entries |mu| <= mu_max (output), |nu| <= nu_max (input) are computed, the rest of C
    is 0; every computed entry is the same as without the restriction (each (mu, nu) pair is evaluated on its own)."""
    af = ch['a']; Y = np.stack([ch['theta'], ch['beta'], ch['A'].real, ch['A'].imag], 1); S = CubicSpline(af, Y)
    sth = lambda x, d=0: S(x, d)[..., 0]; sbe = lambda x, d=0: S(x, d)[..., 1]
    Af = lambda x: (lambda v: v[..., 2]+1j*v[..., 3])(S(x))
    step = max(1, (len(af)-1)//nbr); a = np.r_[af[:-1:step], af[-1]]
    swl, swr = ch.get('switch', (False, False))
    nu = np.arange(-N, N+1); M = 2*N+1
    mu_max = int(N) if mu_max is None else min(int(mu_max), int(N)); nu_max = int(N) if nu_max is None else min(int(nu_max), int(N))
    mus = np.arange(-mu_max, mu_max+1); nus = np.arange(-nu_max, nu_max+1); o_m, o_n = int(N)-mu_max, int(N)-nu_max
    pref = (1/math.pi)*((-1j)**nu)[:, None]*(1j**nu)[None, :]
    C = np.zeros((M, M), complex); info = dict(n_stationary=0, min_end_distance_widths=np.inf, n_endpoint_terms=0, n_uniform=0)
    d1 = S(a, 1); t1 = d1[:, 0]; b1 = d1[:, 1]
    G = t1[:, None]-mus[None, :]*b1[:, None]                                  # [a, mu]; Phi' = G + nu
    lo_l = np.minimum(-G[:-1], -G[1:]); hi_l = np.maximum(-G[:-1], -G[1:])   # crossed levels nu in [lo_l, hi_l] (closed)
    v0 = np.maximum(np.ceil(lo_l), -nu_max).astype(np.int64); v1 = np.minimum(np.floor(hi_l), nu_max).astype(np.int64)
    cnt = np.maximum(v1-v0+1, 0); tot = int(cnt.sum())
    xs = np.array([]); im = iv = np.array([], int)
    if tot:
        jj, mm = np.nonzero(cnt); c = cnt[jj, mm]; q = np.repeat(jj, c); gm = np.repeat(mm, c); im = gm+o_m
        start = np.repeat(v0[jj, mm], c); off = np.arange(tot)-np.repeat(np.cumsum(c)-c, c); NU = start+off; iv = NU+N
        MU = mus[gm]; lo, hi = a[q], a[q+1]
        flo = G[q, gm]+NU; fhi = G[q+1, gm]+NU; x = lo-flo*(hi-lo)/np.where(fhi != flo, fhi-flo, 1.)
        act = np.arange(len(x)); xtol = 4*np.finfo(float).eps*max(abs(a[0]), abs(a[-1]), a[-1]-a[0])
        for _ in range(12):                                   # the same safeguarded Newton; converged roots leave the set
            xa = x[act]; v1_ = S(xa, 1); v2_ = S(xa, 2)
            f = v1_[:, 0]+NU[act]-MU[act]*v1_[:, 1]; fp = v2_[:, 0]-MU[act]*v2_[:, 1]
            la, ha, fa = lo[act], hi[act], flo[act]
            left = (f > 0) == (fa > 0); la = np.where(left, xa, la); ha = np.where(left, ha, xa); fa = np.where(left, f, fa)
            xn = xa-f/np.where(fp != 0, fp, 1.); bad = (xn < la) | (xn > ha) | ~np.isfinite(xn)
            xnew = np.where(f == 0, xa, np.where(bad, .5*(la+ha), xn))
            lo[act], hi[act], flo[act], x[act] = la, ha, fa, xnew
            keep = (np.abs(xnew-xa) > xtol) & (f != 0)
            act = act[keep]
            if not len(act): break
        key = np.round(x/(a[-1]-a[0]+1e-300)*1e12)
        _, uq = np.unique(np.stack([im, iv, key]), axis=1, return_index=True); uq = np.sort(uq)
        x, im, iv, MU, NU = x[uq], im[uq], iv[uq], MU[uq], NU[uq]
        xs = x; v0_ = S(x); v2_ = S(x, 2)
        P2 = v2_[:, 0]-MU*v2_[:, 1]; Ph = v0_[:, 0]+NU*x-MU*v0_[:, 1]; w = np.sqrt(2*math.pi/np.abs(P2))
        Full = w*np.exp(1j*np.sign(P2)*math.pi/4)
        tol = 1e-12*w; half = (swl & (np.abs(x-a[0]) <= tol)) | (swr & (np.abs(x-a[-1]) <= tol))
        np.add.at(C, (im, iv), np.where(half, .5, 1.)*pref[im, iv]*(v0_[:, 2]+1j*v0_[:, 3])*np.exp(1j*Ph)*Full); info['n_stationary'] = len(x)
        info['n_on_switch_end'] = int(half.sum())
        dl = np.where(swl, np.inf, (x-a[0])/w); dr = np.where(swr, np.inf, (a[-1]-x)/w)
        info['min_end_distance_widths'] = float(np.minimum(dl, dr).min())
    for e, on, se in ((0, swl, -1.), (1, swr, 1.)):
        if not on: continue
        xe = a[0] if e == 0 else a[-1]; fe = G[0 if e == 0 else -1][:, None]+nus[None, :]       # [mu, nu] sub-block
        ve0 = S(xe); ve2 = S(xe, 2)
        fpe = (ve2[0]-mus*ve2[1])[:, None]*np.ones((1, len(nus)))
        Pe = ve0[0]+nus[None, :]*xe-mus[:, None]*ve0[1]; ge = complex(ve0[2]+1j*ve0[3])
        fz = fe == 0
        val = np.where(fz, 0., se*ge*np.exp(1j*Pe)/(1j*np.where(fz, 1., fe)))
        x0 = np.full(fe.shape, np.nan)
        if len(xs):
            order = np.argsort(-np.abs(xs-xe)); x0[im[order]-o_m, iv[order]-o_n] = xs[order]
        xe0 = xe-fe/np.where(fpe != 0, fpe, 1e-300); beyond = ((xe0-xe)*(1 if e == 1 else -1) > 0) & ~fz
        x0 = np.where(np.isnan(x0) & beyond, xe0, x0)
        ok = ~np.isnan(x0)
        if ok.any():
            ii, jj2 = np.nonzero(ok); x0o = x0[ii, jj2]; muo, nuo = mus[ii], nus[jj2]
            inside = (x0o >= a[0]) & (x0o <= a[-1]); xc = np.clip(x0o, a[0], a[-1])
            vc2 = S(xc, 2); P2 = np.where(inside, vc2[:, 0]-muo*vc2[:, 1], fpe[ii, jj2])
            wv = np.sqrt(2*math.pi/np.abs(P2)); tt = (xe-x0o)/wv; use = np.abs(tt) <= T
            if use.any():
                ii, jj2, xu, P2u, tu, mu_u, nu_u, xcu = ii[use], jj2[use], x0o[use], P2[use], tt[use], muo[use], nuo[use], xc[use]
                dx = xu-xcu; vc0 = S(xcu); vc1 = S(xcu, 1)
                Ph0 = vc0[:, 0]+nu_u*xcu-mu_u*vc0[:, 1]+(vc1[:, 0]+nu_u-mu_u*vc1[:, 1])*dx+.5*P2u*dx**2
                g0 = vc0[:, 2]+1j*vc0[:, 3]; Fu = np.sqrt(2*math.pi/np.abs(P2u))*np.exp(1j*np.sign(P2u)*math.pi/4)
                Tail = _fresnel_part(P2u, xu, xu, np.full(len(xu), xe))-np.sign(xe-xu)*Fu/2
                q_e = Ph0+.5*P2u*(xe-xu)**2; fq = P2u*(xe-xu); big = np.abs(tu) > 1e-3
                fes = np.where(big, fe[ii, jj2], 1.); fqs = np.where(big, fq, 1.)
                kap = np.where(big, (ge*np.exp(1j*Pe[ii, jj2])/fes)/(g0*np.exp(1j*q_e)/fqs), 1.)
                val[ii, jj2] = se*g0*np.exp(1j*Ph0)*Tail*kap; info['n_uniform'] += int(use.sum())
        C[o_m:o_m+len(mus), o_n:o_n+len(nus)] += pref[o_m:o_m+len(mus), o_n:o_n+len(nus)]*val; info['n_endpoint_terms'] += val.size
    return C, info
