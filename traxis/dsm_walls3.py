"""Wall correction v3: ray corner paths (amendment 3 of DSM Stage 5; NEW research module; dsm_walls / dsm_walls2 unchanged).

WallPaths3 = dsm_walls2.WallPaths2 (rules E1 / E3, guards G1 / G2, order-switch splitting) with a new treatment of corner
paths (an x-word and a y-word). One-axis paths are unchanged (v2: spectral integral with legs).

Corner path P (edge word e_1 .. e_n), initial wave type i. The plane-wave chains of P split into
  * type-preserving chains (no S0 <-> SH0 conversion at any edge; every A0 chain):
        M_P,i = R_P,i(ray) x G_P,i
    G_P,i is the exact image solution: the source multipole mirrored through the edges of P, translated to the receiver with
    Graf's addition theorem (exact Hankel functions, every angular order). R_P,i(ray) is the product of the repaired
    edge reflection coefficients R_ii(kt) at the ray's tangential wavenumbers (the ray from the source to the receiver
    through P, from the image geometry). This neglects the angle dependence of R across the spectrum that reaches the
    receiver (estimated separately: 'correction' below), corner diffraction and edge waves turning a corner.
  * converting chains (at least one S0 <-> SH0 conversion): no image source exists (other wavenumber, other direction).
    They are integrated numerically over the real (propagating) part of the quadrant contour only, without the
    evanescent legs, with the repaired R at every angle and the ray edge order (order switches split as in v2). The
    integrand of a converting chain vanishes at both ends of the segment (no conversion at normal incidence, conversion
    -> 0 at grazing), so cutting the legs leaves no endpoint jump; an optional smooth taper (C-infinity, exp(-1 / x)
    type) of width `taper` x segment can be applied to test this.
  * optional diagnostic ('correction', not part of the main method): the same real-segment integral for the
    type-preserving chains with amplitude R(alpha) - R(ray), i.e. the first estimate of the error of the ray R.
No evanescent leg is used in corner paths, so no edge-created near field is reflected at a perpendicular edge.
Edge waves (poles of R above k_SH0 / k_A0) are therefore not carried around corners; they remain in one-axis paths.

Every result written with this module carries VERSION; loaders must check it (no reuse of other corner methods).
"""
import math

import numpy as np
from scipy.special import hankel2

from traxis import dsm_walls as dw, dsm_walls2 as dw2

VERSION = 'walls3-raycorner-1'


def _mirror(E, e, p):
    psi, X = E[e]; n = np.array([math.cos(psi), math.sin(psi)]); return p-2*(p@n-X)*n


def image_map(E, xw, yw):
    """Q(p) = A p + c (source-relative coordinates): the field of the path at p equals the source field at Q(p)
    (Q = M_e1 o M_e2 o ... o M_en, as in the R = identity image tests)."""
    word = list(xw)+list(yw)
    def Q(p):
        p = np.asarray(p, float)
        for e in reversed(word): p = _mirror(E, e, p)
        return p
    c = Q(np.zeros(2)); A = np.stack([Q(np.array([1., 0.]))-c, Q(np.array([0., 1.]))-c], 1)
    return A, c, Q


def image_graf(E, xw, yw, shift, k, i, N):
    """Exact image solution of one path for wave i (R = identity): (N+1, 2, N+1, 2) [m, fm, n, fn], regular coefficients
    at the receiver from the outgoing coefficients at the source (conventions of dsm_walls.direct_translation)."""
    A, c, Q = image_map(E, xw, yw); s_img = -A.T@c; det = np.linalg.det(A); phA = math.atan2(A[1, 0], A[0, 0])
    Ee = dw._to_exp(i, N); nu = np.arange(-N, N+1); Em = np.zeros_like(Ee)
    if det > 0: Em = Ee*np.exp(1j*nu*phA)[:, None, None]
    else: Em[::-1] = Ee*(np.exp(1j*nu*phA)*(-1.)**nu)[:, None, None]        # e'_{-nu} = (-1)^nu e^{i nu phA} e_nu
    d = np.asarray(shift, float)-s_img; rho = math.hypot(*d); ph = math.atan2(d[1], d[0])
    q = nu[None, :]-nu[:, None]; G = hankel2(q, k*rho)*np.exp(1j*q*ph)
    return np.einsum('mfa,ab,bnc->mfnc', dw._from_exp(i, N), G, Em)


def ray_angle(E, xw, yw, shift):
    """Initial direction of the ray source -> receiver through the path, and its length."""
    _, _, Q = image_map(E, xw, yw); q = Q(np.asarray(shift, float)); return math.atan2(q[1], q[0]), math.hypot(*q)


def smooth_step(x):
    x = np.clip(x, 0., 1.); g = lambda u: np.where(u > 0, np.exp(-1/np.where(u > 0, u, 1.)), 0.)
    return g(x)/(g(x)+g(1-x))


def chain_types(h):
    """Wave types after each reflection, from a dsm_walls2 history integer (digits 1-3 x-edge, 4-6 y-edge, + new type)."""
    out = []; h = int(h)
    while h: d = h % 10; out.append((d-1) % 3); h //= 10
    return out[::-1]


class WallPaths3(dw2.WallPaths2):
    """See the module docstring. taper: fraction of the corner segment used for each smooth end taper (0: none);
    correction: also compute the R(alpha) - R(ray) real-segment integral of type-preserving chains, returned separately
    in self.last_corr (same shape as the output of apply; not added to it)."""

    def __init__(self, *a, taper=0., correction=False, corner_parts=('ray', 'conv'), **kw):
        super().__init__(*a, **kw); self.taper = taper; self.correction = correction; self.debug = True
        self.corner_parts = corner_parts            # diagnostics: evaluate only some parts of the corner paths
        self._mode = None; self._rray = {}; self.ray_info = []; self._swcache = {}; self._sig_additive = True
        self._sig_conv_only = True     # order switches matter only for converting chains (type-preserving: order-free)
        self._g2_source_total = True   # G2 at the receiver: total decay for source-anchored components (amendment 3)

    def _switches(self, xw, yw, k, lo, hi, n=4001):
        """As WallPaths2._switches (order switches of all chains on [lo, hi]), with all bisections done together and the
        result cached per (path, type, segment): identical switch points, far fewer propagations."""
        if self.kall is None: return []
        i = int(np.argmin([abs(x-k) for x in self.kall])); key = (tuple(xw), tuple(yw), i, round(lo, 12), round(hi, 12))
        if key in self._swcache: return self._swcache[key]
        a = np.linspace(lo, hi, n); s = self._signature(xw, yw, self.kall, a.astype(complex), i)
        q = np.flatnonzero(s[:-1] != s[1:]); x0, x1, s0 = a[q].copy(), a[q+1].copy(), s[q].copy()
        # refinement: 63 interior points per bracket in one call, 6 rounds (bracket / 64^6 ~ 1e-14 rad), first change kept
        u = np.arange(1, 64)/64.
        for _ in range(6):
            if not len(q) or (x1-x0).max() < 1e-12: break
            xm = x0[:, None]+(x1-x0)[:, None]*u[None, :]
            sm = self._signature(xw, yw, self.kall, xm.ravel().astype(complex), i).reshape(xm.shape)
            ch = sm != s0[:, None]; j = np.where(ch.any(1), ch.argmax(1), 63)
            nx0 = np.where(j > 0, xm[np.arange(len(q)), np.maximum(j-1, 0)], x0); nx1 = np.where(j < 63, xm[np.arange(len(q)), np.minimum(j, 62)], x1)
            x0, x1 = nx0, nx1
        out = list(.5*(x0+x1)); self._swcache[key] = out; return out

    def _segment(self, xw, yw):
        px, _ = self.E[xw[0]]; py, _ = self.E[yw[0]]; d = (py-px+math.pi) % (2*math.pi)-math.pi
        a = px if d > 0 else py; return a, a+math.pi/2

    def contour(self, xw, yw, k, nalpha_per, D, nmin, delta=None, xmin=.1, gap=None):
        al, w = super().contour(xw, yw, k, nalpha_per, D, nmin, delta=delta, xmin=xmin, gap=gap)
        if not (xw and yw) or self._mode is None: return al, w
        re = al.imag == 0; al, w = al[re], w[re]
        if self.taper > 0:
            a, b = self._segment(xw, yw); t = self.taper*(b-a); x = al.real
            w = w*smooth_step((x-a)/t)*smooth_step((b-x)/t)
        return al, w

    def _corner_real(self, b, k, rint, cor, out, corr, dmax_type, path_weight, P, nalpha_per, nmin):
        """Real-segment integral of corner paths in one propagation per (path, type): converting chains -> out (main
        method), type-preserving chains with amplitude R(alpha) - R(ray) -> corr (diagnostic). Same quadrature, source
        spectrum and Jacobi-Anger expansion as dsm_walls.WallPaths.apply."""
        parts = b.shape[0]; M = self.nout+1; ns = np.arange(M); eps = np.where(ns == 0, 1., 2.); mi = (-1j)**ns
        def powers(E):
            V = np.empty((M, len(E)), complex); V[0] = 1.
            for m in range(1, M): V[m] = V[m-1]*E
            return V
        def expand(dest, tj, A, E):
            Pp = A@powers(E).T; Q = A@powers(1/E).T; c, s_ = (Pp+Q)/2, (Pp-Q)/2j; f = (eps*mi)[None, :]
            if tj != dw.SH:
                dest[:, :, 0, tj] += f*c; dest[:, :, 1, tj] += f*s_
            else:
                v = f*s_; v[:, 0] = (f*c)[:, 0]; dest[:, :, 0, tj] += v
                v = -(f*c); v[:, 0] = 0.; dest[:, :, 1, tj] += v
        self._mode = 'real'
        try:
            for D, xw, yw, gap in cor:
                for i in range(3):
                    if i == 1 and not self.correction: continue             # A0 never converts
                    if dmax_type is not None and D > dmax_type[i]: continue
                    pw = np.ones(P) if path_weight is None else np.broadcast_to(np.asarray(path_weight(D, i), float), (P,))
                    bi = b[:, :M, :, i]
                    if not pw.any() or not np.any(bi): continue
                    rr = self.ray_R(xw, yw, k, rint, i)[0] if self.correction else None
                    alpha, wq = self.contour(xw, yw, k[i], nalpha_per, D, nmin, gap=gap)
                    E0 = np.exp(1j*alpha); V = powers(E0); W = powers(1/E0); cos_, sin_ = (V+W)/2, (V-W)/2j
                    if i != dw.SH: S = bi[:, :, 0]@(cos_*(1j**ns)[:, None])+bi[:, :, 1]@(sin_*(1j**ns)[:, None])
                    else:
                        tc = sin_.copy(); tc[0] = 1.; ts = -cos_; ts[0] = 0.
                        S = bi[:, :, 0]@(tc*(1j**ns)[:, None])+bi[:, :, 1]@(ts*(1j**ns)[:, None])
                    S = ((pw[:, None, None]*S[None])*wq[None, None, :]).reshape(P*parts, -1)
                    res = dw2.WallPaths2._propagate(self, xw, yw, k, rint, alpha, i, np.zeros(len(alpha), bool))
                    acc = {}
                    for (amp, tj, beta, ph), h in zip(res, self.last_hist):
                        nz = np.flatnonzero(amp != 0)
                        if not len(nz): continue
                        same = all(t == i for t in chain_types(h[nz[0]]))
                        if same and not self.correction: continue
                        if not same and 'conv' not in self.corner_parts: continue
                        a_ = amp-rr if same else amp; m = amp != 0
                        bm = beta[m]; tr = -k[tj]*(np.cos(bm)*self.shift[0]+np.sin(bm)*self.shift[1])
                        acc.setdefault((same, tj), []).append((S[:, m]*(a_[m]*np.exp(1j*(ph[m]+tr)))[None, :], np.exp(1j*bm)))
                    for (same, tj), L in acc.items():
                        expand(corr if same else out, tj, np.concatenate([x[0] for x in L], 1), np.concatenate([x[1] for x in L]))
        finally:
            self._mode = None

    def ray_R(self, xw, yw, k, rint, i):
        """R product of the type-preserving chain at the ray of the path (and the ray angle), checked against the segment."""
        al, D = ray_angle(self.E, xw, yw, self.shift); a, b = self._segment(xw, yw)
        al = al+2*math.pi*round((.5*(a+b)-al)/(2*math.pi))
        if not (a < al < b): raise ArithmeticError(f'ray angle {al} outside the corner segment [{a}, {b}] of {xw}|{yw}')
        def diag(kt, nopole=None):                     # conversions off: only the type-preserving chain is propagated
            R = rint(kt, nopole=nopole) if nopole is not None else rint(kt); Rd = np.zeros_like(R); Rd[:, i, i] = R[:, i, i]; return Rd
        g = self.guards; self.guards = False         # (G1 / G2 run on the full R in the converting-chain pass)
        try: res = dw2.WallPaths2._propagate(self, xw, yw, k, diag, np.array([al], complex), i)
        finally: self.guards = g
        R = [amp[0] for (amp, tj, beta, ph), h in zip(res, self.last_hist) if tj == i and all(t == i for t in chain_types(h[0]))]
        if len(R) != 1: raise ArithmeticError(f'{len(R)} type-preserving chains at the ray of {xw}|{yw} type {i}')
        return complex(R[0]), al, D

    def apply(self, b, k, rint, Nw, paths=None, dmax_type=None, path_weight=None, nweights=1, **kw):
        self.kall = [float(x) for x in k]; allp = self.paths if paths is None else paths
        one = [p for p in allp if not (p[1] and p[2])]; cor = [p for p in allp if p[1] and p[2]]
        parts = b.shape[0]; M = self.nout+1; P = nweights
        common = dict(dmax_type=dmax_type, path_weight=path_weight, nweights=nweights, **kw)
        self._mode = None
        out = dw.WallPaths.apply(self, b, k, rint, Nw, paths=one, **common) if one else np.zeros((P*parts, M, 2, 3), complex)
        for D, xw, yw, gap in (cor if 'ray' in self.corner_parts else []):
            for i in range(3):
                if dmax_type is not None and D > dmax_type[i]: continue
                pw = np.ones(P) if path_weight is None else np.broadcast_to(np.asarray(path_weight(D, i), float), (P,))
                bi = b[:, :M, :, i]
                if not pw.any() or not np.any(bi): continue
                R, al, Dray = self.ray_R(xw, yw, k, rint, i)
                if abs(Dray-D) > 1e-9: raise ArithmeticError(f'image distance {Dray} != path length {D}')
                G = image_graf(self.E, xw, yw, self.shift, k[i], i, self.nout)
                a = R*np.einsum('mfnc,jnc->jmf', G, bi)
                for p in range(P): out[p*parts:(p+1)*parts, :, :, i] += pw[p]*a
                self.ray_info.append(dict(path=''.join(xw)+'|'+''.join(yw), D=D, type=i, alpha=al, R=R))
        self.last_corr = np.zeros_like(out)
        if cor and ('conv' in self.corner_parts or self.correction):
            self._corner_real(b, k, rint, cor, out, self.last_corr, dmax_type, path_weight, P, kw.get('nalpha_per', 2.), kw.get('nmin', 128))
            for tj in range(3): self.last_corr[:, Nw[tj]+1:, :, tj] = 0.
        for tj in range(3): out[:, Nw[tj]+1:, :, tj] = 0.
        return out
