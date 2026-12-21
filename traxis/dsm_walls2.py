"""Wall correction v2 (amendment 2 of DSM Stage 5; NEW research module; traxis.dsm_walls is unchanged).

WallPaths2 = dsm_walls.WallPaths with three changes, all confined to corner paths (an x-word and a y-word) except the
guards, which run on every path:

1. Evanescent locality (rule E1). Each plane wave remembers, per axis u in {x, y}, whether its wavenumber component k_u
   was set by a reflection at a u-edge ("edge-anchored") or is still the source's own spectrum. A wave whose k_u is complex
   (evanescent along u) and created at a u-edge (made evanescent there, or converted there to another wave type)
   exists only close to that edge. Reflecting it at a v-edge (the
   perpendicular axis) would use its field beyond the u-edge, outside the plate, where it grows exponentially. That is
   corner diffraction, which is not modelled. Such a wave is therefore not passed to a v-edge (it still reaches the
   parallel u-edges and the receiver, both with their exponential decay). One-axis paths never meet this case, so they
   are unchanged bit for bit.
   Before E1, this case gave growth like (kappa / k)^(2 m) over m perpendicular bounces with no decay. That was the cause
   of the Stage 5.8b divergence (docs/research-results/dsm/stage5/t58b_diag).
2. Guards. Every violation raises WallGuardError, with the path, wave, angle and values; nothing is clipped.
   G1 (energy): for a reflection with real kt and a propagating incident type i,
       sum_j |R_ji|^2 Re(kx_j) / kx_i <= 1 + G1_TOL.
   G2 (no growth with distance): every evanescent component (axis u, complex k_u) must decay from its anchor (the source,
   or the last u-edge) to the point that consumes it (the next u-edge or the receiver): factor <= 1 + G2_TOL.
   Reported, not a guard: 'gain_max', the largest product of |R| collected by an edge-created near field since its
   creation times its decay. A guard on it was tried; it flagged validated one-axis physics: near a branch point
   (kt just above k_S0), an evanescent S0 decays slowly and |R| ~ 5 (potential amplitudes of near-grazing waves are large
   at small power), giving 2.7 on the single edge pair |TB at 24 kHz.
3. Order-switch splitting. The real segment of a corner contour is also split where any plane-wave chain changes its
   x/y edge order. Those are jumps of the integrand, and they caused the slow O(h) quadrature convergence (0.5-4 %) of
   corner paths. Each switch is located by bisection to 1e-12 rad.
"""
import math

import numpy as np

from traxis import dsm_walls as dw

G1_TOL = 1e-2          # R tables balance power to 8e-6 at their nodes; the cubic spline between nodes adds up to ~1e-3
G2_TOL = 1e-6


class WallGuardError(ArithmeticError):
    pass


class WallPaths2(dw.WallPaths):
    """See the module docstring. split_switches: locate order switches on corner real segments (rule 3)."""

    def __init__(self, *a, split_switches=True, guards=True, e1='created', order='evanescent-first', **kw):
        super().__init__(*a, **kw); self.split_switches = split_switches; self.guards = guards; self.e1 = e1; self.order = order
        self.stats = dict(e1_dropped=0, g1_max=0., g2_max=0., gain_max=0., switches=0)

    # ------------------------------------------------------------------------------------------------ contour
    def contour(self, xw, yw, k, nalpha_per, D, nmin, delta=None, xmin=.1, gap=None):
        alpha, w = super().contour(xw, yw, k, nalpha_per, D, nmin, delta=delta, xmin=xmin, gap=gap)
        if not (xw and yw and self.split_switches): return alpha, w
        # rebuild the real segment with the order switches as extra split points (same rule for panels as the base class)
        real = alpha.imag == 0; lo, hi = alpha[real].real.min(), alpha[real].real.max()
        sw = self._switches(xw, yw, k, lo, hi)
        if not sw: return alpha, w
        self.stats['switches'] += len(sw)
        base_bp = self._base_breaks(k, lo, hi)
        bp = np.unique(np.round(np.r_[base_bp, sw], 12))
        xg, wg = np.polynomial.legendre.leggauss(16); phi, wphi = [], []
        for p0, p1 in zip(bp[:-1], bp[1:]):
            if p1-p0 < 1e-11: continue
            npan = max(2, int(1.5*nalpha_per*k*D*(p1-p0)/math.pi/16)+1, int(nmin*(p1-p0)/(hi-lo)/16)+1)
            e = np.linspace(0., 1., npan+1); sv = (((e[:-1]+e[1:])/2)[:, None]+(np.diff(e)/2)[:, None]*xg[None, :]).ravel()
            ws = ((np.diff(e)/2)[:, None]*wg[None, :]).ravel()
            phi.append(p0+(p1-p0)*(3*sv**2-2*sv**3)); wphi.append((p1-p0)*6*sv*(1-sv)*ws)
        phi, wphi = np.concatenate(phi), np.concatenate(wphi)
        return np.r_[phi, alpha[~real]], np.r_[wphi/math.pi, w[~real]]

    def _base_breaks(self, k, lo_, hi_):
        bp = [lo_, hi_]
        if self.kall is not None:
            kk = self.kall; vals = set(kk)|{math.sqrt(x*x-y*y) for x in kk for y in kk if x > y}
            for v in vals:
                if v < k:
                    for c in (math.asin(v/k), math.acos(v/k)):
                        for ang in (c, -c, math.pi-c, c-math.pi):
                            for base in (0., math.pi/2, math.pi, -math.pi/2):
                                t = base+ang; t = t+2*math.pi*round((0.5*(lo_+hi_)-t)/(2*math.pi))
                                if lo_+1e-9 < t < hi_-1e-9: bp.append(t)
        return np.array(bp)

    def _signature(self, xw, yw, k, alpha, i):
        """Per angle: hash of the edge orders of every chain (the integrand is smooth where it does not change)."""
        self._sig_mode = True
        try:
            waves = self._propagate(xw, yw, k, None, alpha, i, None, orders_only=True)
        finally:
            self._sig_mode = False
        return waves

    def _switches(self, xw, yw, k, lo, hi, n=4001):
        if self.kall is None: return []
        i = int(np.argmin([abs(x-k) for x in self.kall])); a = np.linspace(lo, hi, n); s = self._signature(xw, yw, self.kall, a.astype(complex), i)
        out = []
        for q in np.flatnonzero(s[:-1] != s[1:]):
            x0, x1 = a[q], a[q+1]; s0 = s[q]
            for _ in range(40):
                xm = .5*(x0+x1); sm = self._signature(xw, yw, self.kall, np.array([xm], complex), i)[0]
                if sm == s0: x0 = xm
                else: x1 = xm
                if x1-x0 < 1e-12: break
            out.append(.5*(x0+x1))
        return out

    # ------------------------------------------------------------------------------------------------ propagation
    def _propagate(self, xw, yw, k, rint, alpha, i, nopole=None, orders_only=False):
        """As dsm_walls.WallPaths._propagate, plus rule E1 and the guards (module docstring). orders_only: no reflection
        coefficients, returns an int64 signature per angle of the edge-order choices of all chains (types follow every
        reflection with a nonzero coupling: S0 <-> SH0, A0 alone)."""
        n = len(alpha); nx, ny = len(xw), len(yw); corner = bool(nx and ny)
        PX = np.array([self.E[e][0] for e in xw]+[0.]); XX = np.array([self.E[e][1] for e in xw]+[0.])
        PY = np.array([self.E[e][0] for e in yw]+[0.]); XY = np.array([self.E[e][1] for e in yw]+[0.])
        one = np.ones(n, bool)
        waves = [dict(amp=np.ones(n, complex), ti=i, beta=alpha.astype(complex), ph=np.zeros(n, complex), ix=np.zeros(n, int),
                      iy=np.zeros(n, int), pos=np.zeros((n, 2)), ancx=~one, ancy=~one, cx=np.zeros(n), cy=np.zeros(n),
                      gx=np.ones(n), gy=np.ones(n), crx=~one, cry=~one, sig=np.zeros(n, np.int64))]
        self.last_hist = []; sig_all = np.zeros(n, np.int64); pathinfo = f'{"".join(xw)}|{"".join(yw)} type {i}'
        for step in range(nx+ny):
            new = []
            for w in waves:
                ti, beta = w['ti'], w['beta']; live = w['amp'] != 0
                d = np.stack([np.cos(beta), np.sin(beta)], 1)
                info = []
                for P, XE, idx, nmax in ((PX, XX, w['ix'], nx), (PY, XY, w['iy'], ny)):
                    has = idx < nmax; psi = P[np.minimum(idx, nmax)]; X = XE[np.minimum(idx, nmax)]
                    kn = k[ti]*np.cos(beta-psi); ang = np.angle(kn)
                    app = has & (ang > -3*np.pi/4) & (ang < np.pi/4) & (abs(kn) > 1e-12*k[ti])
                    prop = app & (abs(ang) < np.pi/8)
                    nu = np.stack([np.cos(psi), np.sin(psi)], 1); vn = (nu*d.real).sum(1)
                    t = np.where(prop & (vn > 0), (X-(nu*w['pos']).sum(1))/np.where(vn > 0, vn, 1.), np.inf)
                    info.append((app, prop, t, psi, X))
                (ax, rx, tx, psx, Xx_), (ay, ry, ty, psy, Xy_) = info
                choose_x = np.where(ax & ay, np.where(rx & ry, tx <= ty, np.where(rx != ry, rx, True)), ax)
                keep = live & (ax | ay)
                kxw, kyw = k[ti]*d[:, 0], k[ti]*d[:, 1]
                evx = np.abs(kxw.imag) > 1e-9*abs(k[ti]); evy = np.abs(kyw.imag) > 1e-9*abs(k[ti])
                if corner and self.order == 'evanescent-first':
                    # rule E3: a component that decays towards the next edge of its own axis meets that edge first (its
                    # near field is consumed, with its decay, before any reflection at the perpendicular edges); both
                    # decaying: the stronger decay first. Ray order otherwise. (R = identity: order-independent, exact.)
                    ex, ey = ax & evx, ay & evy
                    choose_x = np.where(ex & ~ey, True, np.where(ey & ~ex, False,
                                        np.where(ex & ey, np.abs(kxw.imag) >= np.abs(kyw.imag), choose_x)))
                # rule E1: an evanescent component along the other axis that was created at an edge of that axis (a
                # near field of that edge, not the source's own spectrum or its mirror image) may not meet this edge
                if corner:
                    if self.e1 == 'strict': bad = keep & np.where(choose_x, evy, evx)
                    else: bad = keep & np.where(choose_x, evy & w['cry'], evx & w['crx'])
                    if bad.any():
                        if not orders_only: self.stats['e1_dropped'] += int(bad.sum())
                        keep = keep & ~bad
                if not keep.any(): continue
                psi = np.where(choose_x, psx, psy); X = np.where(choose_x, Xx_, Xy_); tt = np.where(choose_x, tx, ty)
                nu = np.stack([np.cos(psi), np.sin(psi)], 1)
                pos = np.where(np.isfinite(tt)[:, None], w['pos']+np.where(np.isfinite(tt), tt, 0.)[:, None]*d.real,
                               w['pos']+(X-(nu*w['pos']).sum(1))[:, None]*nu)
                kn = k[ti]*np.cos(beta-psi); kt = k[ti]*np.sin(beta-psi); sc = abs(kt)+1e-30
                kt = np.where(abs(kt.imag) <= 1e-9*sc, kt.real+0j, np.where(abs(kt.real) <= 1e-9*sc, 1j*kt.imag, kt))
                # signed edge coordinate along its axis (x for x-edges, y for y-edges) relative to the source
                Xs = X*np.where(choose_x, np.cos(psi), np.sin(psi))
                if self.guards and not orders_only:
                    # G2 at consumption of the component normal to this edge (anchor -> this edge)
                    ku = np.where(choose_x, kxw, kyw); cu = np.where(choose_x, w['cx'], w['cy'])
                    gu = np.where(np.where(choose_x, w['crx'], w['cry']), np.where(choose_x, w['gx'], w['gy']), 1.)
                    ev = np.where(choose_x, evx, evy) & keep
                    if ev.any():
                        dec = np.exp(np.clip((-1j*ku*(Xs-cu)).real, -700, 700))    # |exp(-i k_u (X - c_u))|
                        self.stats['gain_max'] = max(self.stats.get('gain_max', 0.), float((gu*dec)[ev].max()))
                        g = dec; self.stats['g2_max'] = max(self.stats['g2_max'], float(g[ev].max()))
                        if (g[ev] > 1+G2_TOL).any():
                            q = np.flatnonzero(ev & (g > 1+G2_TOL))[0]
                            raise WallGuardError(f'G2 growth {g[q]:.4g} on {pathinfo} step {step} wave {ti} alpha {alpha[q]:.6g}')
                sig_add = np.where(choose_x, 1, 2).astype(np.int64)
                if orders_only:
                    for tj in ((0, 2) if ti != 1 else (1,)):
                        knj = np.sqrt(k[tj]**2-kt**2+0j); ang = np.angle(knj)
                        knj = np.where((ang > -3*np.pi/4) & (ang < np.pi/4), knj, -knj)
                        dx = (-knj*np.cos(psi)-kt*np.sin(psi))/k[tj]; dy = (-knj*np.sin(psi)+kt*np.cos(psi))/k[tj]
                        nb = -1j*np.log(np.where(keep, dx+1j*dy, 1.))
                        s = np.where(keep, w['sig']*7+sig_add*(1+tj), w['sig']*7)
                        evn_new = np.abs(knj.imag) > 1e-9*k[tj]
                        conv = tj != ti        # a converted wave's evanescence is new (its own decay), not the incident's mirror image
                        crx = np.where(choose_x, evn_new & (w['crx'] | ~evx | conv), w['crx']); cry = np.where(choose_x, w['cry'], evn_new & (w['cry'] | ~evy | conv))
                        new.append(dict(amp=np.where(keep, w['amp'], 0.)+0j, ti=tj, beta=nb, ph=w['ph'], ix=w['ix']+choose_x, iy=w['iy']+(~choose_x),
                                        pos=pos, ancx=w['ancx'], ancy=w['ancy'], cx=w['cx'], cy=w['cy'], gx=w['gx'], gy=w['gy'], crx=crx,
                                        cry=cry, sig=s, cv=w.get('cv', False) or tj != ti))
                    continue
                R = rint(np.where(keep, kt, 0.)) if nopole is None else rint(np.where(keep, kt, 0.), nopole=nopole)
                if self.guards:
                    # G1: travelling incident (real kt, |kt| < k_i): reflected power <= incident power
                    kr = np.real(np.asarray(k, complex)); ktr = kt.real
                    trav = keep & (np.abs(kt.imag) == 0) & (np.abs(ktr) < kr[ti]*(1-1e-9))
                    if trav.any():
                        kxi = np.sqrt(np.maximum(kr[ti]**2-ktr**2, 0.))
                        tot = sum(np.abs(R[:, tj, ti])**2*np.sqrt(np.maximum(kr[tj]**2-ktr**2, 0.)) for tj in range(3))
                        # relative to the incident flux, floored at 1 % of k_i (grazing incidence: the flux -> 0, R -> -1 is
                        # ill-conditioned and the excess, not the ratio, is what matters)
                        pr = np.where(trav, 1+(tot-kxi)/np.where(trav, np.maximum(kxi, 1e-2*k[ti]), 1.), 0.)
                        self.stats['g1_max'] = max(self.stats['g1_max'], float(pr.max()))
                        if (pr > 1+G1_TOL).any():
                            q = np.flatnonzero(pr > 1+G1_TOL)[0]
                            raise WallGuardError(f'G1 power {pr[q]:.6g} on {pathinfo} step {step} wave {ti} kt {kt[q]:.6g} alpha {alpha[q]:.6g} '
                                                 f'|R[:, {ti}]| {np.round(np.abs(R[q, :, ti]), 5).tolist()} k {np.round(kr, 3).tolist()}')
                for tj in range(3):
                    rj = np.where(keep, R[:, tj, ti], 0.)
                    if not np.any(rj != 0): continue
                    knj = np.sqrt(k[tj]**2-kt**2+0j); ang = np.angle(knj)
                    knj = np.where((ang > -3*np.pi/4) & (ang < np.pi/4), knj, -knj)      # incident-like branch (see base)
                    dx = (-knj*np.cos(psi)-kt*np.sin(psi))/k[tj]; dy = (-knj*np.sin(psi)+kt*np.cos(psi))/k[tj]
                    ok = rj != 0
                    # anchors and gains (G2). Normal component: anchored here; if it was evanescent before and after, its
                    # gain carries on (gain x decay to here x |R|); if it becomes evanescent here, it starts with gain 1
                    # (created: a near field of this edge). Tangential component: same anchor, gain x |R| while evanescent.
                    ar = np.abs(rj); knew = knj
                    evn_new = np.abs(knew.imag) > 1e-9*k[tj]
                    ancx = np.where(choose_x, True, w['ancx']); ancy = np.where(choose_x, w['ancy'], True)
                    cx = np.where(choose_x, Xs, w['cx']); cy = np.where(choose_x, w['cy'], Xs)
                    if self.guards:
                        dn = np.exp(np.clip((-1j*np.where(choose_x, kxw, kyw)*(Xs-np.where(choose_x, w['cx'], w['cy']))).real, -700, 700))
                    else:
                        dn = 1.
                    gnx = np.where(w['crx'] & evx & evn_new, w['gx']*dn*ar, 1.); gny = np.where(w['cry'] & evy & evn_new, w['gy']*dn*ar, 1.)
                    gx = np.where(choose_x, gnx, np.where(evx & w['crx'], w['gx']*ar, 1.)); gy = np.where(choose_x, np.where(evy & w['cry'], w['gy']*ar, 1.), gny)
                    conv = tj != ti        # a converted wave's evanescence is new (its own decay), not the incident's mirror image
                    crx = np.where(choose_x, evn_new & (w['crx'] | ~evx | conv), w['crx']); cry = np.where(choose_x, w['cry'], evn_new & (w['cry'] | ~evy | conv))
                    new.append(dict(amp=w['amp']*rj, ti=tj, beta=np.where(ok, -1j*np.log(np.where(ok, dx+1j*dy, 1.)), 0.),
                                    ph=np.where(ok, w['ph']-(kn+knj)*X, 0.), ix=w['ix']+choose_x, iy=w['iy']+(~choose_x), pos=pos,
                                    ancx=ancx, ancy=ancy, cx=cx, cy=cy, gx=gx, gy=gy, crx=crx, cry=cry,
                                    sig=w['sig']*10+np.where(choose_x, 1, 4)+tj))       # history digits: 1-3 x-edge, 4-6 y-edge, new type
            waves = new
        if orders_only:
            if getattr(self, '_sig_additive', False):
                # (amendment 3) batch-independent: a sum over the live chains of a mixed hash of their history; chains
                # that are dead at an angle add nothing, whatever other angles are in the same call
                for w in waves:
                    if getattr(self, '_sig_conv_only', False) and not w.get('cv', False): continue     # converting chains only
                    x = w['sig'].astype(np.uint64)*np.uint64(0x9E3779B97F4A7C15); x ^= x >> np.uint64(29)
                    sig_all = sig_all+np.where(w['amp'] != 0, x, np.uint64(0)).astype(np.int64)
                return sig_all
            for w in waves: sig_all = sig_all*1000003+np.where(w['amp'] != 0, w['sig'], 0)
            return sig_all
        out = []
        for w in waves:
            if self.guards:
                # G2 at the receiver for the components still evanescent (decay from the anchor to the receiver point)
                d = np.stack([np.cos(w['beta']), np.sin(w['beta'])], 1); kk = k[w['ti']]
                src_total = getattr(self, '_g2_source_total', False)
                if src_total:
                    # (amendment 3) a component still anchored at the source (the source's own complex-angle spectrum, e.g.
                    # the tangential component on the legs of a one-axis path) is checked through the total propagation
                    # factor source -> receiver, |exp(i (ph + tr))| <= 1 + G2_TOL, not axis by axis: along a tangential
                    # offset it may grow while the normal component decays (exact Weyl representation)
                    tr = -kk*(d[:, 0]*self.shift[0]+d[:, 1]*self.shift[1]); tot = np.exp(np.clip(-(w['ph']+tr).imag, -700, 700))
                    sa = (((np.abs(kk*d[:, 0].imag) > 1e-9*kk) & ~w['ancx']) | ((np.abs(kk*d[:, 1].imag) > 1e-9*kk) & ~w['ancy'])) & (w['amp'] != 0)
                    if sa.any():
                        self.stats['g2_total_max'] = max(self.stats.get('g2_total_max', 0.), float(tot[sa].max()))
                        if (tot[sa] > 1+G2_TOL).any():
                            q = np.flatnonzero(sa & (tot > 1+G2_TOL))[0]
                            raise WallGuardError(f'G2 total growth {tot[q]:.6g} at the receiver on {pathinfo} wave {w["ti"]} alpha {alpha[q]:.6g}')
                for ku, cu, gu, rr, anc in ((kk*d[:, 0], w['cx'], np.where(w['crx'], w['gx'], 1.), self.shift[0], w['ancx']),
                                            (kk*d[:, 1], w['cy'], np.where(w['cry'], w['gy'], 1.), self.shift[1], w['ancy'])):
                    ev = (np.abs(ku.imag) > 1e-9*kk) & (w['amp'] != 0)
                    if src_total: ev &= anc
                    if not ev.any(): continue
                    dec = np.exp(np.clip((-1j*ku*(rr-cu)).real, -700, 700))
                    self.stats['gain_max'] = max(self.stats.get('gain_max', 0.), float((gu*dec)[ev].max()))
                    g = dec; self.stats['g2_max'] = max(self.stats['g2_max'], float(g[ev].max()))
                    if (g[ev] > 1+G2_TOL).any():
                        q = np.flatnonzero(ev & (g > 1+G2_TOL))[0]
                        raise WallGuardError(f'G2 growth {g[q]:.4g} at the receiver on {pathinfo} wave {w["ti"]} alpha {alpha[q]:.6g}')
            out.append((w['amp'], w['ti'], w['beta'], w['ph']))
            if getattr(self, 'debug', False): self.last_hist.append(w['sig'])
        return out

    def apply(self, b, k, rint, Nw, **kw):
        self.kall = [float(x) for x in k]
        return super().apply(b, k, rint, Nw, **kw)
