"""Wall correction for the DSM assembly (stage 4d; NEW research module).

Outgoing waves b (parts, n, family, wave) leaving a recess (source s) reflect at the straight free edges of a rectangular
plate and arrive as regular waves at a recess (receiver r; r = s for the self term): a_wall = M b. M is built path by path:
  * paths are the image-lattice images of the source; each image is one pair (x-word, y-word) of edges hit along each axis;
    the interleaving of the two words is decided per plane wave by its ray from the source (corners as products of edge
    reflections; corner diffraction is not modelled);
  * the outgoing order-n wave of type i is written as plane waves (Sommerfeld / Weyl):
        Phi = sigma H_n(k r) t(n theta) = (1/pi) int_C sigma i^n t(n alpha) exp(-i k d(alpha).x) d alpha,
    C the half-space contour of the first edge (one-axis paths) or the quadrant contour between the first x and y edges
    (corner paths), both with their evanescent legs;
  * each plane wave is reflected exactly at every edge with the free-edge matrix R(kt) (traxis.dsm_edge: S0 <-> SH0
    conversion, A0 decoupled; real kt tabulated, imaginary kt tabulated, other complex kt evaluated directly);
  * the edge-wave poles of R (flexural and extensional edge waves) are passed on the causal side by shifting the legs of
    one-axis paths; corner paths keep vertical legs with the poles subtracted (edge waves are not modelled in corner paths);
  * the final plane waves are translated to the receiver and expanded there with Jacobi-Anger.
Scalar potential <-> basis map (dsm_method conventions): Lamb c: cos, s: sin; SH c (n >= 1): sin, SH s: -cos, SH n = 0: 1.
Checked exactly against image solutions with R = identity (all paths, corners included: tests in docs/research-results).
"""
import math

import numpy as np

SH = 2                     # wave index of SH0 in dsm_method.LAB = [S0, A0, SH0]


def _trig(fam, i, n, ang):
    """sigma * t(n ang) of the scalar potential of basis (n, fam, i) (fam 0 = c, 1 = s)."""
    if i != SH: return np.cos(n*ang) if fam == 0 else np.sin(n*ang)
    if n == 0: return np.ones_like(ang) if fam == 0 else np.zeros_like(ang)
    return np.sin(n*ang) if fam == 0 else -np.cos(n*ang)


def edges_of(cx, cy, Lx, Ly):
    """The 4 edges relative to the recess at the origin: id -> (normal angle psi, distance X)."""
    return {'R': (0., Lx-cx), 'T': (math.pi/2, Ly-cy), 'L': (math.pi, cx), 'B': (-math.pi/2, cy)}


def sequences(src, rec, Lx, Ly, Dmax):
    """Image-lattice paths of the source with |image - receiver| <= Dmax: list of (D, x-word, y-word, gap), the edges of each
    axis in hit order (an x-word alternates R / L, a y-word T / B). gap: for a one-axis path the angle between the stationary
    ray and the legs of its contour (pi / 2 - angle from the edge normal); None for corner paths."""
    (cx, cy), (rx, ry) = src, rec; out = []
    jx = int(Dmax/(2*Lx))+2; jy = int(Dmax/(2*Ly))+2
    xs = [(2*j*Lx+cx) for j in range(-jx, jx+1)]+[(2*j*Lx-cx) for j in range(-jx, jx+1)]
    ys = [(2*j*Ly+cy) for j in range(-jy, jy+1)]+[(2*j*Ly-cy) for j in range(-jy, jy+1)]
    def word(c, X, L, lo, hi):
        cr = [(abs(m*L-c), lo if m % 2 == 0 else hi) for m in range(int(math.floor(min(c, X)/L))-1, int(math.ceil(max(c, X)/L))+2)
              if min(c, X) < m*L < max(c, X)]
        # crossings counted from the receiver towards the source image are the physical hits in reverse order
        return [e for _, e in sorted(cr)][::-1]
    for X in xs:
        for Y in ys:
            D = math.hypot(X-rx, Y-ry)
            if D > Dmax: continue
            xw, yw = word(rx, X, Lx, 'L', 'R'), word(ry, Y, Ly, 'B', 'T')
            if not xw and not yw: continue
            gap = None
            if not yw: gap = math.atan2(abs(X-rx), abs(Y-ry))
            elif not xw: gap = math.atan2(abs(Y-ry), abs(X-rx))
            out.append((D, xw, yw, gap))
    out.sort(key=lambda x: x[0]); return out


class WallPaths:
    """Wall term between two recess positions (src -> rec; the same point for the self term), one plate. Per bin:
    apply(b, k, rint, Nw) with rint a dsm_edge.RBin of the bin."""

    def __init__(self, src, rec, Lx, Ly, Dmax, nout):
        self.src, self.rec = np.asarray(src, float), np.asarray(rec, float)
        self.E = edges_of(src[0], src[1], Lx, Ly); self.paths = sequences(src, rec, Lx, Ly, Dmax); self.nout = nout
        self.shift = self.rec-self.src; self.xmin = min(src[0], src[1], Lx-src[0], Ly-src[1]); self.kall = None

    def contour(self, xw, yw, k, nalpha_per, D, nmin, delta=None, xmin=.1, gap=None):
        """Initial plane-wave angles and weights (incl. 1/pi): half-space contour of the first edge for a one-axis path, quadrant
        contour [a, b] between the first x and first y edge for a mixed path. Real part [a + delta, b - delta]; legs
        a + delta - i eta and b - delta + i eta (weight i d eta): on a leg kt at the edge the leg decays towards gets
        Re(kt) Im(kt) > 0, i.e. the contour passes the edge-wave poles and branch points on the causal side (damping moves them to
        Re Im < 0). Leg nodes are universal per (bin, type): s = sinh(eta) on geometric Gauss panels up to 28 / (k xmin)."""
        # the shift is safe for one-axis paths (every stationary direction is the edge normal, far from the legs); a corner path
        # can have its stationary direction close to a leg (near-grazing on one axis): vertical legs there (delta 0), with the
        # edge-wave poles subtracted (RBin nopole: edge waves are not modelled in corner paths)
        if delta is None: delta = 0. if (xw and yw) else min(.2, gap/3 if gap is not None else .2)
        if xw and yw:
            px, _ = self.E[xw[0]]; py, _ = self.E[yw[0]]; d = (py-px+math.pi) % (2*math.pi)-math.pi
            a = px if d > 0 else py; b = a+math.pi/2
        else:
            psi, _ = self.E[(xw or yw)[0]]; a, b = psi-math.pi/2, psi+math.pi/2
        xg, wg = np.polynomial.legendre.leggauss(16)
        # branch points on the real segment (a reflected wave of some type grazing an edge: square-root behaviour of R and of
        # the reflected direction): split there and grade each piece with alpha = lo + (hi - lo)(3 s^2 - 2 s^3), which makes
        # sqrt endpoint behaviour smooth in s (without it the SH0 -> S0 conversion converges like h^1.5: Stage 4d notes)
        lo_, hi_ = a+delta, b-delta; bp = [lo_, hi_]
        if self.kall is not None:
            kk = self.kall; vals = set(kk)|{math.sqrt(x*x-y*y) for x in kk for y in kk if x > y}
            for v in vals:
                if v < k:
                    for c in (math.asin(v/k), math.acos(v/k)):
                        for ang in (c, -c, math.pi-c, c-math.pi):
                            for base in (0., math.pi/2, math.pi, -math.pi/2):
                                t = base+ang
                                t = t+2*math.pi*round((0.5*(lo_+hi_)-t)/(2*math.pi))
                                if lo_+1e-9 < t < hi_-1e-9: bp.append(t)
        bp = np.unique(np.round(np.array(bp), 12)); phi, wphi = [], []
        for p0, p1 in zip(bp[:-1], bp[1:]):
            npan = max(2, int(1.5*nalpha_per*k*D*(p1-p0)/math.pi/16)+1, int(nmin*(p1-p0)/(hi_-lo_)/16)+1)
            e = np.linspace(0., 1., npan+1); sv = (((e[:-1]+e[1:])/2)[:, None]+(np.diff(e)/2)[:, None]*xg[None, :]).ravel()
            ws = ((np.diff(e)/2)[:, None]*wg[None, :]).ravel()
            phi.append(p0+(p1-p0)*(3*sv**2-2*sv**3)); wphi.append((p1-p0)*6*sv*(1-sv)*ws)
        phi, wphi = np.concatenate(phi), np.concatenate(wphi)
        eta, weta = self.leg_nodes(k, xmin)
        alpha = np.r_[phi, a+delta-1j*eta, b-delta+1j*eta]
        return alpha, np.r_[wphi, 1j*weta, 1j*weta]/math.pi

    @staticmethod
    def leg_nodes(k, xmin, npan=10, ng=12):
        smax = 28./(k*xmin); xg, wg = np.polynomial.legendre.leggauss(ng)
        edges = np.r_[0., smax*2.**np.arange(-npan+1, 1)]
        sv = (((edges[:-1]+edges[1:])/2)[:, None]+(np.diff(edges)/2)[:, None]*xg[None, :]).ravel()
        ws = ((np.diff(edges)/2)[:, None]*wg[None, :]).ravel()
        return np.arcsinh(sv), ws/np.sqrt(1+sv*sv)

    def _propagate(self, xw, yw, k, rint, alpha, i, nopole=None):
        """Plane waves after both words for initial type i and initial angles alpha: list of (amplitude factor, final type,
        final angle (complex), phase (complex)). A wave approaches an edge if arg(kn) is in (-3 pi / 4, pi / 4) (propagating
        towards it, kn > 0, or decaying towards it, kn = -i kappa, continued to the deformed legs). Per plane wave the next edge
        is the next x or y edge of the words: the one hit first by the ray from the current point (both propagating towards),
        the propagating one (one evanescent towards), the only one approached; else the wave is dropped (another image)."""
        n = len(alpha); nx, ny = len(xw), len(yw)
        PX = np.array([self.E[e][0] for e in xw]+[0.]); XX = np.array([self.E[e][1] for e in xw]+[0.])
        PY = np.array([self.E[e][0] for e in yw]+[0.]); XY = np.array([self.E[e][1] for e in yw]+[0.])
        waves = [dict(amp=np.ones(n, complex), ti=i, beta=alpha.astype(complex), ph=np.zeros(n, complex), ix=np.zeros(n, int),
                      iy=np.zeros(n, int), pos=np.zeros((n, 2)))]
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
                if not keep.any(): continue
                psi = np.where(choose_x, psx, psy); X = np.where(choose_x, Xx_, Xy_); tt = np.where(choose_x, tx, ty)
                nu = np.stack([np.cos(psi), np.sin(psi)], 1)
                pos = np.where(np.isfinite(tt)[:, None], w['pos']+np.where(np.isfinite(tt), tt, 0.)[:, None]*d.real,
                               w['pos']+(X-(nu*w['pos']).sum(1))[:, None]*nu)
                kn = k[ti]*np.cos(beta-psi); kt = k[ti]*np.sin(beta-psi); sc = abs(kt)+1e-30
                kt = np.where(abs(kt.imag) <= 1e-9*sc, kt.real+0j, np.where(abs(kt.real) <= 1e-9*sc, 1j*kt.imag, kt))
                R = rint(np.where(keep, kt, 0.)) if nopole is None else rint(np.where(keep, kt, 0.), nopole=nopole)
                for tj in range(3):
                    rj = np.where(keep, R[:, tj, ti], 0.)
                    if not np.any(rj != 0): continue
                    knj = np.sqrt(k[tj]**2-kt**2+0j); ang = np.angle(knj)
                    knj = np.where((ang > -3*np.pi/4) & (ang < np.pi/4), knj, -knj)      # incident-like branch (see above)
                    dx = (-knj*np.cos(psi)-kt*np.sin(psi))/k[tj]; dy = (-knj*np.sin(psi)+kt*np.cos(psi))/k[tj]
                    ok = rj != 0
                    new.append(dict(amp=w['amp']*rj, ti=tj, beta=np.where(ok, -1j*np.log(np.where(ok, dx+1j*dy, 1.)), 0.),
                                    ph=np.where(ok, w['ph']-(kn+knj)*X, 0.), ix=w['ix']+choose_x, iy=w['iy']+(~choose_x), pos=pos))
            waves = new
        return [(w['amp'], w['ti'], w['beta'], w['ph']) for w in waves]

    def apply(self, b, k, rint, Nw, nalpha_per=2., nmin=128, paths=None, dmax_type=None, chunk=200000, path_weight=None, nweights=1):
        """a_wall (parts, nout+1, 2, 3) from the outgoing coefficients b (parts, >= nout+1, 2, 3) of one bin, summed over the
        paths (default all; dmax_type (3,) limits the image distance per initial type; path_weight(D, i) -> float scales a whole
        path per initial type, 0 skips it: the A0 time taper). Output orders above the per-wave k r
        limit Nw[j] are zeroed (evanescent plane waves have growing high-order coefficients; the field at the recess does not).
        Plane waves are accumulated per final type and expanded (Jacobi-Anger) in chunks with power tables of exp(i beta)."""
        parts = b.shape[0]; M = self.nout+1; P = nweights; out = np.zeros((P*parts, M, 2, 3), complex); self.kall = [float(x) for x in k]
        ns = np.arange(M); eps = np.where(ns == 0, 1., 2.); mi = (-1j)**ns
        acc = {0: [], 1: [], 2: []}; nacc = [0]

        def powers(E):                       # (M, N): E^m, m = 0 .. M-1
            V = np.empty((M, len(E)), complex); V[0] = 1.
            for m in range(1, M): V[m] = V[m-1]*E
            return V

        def flush():
            for tj in range(3):
                if not acc[tj]: continue
                A = np.concatenate([x[0] for x in acc[tj]], 1); E = np.concatenate([x[1] for x in acc[tj]])
                P = A@powers(E).T; Q = A@powers(1/E).T                  # sum A e^{i m beta}, sum A e^{-i m beta}
                c, s_ = (P+Q)/2, (P-Q)/2j; f = (eps*mi)[None, :]
                if tj != SH:
                    out[:, :, 0, tj] += f*c; out[:, :, 1, tj] += f*s_
                else:
                    v = f*s_; v[:, 0] = (f*c)[:, 0]; out[:, :, 0, tj] += v
                    v = -(f*c); v[:, 0] = 0.; out[:, :, 1, tj] += v
                acc[tj] = []
            nacc[0] = 0

        for D, xw, yw, gap in (self.paths if paths is None else paths):
            for i in range(3):
                if dmax_type is not None and D > dmax_type[i]: continue
                pw = np.ones(P) if path_weight is None else np.broadcast_to(np.asarray(path_weight(D, i), float), (P,))
                if not pw.any(): continue
                bi = b[:, :M, :, i]
                if not np.any(bi): continue
                alpha, wq = self.contour(xw, yw, k[i], nalpha_per, D, nmin, gap=gap)
                E0 = np.exp(1j*alpha); V = powers(E0); W = powers(1/E0)
                cos_, sin_ = (V+W)/2, (V-W)/2j
                if i != SH: S = bi[:, :, 0]@(cos_*(1j**ns)[:, None])+bi[:, :, 1]@(sin_*(1j**ns)[:, None])
                else:
                    tc = sin_.copy(); tc[0] = 1.; ts = -cos_; ts[0] = 0.
                    S = bi[:, :, 0]@(tc*(1j**ns)[:, None])+bi[:, :, 1]@(ts*(1j**ns)[:, None])
                S = ((pw[:, None, None]*S[None])*wq[None, None, :]).reshape(P*parts, -1)    # weight sets stacked: rows p*parts + j
                nop = None
                if xw and yw: nop = np.zeros(len(alpha), bool); nop[abs(alpha.imag) > 0] = True
                for amp, tj, beta, ph in self._propagate(xw, yw, k, rint, alpha, i, nop):
                    m = amp != 0
                    if not m.any(): continue
                    bm = beta[m]; tr = -k[tj]*(np.cos(bm)*self.shift[0]+np.sin(bm)*self.shift[1])      # source -> receiver
                    acc[tj].append((S[:, m]*(amp[m]*np.exp(1j*(ph[m]+tr)))[None, :], np.exp(1j*bm))); nacc[0] += int(m.sum())
                    if nacc[0] > chunk: flush()
        flush()
        for tj in range(3): out[:, Nw[tj]+1:, :, tj] = 0.
        return out


# ------------------------------------------------------------------------------------------------ direct translation
def _to_exp(i, N):
    """(2N+1, N+1, 2) map: exponential coefficients e_nu (nu = -N..N) of Z_nu e^{i nu theta} from the (n, family) basis
    coefficients of wave i (Lamb: c cos, s sin; SH: c sin, s -cos, n = 0: c 1), using Z_{-n} = (-1)^n Z_n."""
    E = np.zeros((2*N+1, N+1, 2), complex); E[N, 0, 0] = 1.
    for n in range(1, N+1):
        sg = (-1)**n
        if i != SH:
            E[N+n, n, 0] = .5; E[N-n, n, 0] = .5*sg; E[N+n, n, 1] = 1/(2j); E[N-n, n, 1] = -sg/(2j)
        else:
            E[N+n, n, 0] = 1/(2j); E[N-n, n, 0] = -sg/(2j); E[N+n, n, 1] = -.5; E[N-n, n, 1] = -.5*sg
    return E


def _from_exp(i, N):
    """(N+1, 2, 2N+1) map: (m, family) basis coefficients of a regular field sum_mu a_mu J_mu e^{i mu theta}."""
    F = np.zeros((N+1, 2, 2*N+1), complex); F[0, 0, N] = 1.
    for m in range(1, N+1):
        sg = (-1)**m
        if i != SH:
            F[m, 0, N+m] = 1.; F[m, 0, N-m] = sg; F[m, 1, N+m] = 1j; F[m, 1, N-m] = -1j*sg
        else:
            F[m, 0, N+m] = 1j; F[m, 0, N-m] = -1j*sg; F[m, 1, N+m] = -1.; F[m, 1, N-m] = -sg
    return F


def direct_translation(src, rec, k, N):
    """Free-space translation (no edges) of outgoing waves at src to regular waves at rec (|rec - src| > the regular-
    expansion radius): (3, N+1, 2, N+1, 2) per wave, out[i][m, fm, n, fn]. Graf: H_nu(k|d + r|) e^{i nu arg(d + r)} =
    sum_mu H_{nu - mu}(k|d|) e^{i (nu - mu) arg d} J_mu(k|r|) e^{i mu arg r}, d = rec - src."""
    from scipy.special import hankel2
    d = np.asarray(rec, float)-np.asarray(src, float); rho = math.hypot(*d); ph = math.atan2(d[1], d[0])
    nu = np.arange(-N, N+1); out = np.zeros((3, N+1, 2, N+1, 2), complex)
    for i in range(3):
        q = nu[None, :]-nu[:, None]                                    # (mu, nu): nu - mu
        G = hankel2(q, k[i]*rho)*np.exp(1j*q*ph)
        out[i] = np.einsum('mfa,ab,bnc->mfnc', _from_exp(i, N), G, _to_exp(i, N))
    return out
