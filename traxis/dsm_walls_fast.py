"""Fast wall operator (registration of 2026-12-23, Part B; NEW research module, the reference modules are unchanged).

Same physics as the frozen wall term (dsm_walls2 straight edges, dsm_walls3 type-keeping corners, dsm_pencil converting
corners) with the repeated work removed:

  straight edges (N2)   kt is conserved on x-only / y-only paths, so every path that starts at one edge is a power of one
                        3 x 3 reflection on one contour; all wave-type sequences are summed at once.
  type-keeping corners  image solution (Graf) x product of edge coefficients at the ray, vectorised over paths (N3).
  converting corners    |ky| is conserved at x-edges and |kx| at y-edges, so a chain (edge order + wave types) has a closed-form
                        phase; with K the wave numbers kx, ky magnitudes on each leg, theta = - sum K_leg L_leg. The modal
                        pencil value (stationary points for every order pair, order-switch end terms) follows the formulas of
                        dsm_pencil.pencil_exp, evaluated for all chains together (N4). Late chains are dropped (N5).
  frequency fill (N8)   a chain's matrix with its travel phase removed is smooth in frequency: it is computed on a coarse grid
                        and interpolated (cubic), then the phases are put back at every bin.

Wave types 0 S0, 1 A0, 2 SH0; lengths in m, k in rad/m. Edge reflection tables: see EdgeTable.
"""
import math

import numpy as np
from scipy.special import fresnel, hankel2

from traxis import dsm_walls as dw, dsm_walls3 as dw3

VERSION = 'walls-fast-1'
NTAB = 2048                      # nodes per segment of the resampled real-axis reflection table
INP = ((0, 0), (2, 0), (0, 2), (2, 2))          # in-plane entries (reflected, incident)


# ------------------------------------------------------------------------------------------------------------ edge data
class EdgeTable:
    """Edge reflection of one frequency, resampled for direct lookup. real: in-plane entries on [0, k_S0], [k_S0, k_SH0] and
    R_11 on [0, k_S0], [k_S0, k_SH0], [k_SH0, k_A0], uniform in arccos(1 - 2 x) of each segment; legs: R on the fixed complex
    legs kt = k_i cos(delta - i eta) of the straight-edge contour (position-independent)."""

    def __init__(self, k, plane, flex, leg_in, leg_a0):
        self.k = np.asarray(k, float); self.plane, self.flex, self.leg_in, self.leg_a0 = plane, flex, leg_in, leg_a0
        kS, kA, kH = self.k; self.bp = np.array([0., kS, kH]); self.bf = np.array([0., kS, kH, kA])

    @staticmethod
    def _look(tab, br, kt):
        s = np.clip(np.searchsorted(br, kt, side='right')-1, 0, len(br)-2); lo = br[s]; x = np.clip((kt-lo)/(br[s+1]-lo), 0., 1.)
        u = np.arccos(1-2*x)*((NTAB-1)/math.pi); j = np.minimum(u.astype(np.int64), NTAB-2); w = u-j; p = s*NTAB+j
        return p, w

    def inplane(self, kt):
        """(4, ...) entries INP at |kt| <= k_SH0."""
        p, w = self._look(self.plane, self.bp, kt); return self.plane[:, p]*(1-w)+self.plane[:, p+1]*w

    def pair(self, e, kt):
        """Entry e (index array into INP) at kt, elementwise."""
        p, w = self._look(self.plane, self.bp, kt); f = self.plane.ravel(); q = e*self.plane.shape[1]+p; return f[q]*(1-w)+f[q+1]*w

    def a0(self, kt):
        p, w = self._look(self.flex, self.bf, kt); return self.flex[p]*(1-w)+self.flex[p+1]*w


def leg_nodes(k): return dw.WallPaths.leg_nodes(k, .1)


DELTA = .2                       # leg offset of the one-axis contour (dsm_walls.contour, self term)


def build_edge_table(rb, k):
    """EdgeTable from a reference RBin2 (zones off): resampled real axis and directly solved legs."""
    k = np.asarray(k, float); kS, kA, kH = k; u = np.linspace(0, math.pi, NTAB); x = (1-np.cos(u))/2; e = 1e-9
    seg = lambda a, b: a+(b-a)*np.clip(x, e, 1-e)
    Rp = np.concatenate([rb.real(seg(a, b), incident_evanescent=True) for a, b in ((0., kS), (kS, kH))])
    Rf = np.concatenate([rb.real(seg(a, b), incident_evanescent=True)[:, 1, 1] for a, b in ((0., kS), (kS, kH), (kH, kA))])
    leg = []
    for i in range(3):
        eta, _ = leg_nodes(k[i]); leg.append(rb(k[i]*np.cos(DELTA-1j*eta)))
    return EdgeTable(k, np.stack([Rp[:, a, b] for a, b in INP]), Rf, np.stack([[leg[i][:, a, b] for a, b in INP] for i in (0, 2)]), leg[1][:, 1, 1])


# ------------------------------------------------------------------------------------------------------------ bases
def to_exp(b, i, N):
    """(C, N+1, 2) basis coefficients of type i -> exponential coefficients (C, 2N+1)."""
    return np.einsum('anc,jnc->ja', dw._to_exp(i, N), b)


def from_exp(e, i, N):
    return np.einsum('mfa,ja->jmf', dw._from_exp(i, N), e)


def powers(E, N):
    """E^(-N..N), (2N+1, P)."""
    V = np.empty((2*N+1, len(E)), complex); V[N] = 1.; I = 1/E
    for m in range(1, N+1): V[N+m] = V[N+m-1]*E; V[N-m] = V[N-m+1]*I
    return V


# ------------------------------------------------------------------------------------------------------------ straight edges (N2)
class Straight:
    """x-only and y-only paths src -> rec, type weights weight(D, i)."""

    def __init__(self, src, rec, Lx, Ly, Dmax):
        self.E = dw.edges_of(src[0], src[1], Lx, Ly); self.s = np.asarray(rec, float)-np.asarray(src, float); self.Dmax = Dmax
        self.W = {'L': Lx, 'R': Lx, 'B': Ly, 'T': Ly}; self.words = {}
        for e, (psi, X) in self.E.items():
            n = np.array([math.cos(psi), math.sin(psi)]); t = np.array([-n[1], n[0]]); sn, st = float(self.s@n), float(self.s@t); L = []
            for m in range(1, 60):
                dn = X+(m-1)*self.W[e]+((X-sn) if m % 2 else (self.W[e]-X+sn)); D = math.hypot(dn, st)
                if D > Dmax: break
                if abs(st) > 1e-12 and math.atan2(abs(dn), abs(st)) < 3*DELTA: raise ValueError('straight path too oblique for the fixed contour')
                L.append((m, D, dn))
            self.words[e] = (psi, X, sn, st, L)

    def contour(self, i, k, D):
        """Universal nodes phi (angle from the edge normal) and weights (incl. 1 / pi) for type i; real part then the two legs."""
        w = dw.WallPaths.__new__(dw.WallPaths); w.E = {'R': (0., 1.)}; w.kall = [float(x) for x in k]
        al, wq = dw.WallPaths.contour(w, ('R',), (), k[i], 2., D, 128, delta=DELTA); return al, wq

    def apply(self, b, k, tab, weight, N, Dmax_type):
        """b (C, N+1, 2, 3) -> a (C, N+1, 2, 3)."""
        C = b.shape[0]; acc = {j: np.zeros((C, 2*N+1), complex) for j in range(3)}; nu = np.arange(-N, N+1); mi = (-1j)**nu
        for i in range(3):
            if not np.any(b[:, :, :, i]): continue
            phi, wq = self.contour(i, k, Dmax_type[i]); kt = k[i]*np.sin(phi); nr = int((phi.imag == 0).sum()); nl = (len(phi)-nr)//2; ktr = np.abs(kt[:nr].real)
            sg = np.where(kt.real >= 0, 1., -1.); types = (1,) if i == 1 else (0, 2)
            if i == 1:
                r = tab.a0(ktr); R = {(1, 1): np.r_[r, tab.leg_a0, tab.leg_a0]}
            else:
                r = tab.inplane(ktr); lg = tab.leg_in[0 if i == 0 else 1]
                R = {q: np.r_[r[e], lg[e], lg[e]]*(1. if q[0] == q[1] else sg) for e, q in enumerate(INP)}
            kn = {}
            for j in types:
                z = np.sqrt(k[j]**2-kt**2+0j); an = np.angle(z); kn[j] = np.where((an > -3*np.pi/4) & (an < np.pi/4), z, -z)
            kn[i] = k[i]*np.cos(phi); S0 = to_exp(b[:, :, :, i], i, N)*(1j**nu); PW = powers(np.exp(1j*phi), N)
            E = {j: powers((kn[j]+1j*kt)/k[j], N) for j in types}                   # e^{i m beta} of a wave going along +n (even words)
            for e, (psi, X, sn, st, L) in self.words.items():
                S = ((S0*np.exp(1j*nu*psi))@PW)*wq; v = {j: None for j in types}; amp = {(j, p): 0. for j in types for p in (0, 1)}
                cross = {j: np.exp(-1j*kn[j]*self.W[e]) for j in types} if len(L) > 1 else None; s = 1.
                for m, D, dn in L:
                    if m == 1:
                        p0 = np.exp(-1j*kn[i]*X); v = {j: R[(j, i)]*p0 for j in types}
                    else:                                    # at the opposite edge the tangential sign flips: conversions change sign
                        s = -s; u = {j: v[j]*cross[j] for j in types}; v = {j: sum(R[(j, q)]*(1. if j == q else s)*u[q] for q in types) for j in types}
                    g = weight(D, i)
                    if g == 0: continue
                    out = X-sn if m % 2 else self.W[e]-X+sn
                    for j in types: amp[(j, m % 2)] = amp[(j, m % 2)]+g*v[j]*np.exp(-1j*kn[j]*out)
                tr = np.exp(-1j*kt*st) if st != 0 else 1.; rot = np.exp(-1j*nu*psi)*mi
                for j in types:
                    Q = np.concatenate([S*(amp[(j, 0)]*tr) if np.ndim(amp[(j, 0)]) else np.zeros_like(S), S*(amp[(j, 1)]*tr)])@E[j][::-1].T
                    # sum A e^{-i m beta}: even words beta = psi + b, odd words e^{i beta} = -e^{i psi} e^{-i b}
                    acc[j] += (Q[:C]+Q[C:, ::-1]*((-1.)**nu))*rot
        a = np.zeros_like(b)
        for j in range(3): a[:, :, :, j] = from_exp(acc[j], j, N)
        return a


# ------------------------------------------------------------------------------------------------------------ type-keeping corners (N3)
class Corners:
    """Corner paths src -> rec as images: distances, directions, parities."""

    def __init__(self, src, rec, Lx, Ly, Dmax):
        self.E = dw.edges_of(src[0], src[1], Lx, Ly); s = np.asarray(rec, float)-np.asarray(src, float); self.s = s
        self.paths = [p for p in dw.sequences(src, rec, Lx, Ly, Dmax) if p[1] and p[2]]; G = []
        for D, xw, yw, gap in self.paths:
            A, c, Q = dw3.image_map(self.E, xw, yw); q = Q(s); si = -A.T@c; d = s-si
            G.append((D, len(xw), len(yw), abs(q[0])/D, abs(q[1])/D, np.linalg.det(A) > 0, math.atan2(A[1, 0], A[0, 0]), math.hypot(*d), math.atan2(d[1], d[0])))
        self.g = np.array(G, float)

    def apply(self, b, k, tab, weight, N):
        out = np.zeros_like(b)
        if not len(self.g): return out
        D, nx, ny, ux, uy, det, phA, rho, ph = self.g.T; nu = np.arange(-N, N+1); q = np.arange(0, 2*N+1); sq = (-1.)**q
        idx = nu[None, :]-nu[:, None]+2*N
        for i in range(3):
            g = np.array([weight(x, i) for x in D]); on = g != 0
            if not on.any() or not np.any(b[:, :, :, i]): continue
            R = (lambda kt: tab.a0(kt)) if i == 1 else (lambda kt, e=(0 if i == 0 else 3): tab.pair(np.full(kt.shape, e), kt))
            amp = g[on]*R(k[i]*uy[on])**nx[on]*R(k[i]*ux[on])**ny[on]
            H = hankel2(q[None, :], k[i]*rho[on][:, None]); H = np.concatenate([(H*sq)[:, :0:-1], H], 1)*np.exp(1j*np.arange(-2*N, 2*N+1)[None, :]*ph[on][:, None])
            e = to_exp(b[:, :, :, i], i, N); r = np.exp(1j*nu[None, :]*phA[on][:, None]); dp = det[on] > 0
            Em = np.where(dp[:, None, None], e[None]*r[:, None, :], (e[None]*(r*(-1.)**nu)[:, None, :])[:, :, ::-1])     # (P, C, nu)
            a = np.einsum('p,pmn,pcn->cm', amp, H[:, idx], Em, optimize=True); out[:, :, :, i] = from_exp(a, i, N)
        return out


# ------------------------------------------------------------------------------------------------------------ converting corners (N4, N5)
class Chains:
    """All converting chains of the corner paths, grouped by the number of reflections n. Per group (arrays over chains):
    X (n) True for a reflection at an x-edge; T (n+1) wave types; SG (n) sign of the conversion entry (sign of kt in edge
    coordinates); LL (n+1.. ) lengths: L0x, L0y and, per reflection, the next leg along the reflected axis; e0, ef orientation
    signs of the start / end angles; sx, sy start quadrant; fx, fy end quadrant."""

    def __init__(self, corners, Lx, Ly, kref, tau_max, vg=(5350., 3120.), types0=(0, 2), D_s=2.2):
        E, s = corners.E, corners.s; G = {}
        for pi, (D, xw, yw, gap) in enumerate(corners.paths):
            if D > D_s: continue
            nx, ny = len(xw), len(yw); n = nx+ny; sx = 1. if xw[0] == 'R' else -1.; sy = 1. if yw[0] == 'T' else -1.
            legx = [E[xw[0]][1]]+[Lx]*(nx-1); legy = [E[yw[0]][1]]+[Ly]*(ny-1)
            endx = E[xw[-1]][1]-(1. if xw[-1] == 'R' else -1.)*s[0]; endy = E[yw[-1]][1]-(1. if yw[-1] == 'T' else -1.)*s[1]
            LXn = legx[1:]+[endx]; LYn = legy[1:]+[endy]
            for m in range(1 << n):
                if bin(m).count('1') != nx: continue
                X = [(m >> h) & 1 for h in range(n)]; ix = iy = 0; LN, SG, RX, RY = [], [], [], []
                for x in X:
                    cx, cy = sx*(-1)**ix, sy*(-1)**iy
                    if x: SG.append(cy*(1. if xw[ix] == 'R' else -1.)); LN.append(LXn[ix]); ix += 1
                    else: SG.append(cx*(-1. if yw[iy] == 'T' else 1.)); LN.append(LYn[iy]); iy += 1
                    RX.append(ix < nx); RY.append(iy < ny)                       # another x / y reflection still to come
                fx, fy = sx*(-1)**nx, sy*(-1)**ny
                for i in types0:
                    for c in range(1, 1 << n):                                   # wave types after each reflection; c = 0 pattern below
                        T = [i]+[2 if (c >> h) & 1 else 0 for h in range(n)]
                        if all(t == i for t in T): continue
                        G.setdefault(n, []).append((pi, X, T, SG, LN, RX, RY, legx[0], legy[0], sx, sy, fx, fy, D))
                    if i == 2: G[n].append((pi, X, [2]+[0]*n, SG, LN, RX, RY, legx[0], legy[0], sx, sy, fx, fy, D))
        self.groups = {}
        for n, L in G.items():
            c = list(zip(*L)); g = dict(n=n, path=np.array(c[0]), X=np.array(c[1], bool), T=np.array(c[2]), SG=np.array(c[3]), LN=np.array(c[4]),
                                        RX=np.array(c[5], bool), RY=np.array(c[6], bool), Lx0=np.array(c[7]), Ly0=np.array(c[8]), sx=np.array(c[9]), sy=np.array(c[10]),
                                        fx=np.array(c[11]), fy=np.array(c[12]), D=np.array(c[13]))
            g['E'] = np.array([[INP.index((T[h+1], T[h])) for h in range(n)] for T in c[2]]); keep = np.zeros(len(g['D']), bool)
            slow = np.array([1/vg[0], 0., 1/vg[1]]); L2 = np.zeros((len(keep), 2)); has = np.zeros(len(keep), bool)
            for kr in kref:                                       # union over the range of k_SH0 / k_S0
                for z in np.array_split(np.arange(len(keep)), max(1, len(keep)//4000)):
                    gz = _sub(g, z); iv = intervals(gz, kr); ok = iv['ok']
                    if not ok.any(): continue
                    q = np.flatnonzero(ok); st, len2 = ray_lengths(_sub(gz, q), kr, iv['a'][q], iv['b'][q])
                    good = (len2@slow[[0, 2]] <= tau_max) if tau_max is not None else np.ones(len(q), bool)
                    keep[z[q[good]]] = True; L2[z[q]] = len2; has[z[q]] = True
            cls = np.array([p*(1 << (n+1))+sum((t == 2) << h for h, t in enumerate(T)) for p, T in zip(c[0], c[2])]); keep = has & np.isin(cls, cls[keep])   # whole classes
            g = _sub(g, np.flatnonzero(keep)); g['L2'] = L2[keep]; g['tau'] = g['L2']@slow[[0, 2]]
            if len(g['D']): self.groups[n] = g
        self.count = {n: len(g['D']) for n, g in self.groups.items()}


def _sub(g, z): return {k: (v[z] if isinstance(v, np.ndarray) else v) for k, v in g.items()}


def walk(g, k, a, deriv=0, check=False):
    """Propagate chains g (K) at local angles a (K, P) in (0, pi / 2). Returns dict(th, th1, th2, bt, b1, b2, ktn (list of |kt| at
    each reflection), ok, sw): th phase, b end angle in the end quadrant, derivatives by a; check: valid mask (edge order and
    real wave numbers) and whether an invalid point fails by the edge order."""
    kk = np.asarray(k, float); k0 = kk[g['T'][:, 0]][:, None]; kx, ky = k0*np.cos(a), k0*np.sin(a); L0, L1 = g['Lx0'][:, None], g['Ly0'][:, None]
    th = -(kx*L0+ky*L1); kts = []
    if deriv: x1, y1 = -ky, kx.copy(); th1 = -(x1*L0+y1*L1)
    if deriv > 1: x2, y2 = -kx.copy(), -ky.copy(); th2 = -(x2*L0+y2*L1)
    if check: ok = np.ones(kx.shape, bool); sw = np.zeros(kx.shape, bool); rx, ry = np.broadcast_to(L0, kx.shape).copy(), np.broadcast_to(L1, kx.shape).copy(); hasx = hasy = np.ones((len(L0), 1), bool)
    for h in range(g['n']):
        X = g['X'][:, h:h+1]; kn2 = (kk[g['T'][:, h+1]]**2)[:, None]; L = g['LN'][:, h:h+1]; kt = np.where(X, ky, kx); kts.append(kt)
        if check:
            both = hasx & hasy; c = rx*ky-ry*kx; bad = both & np.where(X, c > 0, c <= 0) & ok; sw |= bad; ok &= ~bad
            ry_, rx_ = ry-rx*ky/np.maximum(kx, 1e-300), rx-ry*kx/np.maximum(ky, 1e-300)
            hasx, hasy = g['RX'][:, h:h+1], g['RY'][:, h:h+1]
            rx, ry = np.where(X, L, rx_), np.where(X, ry_, L)
        d = kn2-kt*kt
        if check: ok &= d > 0
        kn = np.sqrt(np.maximum(d, 1e-30)); th = th-kn*L
        if deriv:
            t1 = np.where(X, y1, x1); n1 = -kt*t1/kn; th1 = th1-n1*L
            if deriv > 1:
                t2 = np.where(X, y2, x2); n2 = -(t1*t1+kt*t2+n1*n1)/kn; th2 = th2-n2*L; x2, y2 = np.where(X, n2, x2), np.where(X, y2, n2)
            x1, y1 = np.where(X, n1, x1), np.where(X, y1, n1)
        kx, ky = np.where(X, kn, kx), np.where(X, ky, kn)
    out = dict(th=th, b=np.arctan2(ky, kx), kts=kts); kf2 = (kk[g['T'][:, -1]]**2)[:, None]
    if deriv: out['th1'] = th1; out['b1'] = (kx*y1-ky*x1)/kf2
    if deriv > 1: out['th2'] = th2; out['b2'] = (kx*y2-ky*x2)/kf2
    if check: out['ok'], out['sw'] = ok, sw
    return out


def intervals(g, k, P=161, nbis=34):
    """Valid interval [a, b] of every chain (one run; the longest if several), and whether each end is an edge-order switch."""
    K = len(g['D']); e = 1e-7; u = np.linspace(0, 1, P); gr = e+(math.pi/2-2*e)*u; w = walk(g, k, np.broadcast_to(gr, (K, P)), check=True); ok = w['ok']
    # longest run of True per row
    z = np.zeros((K, 1), bool); d = np.diff(np.concatenate([z, ok, z], 1).astype(np.int8), axis=1); best = np.zeros(K, int); s0 = np.zeros(K, int)
    r, st = np.nonzero(d == 1); r2, en = np.nonzero(d == -1); ln = en-st
    for q in np.argsort(ln): best[r[q]] = ln[q]; s0[r[q]] = st[q]
    has = best > 0; e0 = np.maximum(s0+best-1, 0); A, B = gr[s0].copy(), gr[e0].copy(); swa = np.zeros(K, bool); swb = np.zeros(K, bool)
    for side in (0, 1):
        q = np.flatnonzero(has & ((s0 > 0) if side == 0 else (e0 < P-1)))
        if not len(q): continue
        gq = _sub(g, q); good = (A if side == 0 else B)[q].copy(); bad = gr[(s0[q]-1) if side == 0 else (e0[q]+1)].copy(); sw = np.zeros(len(q), bool)
        for _ in range(nbis):
            m = .5*(good+bad); w = walk(gq, k, m[:, None], check=True); o = w['ok'][:, 0]; good = np.where(o, m, good); bad = np.where(o, bad, m); sw = np.where(o, sw, w['sw'][:, 0])
        w = walk(gq, k, bad[:, None], check=True); sw = w['sw'][:, 0]
        if side == 0: A[q] = good; swa[q] = sw
        else: B[q] = good; swb[q] = sw
    return dict(ok=has & (B-A > 1e-9), a=A, b=B, swa=swa, swb=swb)


def live_ends(g, iv, eps=1e-6):
    """An edge-order switch counts as a truncation only if another edge order of the same path and wave types is live on
    the other side of the end (dsm_pencil.chains); a chain set must therefore hold all orders of a class."""
    c = np.zeros(len(g['D']), np.int64)
    for h in range(g['n']+1): c = c*2+(g['T'][:, h] == 2)
    c += g['path']*(1 << (g['n']+1)); o = np.argsort(c, kind='stable'); st = np.r_[0, np.flatnonzero(np.diff(c[o]))+1, len(o)]; sa, sb = iv['swa'].copy(), iv['swb'].copy()
    for u, v in zip(st[:-1], st[1:]):
        z = o[u:v][iv['ok'][o[u:v]]]
        if len(z) < 2: sa[z] = sb[z] = False; continue
        a, b = iv['a'][z], iv['b'][z]; live = lambda x: ((a[None]-eps <= x[:, None]) & (x[:, None] <= b[None]+eps) & ~np.eye(len(z), dtype=bool)).any(1)
        sa[z] &= live(a-eps*.5); sb[z] &= live(b+eps*.5)
    return dict(iv, swa=sa, swb=sb)


def ray_lengths(g, k, A, B):
    """Distance travelled as S0 and as SH0 at the stationary angle of each chain (or at the end nearest to it)."""
    lo, hi = A.copy(), B.copy(); fl = walk(g, k, lo[:, None], 1)['th1'][:, 0]; fh = walk(g, k, hi[:, None], 1)['th1'][:, 0]; st = (fl > 0) != (fh > 0)
    x = np.where(np.abs(fl) < np.abs(fh), lo, hi)
    for _ in range(40):
        m = .5*(lo+hi); f = walk(g, k, m[:, None], 1)['th1'][:, 0]; s = (f > 0) == (fl > 0); lo = np.where(s, m, lo); hi = np.where(s, hi, m)
    x = np.where(st, .5*(lo+hi), x); out = np.zeros((len(x), 2))
    for c, t in enumerate((0, 2)):                                       # d theta / d ln k_t at fixed angle of travel (Fermat: stationary)
        kp = np.array(k, float); kp[t] *= 1+1e-6; out[:, c] = 0.
    # explicit sum of leg lengths: a leg along one axis is shared by several waves only through that axis' wave number, so use
    # the ray itself: segment length = time between reflections
    kk = np.asarray(k, float); k0 = kk[g['T'][:, 0]]; kx, ky = k0*np.cos(x), k0*np.sin(x); rx, ry = g['Lx0'].copy(), g['Ly0'].copy()
    for h in range(g['n']+1):
        t = g['T'][:, h]; kt_ = kk[t]
        if h < g['n']:
            X = g['X'][:, h]; tau = np.where(X, rx/np.maximum(kx, 1e-300), ry/np.maximum(ky, 1e-300))
        else: tau = np.where(kx > ky, rx/np.maximum(kx, 1e-300), ry/np.maximum(ky, 1e-300))
        ds = np.maximum(tau, 0.)*kt_; out[:, 0] += np.where(t == 0, ds, 0.); out[:, 1] += np.where(t == 2, ds, 0.)
        if h == g['n']: break
        L = g['LN'][:, h]; rx, ry = np.where(X, L, rx-kx*tau), np.where(X, ry-ky*tau, L); kt = np.where(X, ky, kx); kn = np.sqrt(np.maximum(kk[g['T'][:, h+1]]**2-kt**2, 1e-30))
        kx, ky = np.where(X, kn, kx), np.where(X, ky, kn)
    return st, out


def amplitude(g, tab, kts, rows):
    """Product of edge coefficients at the reflections; rows: chain index of every element of kts[h]."""
    A = 1.
    for h in range(g['n']):
        e = g['E'][rows, h]; r = tab.pair(e, kts[h]); A = A*np.where((e == 1) | (e == 2), g['SG'][rows, h], 1.)*r
    return A


def _tail(P2, x0, xe):
    """int_x0^xe exp(i P2 (s - x0)^2 / 2) ds."""
    c = np.sqrt(np.abs(P2)/math.pi); S, C = fresnel((xe-x0)*c); v = (C+1j*S)/c; return np.where(P2 > 0, v, np.conj(v))


AIRY = True                              # False only to reproduce the reference's caustic behaviour in tests


def pencil_group(g, k, tab, Mu, Nu, P=49, T=8., maxbytes=2.5e8):
    """Pencil matrices (K, 2 Mu + 1, 2 Nu + 1) of the chains g at wave numbers k: dsm_pencil.pencil_exp for all chains at once."""
    iv = live_ends(g, intervals(g, k)); K = len(g['D']); mu, nu = np.arange(-Mu, Mu+1), np.arange(-Nu, Nu+1); C = np.zeros((K, 2*Mu+1, 2*Nu+1), complex)
    q = np.flatnonzero(iv['ok']); n = g['n']
    if not len(q): return C
    g = _sub(g, q); A, B, swa, swb = (iv[x][q] for x in ('a', 'b', 'swa', 'swb')); Kq = len(q); e0, ef = g['sx']*g['sy'], g['fx']*g['fy']
    u = .5*(1-np.cos(np.pi*np.linspace(0, 1, P))); xg = A[:, None]+(B-A)[:, None]*u; w = walk(g, k, xg, 1)
    al = lambda x, r: np.arctan2(g['sy'][r]*np.sin(x), g['sx'][r]*np.cos(x)); be = lambda b, r: np.arctan2(g['fy'][r]*np.sin(b), g['fx'][r]*np.cos(b))
    out = np.zeros((Kq, len(mu), len(nu)), complex); xroot = np.full(out.shape+(2,), np.nan)
    # Phi' = th1 + nu e0 - mu ef b1; level nu = -e0 (th1 - mu ef b1) on every bracketing interval
    lev = -e0[:, None, None]*(w['th1'][:, None, :]-mu[None, :, None]*(ef[:, None]*w['b1'])[:, None, :]); lo_, hi_ = np.minimum(lev[..., :-1], lev[..., 1:]), np.maximum(lev[..., :-1], lev[..., 1:])
    v0 = np.maximum(np.ceil(lo_), -Nu).astype(np.int64); v1 = np.minimum(np.floor(hi_), Nu).astype(np.int64); cnt = np.maximum(v1-v0+1, 0); r, m, j = np.nonzero(cnt)
    if len(r):
        c = cnt[r, m, j]; o = np.repeat(np.arange(len(r)), c); nn = v0[r, m, j][o]+(np.arange(len(o))-np.repeat(np.cumsum(c)-c, c)); r, m, j = r[o], m[o], j[o]
        xl, xh = xg[r, j], xg[r, j+1]; l0, l1 = lev[r, m, j], lev[r, m, j+1]; x = xl+(nn-l0)*(xh-xl)/np.where(l1 != l0, l1-l0, 1.); up = l1 > l0; muv = mu[m]*ef[r]
        for it in range(4):
            gr = _rows(g, r); z = walk(gr, k, x[:, None], 2); f = -e0[r]*(z['th1'][:, 0]-muv*z['b1'][:, 0])-nn; fp = -e0[r]*(z['th2'][:, 0]-muv*z['b2'][:, 0])
            left = (f < 0) == up; xl = np.where(left, x, xl); xh = np.where(left, xh, x); xn = x-f/np.where(fp != 0, fp, 1.); bad = ~((xn >= xl) & (xn <= xh)); dx = np.where(bad, .5*(xl+xh), xn)-x; x = x+dx
            if np.abs(dx).max() < 1e-7: break
        key = np.stack([r, m, nn, np.round(x*1e9).astype(np.int64)]); _, uq = np.unique(key, axis=1, return_index=True); r, m, nn, x, muv = r[uq], m[uq], nn[uq], x[uq], muv[uq]
        gr = _rows(g, r); z = walk(gr, k, x[:, None], 2); P2 = z['th2'][:, 0]-muv*z['b2'][:, 0]; Ph = z['th'][:, 0]+nn*al(x, r)-mu[m]*be(z['b'][:, 0], r)
        flat = np.flatnonzero(AIRY & (np.abs(P2) < .5*np.abs(z['th2'][:, 0])))              # near a caustic (two roots merging): Airy limit of the width
        if len(flat):
            h = 1e-4; z3 = walk(_rows(gr, flat), k, x[flat][:, None]+h, 2); p3 = (z3['th2'][:, 0]-muv[flat]*z3['b2'][:, 0]-P2[flat])/h
            P2[flat] = np.where(P2[flat] >= 0, 1., -1.)*np.maximum(np.abs(P2[flat]), 4*.795*np.nan_to_num(np.abs(p3))**(2/3))
        Am = amplitude(g, tab, [y[:, 0] for y in z['kts']], r); np.add.at(out, (r, m, nn+Nu), Am*np.sqrt(2*np.pi/np.abs(P2))*np.exp(1j*(Ph+np.sign(P2)*np.pi/4)))
        for sd, xe in ((0, A), (1, B)):
            od = np.argsort(-np.abs(x-xe[r])); xroot[r[od], m[od], nn[od]+Nu, sd] = x[od]
    for sd, xe_, sw, se in ((0, A, swa, -1.), (1, B, swb, 1.)):
        rr = np.flatnonzero(sw)
        if not len(rr): continue
        gs = _sub(g, rr); xe = xe_[rr]; z = walk(gs, k, xe[:, None], 2); t1, b1, t2, b2 = (z[y][:, 0] for y in ('th1', 'b1', 'th2', 'b2')); efs, e0s = ef[rr], e0[rr]
        MM = mu[None, :, None]*efs[:, None, None]; NN = nu[None, None, :]*e0s[:, None, None]; fe = t1[:, None, None]-MM*b1[:, None, None]+NN; fpe = np.broadcast_to(t2[:, None, None]-MM*b2[:, None, None], fe.shape)
        ge = amplitude(gs, tab, [y[:, 0] for y in z['kts']], np.arange(len(rr))); Pe = z['th'][:, 0][:, None, None]+nu[None, None, :]*al(xe, rr)[:, None, None]-mu[None, :, None]*be(z['b'][:, 0], rr)[:, None, None]
        eP = np.exp(1j*Pe); fz = np.abs(fe) < 1e-12; val = np.where(fz, 0., se*ge[:, None, None]*eP/(1j*np.where(fz, 1., fe)))
        x0 = xroot[rr, :, :, sd]; X = xe[:, None, None]; far = X-fe/np.where(fpe != 0, fpe, 1e-300); inside = ~np.isnan(x0); x0 = np.where(inside, x0, np.where(((far-X)*se > 0) & ~fz, far, np.nan))
        # quadratic expansion about x0: curvature at the root when it is inside the run, at the end otherwise
        P2 = fpe.copy()
        a_, b_, c_ = np.nonzero(inside & (np.abs(x0-X)*np.sqrt(np.abs(fpe)/(2*np.pi)) <= 2*T))
        if len(a_):
            zz = walk(_rows(gs, a_), k, x0[a_, b_, c_][:, None], 2); P2[a_, b_, c_] = zz['th2'][:, 0]-mu[b_]*efs[a_]*zz['b2'][:, 0]
        with np.errstate(invalid='ignore'): tt = (X-x0)*np.sqrt(np.abs(P2)/(2*np.pi)); use = np.abs(tt) <= T
        a, b, c = np.nonzero(use)
        if len(a):
            p2, x_, xe1, t = P2[a, b, c], x0[a, b, c], xe[a], tt[a, b, c]; Fu = np.sqrt(2*np.pi/np.abs(p2))*np.exp(1j*np.sign(p2)*np.pi/4)
            Tl = _tail(p2, x_, xe1)-np.sign(xe1-x_)*Fu/2; fq = p2*(xe1-x_); big = np.abs(t) > 1e-3
            # uniform form scaled to the exact leading end term: val = [A e^{i Phi} / (i Phi')]_end x (Tail / its own leading end term)
            lead = np.exp(1j*.5*p2*(xe1-x_)**2)/(1j*np.where(big, fq, 1.)); val[a, b, c] = np.where(big, val[a, b, c]*Tl/np.where(big, lead, 1.), se*ge[a]*eP[a, b, c]*Tl)
        out[rr] += val
    C[q] = out*(((-1j)**mu)[:, None]*(1j**nu)[None, :]/np.pi); return C


def _rows(g, r): return {k: (v[r] if isinstance(v, np.ndarray) else v) for k, v in g.items()}


class Converting:
    """Converting-corner operator of one site pair: chain set-up once, matrices on coarse frequencies, filled in per bin."""

    def __init__(self, corners, Lx, Ly, kref, tau_max): self.ch = Chains(corners, Lx, Ly, kref, tau_max)

    def coarse(self, k, tab, Nt_out, Nt_in):
        """{(i, j): (sum over chains deferred) list of (group n, rows, C)} at one frequency; Nt per type."""
        out = {}
        for n, g in self.ch.groups.items():
            for i in (0, 2):
                for j in (0, 2):
                    z = np.flatnonzero((g['T'][:, 0] == i) & (g['T'][:, -1] == j))
                    if len(z): out[(i, j, n)] = pencil_group(_sub(g, z), k, tab, Nt_out[j], Nt_in[i])
        return out

    def prune(self, ks, tabs, Nts, drop):
        """Drop the weakest classes (path + wave types, all edge orders) that together hold the fraction drop of the energy, summed
        over the reference frequencies ks with orders Nts (out, in) near k a."""
        E = {n: np.zeros(len(g['D'])) for n, g in self.ch.groups.items()}
        for k, tab, (No, Ni) in zip(ks, tabs, Nts):
            C = self.coarse(k, tab, No, Ni); tot = sum(float((np.abs(c)**2).sum()) for c in C.values())
            for (i, j, n), c in C.items():
                g = self.ch.groups[n]; E[n][np.flatnonzero((g['T'][:, 0] == i) & (g['T'][:, -1] == j))] += (np.abs(c)**2).sum((1, 2))/tot
        cls = {n: np.array([p*(1 << (n+1))+sum(int(t == 2) << h for h, t in enumerate(T)) for p, T in zip(g['path'], g['T'])]) for n, g in self.ch.groups.items()}
        L = [(e, n, c) for n in E for c, e in zip(*(lambda u, inv: (u, np.bincount(inv, E[n])))(*np.unique(cls[n], return_inverse=True)))]; L.sort(); cum = np.cumsum([x[0] for x in L])
        cut = {(n, c) for (e, n, c), y in zip(L, cum) if y <= drop*cum[-1]}
        for n in list(self.ch.groups):
            z = np.flatnonzero([(n, c) not in cut for c in cls[n]])
            if len(z): self.ch.groups[n] = _sub(self.ch.groups[n], z)
            else: del self.ch.groups[n]
        self.ch.count = {n: len(g['D']) for n, g in self.ch.groups.items()}

    def phase(self, k):
        """Travel phase of every chain, {(i, j, n): (K,)}: exp(-i (k_S0 L_S0 + k_SH0 L_SH0))."""
        out = {}
        for n, g in self.ch.groups.items():
            for i in (0, 2):
                for j in (0, 2):
                    z = np.flatnonzero((g['T'][:, 0] == i) & (g['T'][:, -1] == j))
                    if len(z): out[(i, j, n)] = np.exp(-1j*(g['L2'][z]@np.array([k[0], k[2]])))
        return out
