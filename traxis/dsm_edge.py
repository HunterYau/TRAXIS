"""Free straight plate edge: plane-wave reflection matrix for S0 / SH0 / A0 at oblique incidence (DSM stage 4d; NEW research
module, nothing in the production path imports it).

2.5D wave-finite-element model of the plate section normal to the edge: Q5 GLL elements in x (width h, the 3D mesh's) and
the plate's two layers in z (order 5), displacement u(x, z) exp(-i k_t y) with 3 components, lumped (GLL) mass and the
central-difference frequency map w2 = (2 - z - 1/z) / dt^2 (the 3D scheme). The semi-infinite plate x < X ends at a free
edge x = X; Bloch waves of one cell (left / right sections) are classified with a slightly damped frequency w (1 - i eps)
(right-going = decaying to +x), and the free-end condition f_R = 0 gives the reflected amplitudes of every left-going wave
(propagating and evanescent) for each incident right-going wave.

Amplitude convention (dsm_method): a plane wave of type i with direction d (unit, possibly complex) and Phi-amplitude A is
  Lamb: u = s A (p_r d_x, p_r d_y, p_z) e^{-i k d.x},  SH: u = s A p_y (-d_y, d_x, 0) e^{-i k d.x},  s = sqrt(pi k / 2),
with p the top-convention, unit-power profile of dsm_method.Waves. R[j, i] = reflected A_j / incident A_i, both referred to
the point of the edge where they meet (phase reference on the edge line). Power balance: sum_j |R_ji|^2 Re(k_xj) = k_xi.
"""
import math

import numpy as np
from scipy import linalg

from traxis.dsm_method import LAB


def _gll(p):
    from traxis.tensor_hex import line_rule
    g, w, D, *_ = line_rule(p); return np.asarray(g, float), np.asarray(w, float), np.asarray(D, float)


class EdgeCell:
    """One element column (width h in x, all z layers) of the 2.5D section: K0, K1 (= i (K10 - K01) part, Hermitian
    factor), K2, lumped M; section DOF sets (left, right, interior), 3 DOFs per node ordered (x, y, z), nodes z-ascending."""

    def __init__(self, pc, order=5):
        p = order; g, w, D = _gll(p); h = pc.h; ze = pc.ze; nz = len(ze)-1; nzn = nz*p+1; q = p+1; nn = q*nzn; nd = 3*nn
        lam, mu, rho = pc.lam, pc.mu, pc.rho
        C = np.array([[lam+2*mu, lam, lam, 0, 0, 0], [lam, lam+2*mu, lam, 0, 0, 0], [lam, lam, lam+2*mu, 0, 0, 0],
                      [0, 0, 0, mu, 0, 0], [0, 0, 0, 0, mu, 0], [0, 0, 0, 0, 0, mu]])
        K0, K01, K11 = (np.zeros((nd, nd)) for _ in range(3)); M = np.zeros(nd)
        for L in range(nz):
            hz = ze[L+1]-ze[L]; Jx, Jz = h/2, hz/2
            nodes = np.array([[ix*nzn+L*p+iz for iz in range(q)] for ix in range(q)])     # [ix, iz]
            for a in range(q):                       # quadrature point (GLL, collocated)
                for b in range(q):
                    wt = w[a]*w[b]*Jx*Jz
                    B0 = np.zeros((6, nd)); B1 = np.zeros((6, nd))
                    for ix in range(q):
                        for iz in range(q):
                            nd_ = nodes[ix, iz]; Nx = D[a, ix]*(1. if iz == b else 0.)/Jx; Nz = (1. if ix == a else 0.)*D[b, iz]/Jz
                            N = 1. if (ix == a and iz == b) else 0.
                            ux, uy, uz = 3*nd_, 3*nd_+1, 3*nd_+2
                            B0[0, ux] += Nx; B0[2, uz] += Nz; B0[3, uy] += Nz; B0[4, ux] += Nz; B0[4, uz] += Nx; B0[5, uy] += Nx
                            B1[1, uy] += N; B1[3, uz] += N; B1[5, ux] += N
                    K0 += wt*B0.T@C@B0; K01 += wt*B0.T@C@B1; K11 += wt*B1.T@C@B1
                    nd_ = nodes[a, b]; M[3*nd_:3*nd_+3] += rho*wt
        self.K0, self.K01, self.K11, self.M = K0, K01, K11, M
        sec = lambda ix: np.ravel([[3*(ix*nzn+iz)+c for c in range(3)] for iz in range(nzn)])
        self.L, self.R, self.I = sec(0), sec(p), np.concatenate([sec(ix) for ix in range(1, p)]); self.nzn = nzn; self.h = h

    def K(self, kt):
        """B = B0 - i kt B1: K = K0 + i kt (K10 - K01) + kt^2 K11 (Hermitian)."""
        return self.K0+1j*kt*(self.K01.T-self.K01)+kt*kt*self.K11

    def condensed(self, kt, w2):
        A = self.K(kt)-w2*np.diag(self.M); b = np.r_[self.L, self.R]; I = self.I
        D = A[np.ix_(b, b)]-A[np.ix_(b, I)]@np.linalg.solve(A[np.ix_(I, I)], A[np.ix_(I, b)]); N = len(self.L)
        return D[:N, :N], D[:N, N:], D[N:, :N], D[N:, N:]


def w2_cd(omega_c, dt):
    z = np.exp(1j*omega_c*dt); return (2-z-1/z)/dt**2


class EdgeReflection:
    """Reflection of S0 / SH0 / A0 plane waves at a free edge, one frequency, tangential wavenumber kt (>= 0)."""

    def __init__(self, cell, waves, kt, dt, eps=1e-10):
        f = waves.f; w = 2*math.pi*f; self.kt = kt; self.waves = waves
        DLL, DLR, DRL, DRR = cell.condensed(kt, w2_cd(w*(1-1j*eps), dt)); N = len(DLL); Z, E = np.zeros((N, N)), np.eye(N)
        lam, V = linalg.eig(np.block([[Z, E], [-DRL, -(DLL+DRR)]]), np.block([[E, Z], [Z, DLR]]))
        ok = np.isfinite(lam) & (abs(lam) > 1e-12); lam, phi = lam[ok], V[:N, ok]; phi = phi/np.linalg.norm(phi, axis=0)
        # Newton refinement of the near-unit eigenpairs of Q(lam) = lam^2 D_LR + lam (D_LL + D_RR) + D_RL (eig alone leaves
        # | |lam| - 1 | ~ 1e-5 on propagating waves)
        S = DLL+DRR
        for j in np.flatnonzero(abs(np.log(abs(lam))) < .5):
            l, v = lam[j], phi[:, j].copy(); c = v.conj()
            for _ in range(4):
                Q = l*l*DLR+l*S+DRL; dQ = 2*l*DLR+S
                J = np.block([[Q, (dQ@v)[:, None]], [c[None, :], np.zeros((1, 1))]])
                d = np.linalg.solve(J, -np.r_[Q@v, 0.]); v = v+d[:-1]; l = l+d[-1]
            lam[j], phi[:, j] = l, v/np.linalg.norm(v)
        # evanescent: |lam| < 1 decays to +x (right-going); propagating (| |lam| - 1 | < 1e-6): by the sign of the power flux
        P = np.array([-w/2*np.imag(np.vdot((DLL+l*DLR)@phi[:, j], phi[:, j])) for j, l in enumerate(lam)])
        prop = abs(abs(lam)-1) < 1e-4
        if np.iscomplexobj(kt) and kt.imag != 0:
            # complex kt (analytic continuation: an evanescent wave of a perpendicular edge, or a deformed contour): no power flux.
            # Waves close to the unit circle are right-going on the continued branch arg(kx) in (-3 pi / 4, pi / 4) (propagating
            # kx > 0 or decaying kx = -i kappa when kt is real); the others by their decay (|lam| < 1: decays to +x)
            kx = 1j*np.log(lam)/cell.h; near = abs(np.log(abs(lam))) < .05
            ang = np.angle(kx); right = np.where(near, (ang > -3*np.pi/4) & (ang < np.pi/4), abs(lam) < 1)
        else:
            right = np.where(prop, P > 0, abs(lam) < 1)
        self.lam, self.phi, self.P = lam, phi, P
        Rg, Lf = np.flatnonzero(right), np.flatnonzero(~right)
        if len(Lf) != N: raise ArithmeticError(f'{len(Lf)} left-going waves for {N} section DOFs (kt {kt:.3f}, f {f:.0f})')
        # free right section of the last cell: D_RL q_{N-1} + D_RR q_N = 0, q_n = sum c lam^(n - N) phi
        F = lambda idx: DRL@(phi[:, idx]/lam[idx][None, :])+DRR@phi[:, idx]
        self.FL = F(Lf); self.FR = F(Rg); self.Lf, self.Rg = Lf, Rg; self.h = cell.h; self.nzn = cell.nzn
        self.kx = 1j*np.log(lam)/cell.h                    # e^{-i kx x}: right-going kx with Re > 0 (propagating)

    def _match(self, idx, kind_i, sign):
        """Index (into idx) of the wave of type kind_i (0 S0, 1 A0, 2 SH0) among the given waves: |k| = sqrt(kx^2 + kt^2) closest
        to the cells' k_i and the right symmetry / polarisation; None if not propagating-like (decay > 1e-3 per cell)."""
        k_i = self.waves.k[kind_i]; best, bd = None, np.inf
        for j, m in enumerate(idx):
            kx = self.kx[m]; kk = np.sqrt(kx*kx+self.kt**2+0j)
            d = abs(kk-k_i)/k_i
            if d < bd: best, bd = j, d
        return best if bd < 1e-3 else None

    def amplitude(self, m, i, sign):
        """Phi-amplitude A of the section mode m (as a type-i plane wave, direction sign of kx): from the top-surface in-plane
        component along d (Lamb) or e_z x d (SH)."""
        wv = self.waves; k = wv.k[i]; kx = self.kx[m]; d = np.array([kx, self.kt])/k; s = math.sqrt(math.pi*k/2)
        top = self.phi[3*(self.nzn-1):3*self.nzn, m]
        if wv.kind[i] == 'lamb': return (top[0]*d[0]+top[1]*d[1])/(s*wv.prof[i][-1, 0])
        return (-top[0]*d[1]+top[1]*d[0])/(s*wv.prof[i][-1, 1])

    def matrix(self):
        """R (3, 3) [reflected type j, incident type i] in the Phi-amplitude convention, NaN where a type is not propagating;
        also the full reflected amplitudes are available as self.c (Lf waves x incident)."""
        R = np.full((3, 3), np.nan+0j); self.inc = {}
        for i in range(3):
            mi = self._match(self.Rg, i, 1)
            if mi is None: continue
            m = self.Rg[mi]; Ai = self.amplitude(m, i, 1)
            c = np.linalg.solve(self.FL, -self.FR[:, mi])                   # reflected amplitudes of every left-going wave
            self.inc[i] = (m, c)
            for j in range(3):
                mj = self._match(self.Lf, j, -1)
                if mj is None: continue
                R[j, i] = c[mj]*self.amplitude(self.Lf[mj], j, -1)/Ai
        return R

    def power_balance(self, R):
        """max_i |sum_j |R_ji|^2 Re(kx_j) / kx_i - 1| over propagating incident types (the sign of kx_j is that of a reflected
        wave: use |Re|)."""
        out = 0.
        for i in range(3):
            if not np.isfinite(R[0, i]) and not np.isfinite(R[1, i]) and not np.isfinite(R[2, i]): continue
            kxi = np.sqrt(self.waves.k[i]**2-self.kt**2+0j).real
            if kxi <= 0: continue
            tot = sum(abs(R[j, i])**2*np.sqrt(self.waves.k[j]**2-self.kt**2+0j).real for j in range(3) if np.isfinite(R[j, i]))
            out = max(out, abs(tot/kxi-1))
        return out


# ------------------------------------------------------------------------------------------------------------ tabulation
SIGNS = np.array([1., 1., -1.])          # mirror y -> -y: Lamb amplitudes keep their sign, SH amplitudes flip


def kt_grid(k, n_per=40, top=1.3):
    """Tangential wavenumbers on [0, top k_max]: cosine-clustered at 0 and at every branch point k_i (square-root behaviour of
    R where a reflected wave grazes), returned with the interval index and the angle parameter used for interpolation."""
    br = np.r_[0., np.sort(k), top*k.max()]; out = []
    for a, b in zip(br[:-1], br[1:]):
        th = np.pi*(np.arange(n_per)+.5)/n_per; out.append(a+(b-a)*(1-np.cos(th))/2)     # Chebyshev points: no branch point itself
    return br, np.concatenate(out)


def tabulate(pc, f, dt, cell=None, n_per=60):
    """R(kt) (len(grid), 3, 3) at one frequency on kt_grid. NaN where an incident or reflected type is absent."""
    from traxis.dsm_method import Waves
    cell = cell or EdgeCell(pc); wv = Waves(pc, f, dt); br, g = kt_grid(wv.k, n_per)
    R = np.full((len(g), 3, 3), np.nan+0j); pw = np.zeros(len(g))
    for j, kt in enumerate(g):
        try:
            er = EdgeReflection(cell, wv, float(kt), dt); R[j] = er.matrix(); pw[j] = er.power_balance(R[j])
        except ArithmeticError:
            pass
    return dict(kt=g, br=br, R=R, power=pw, k=wv.k)


class RInterp:
    """Interpolates R(kt) of one frequency (any real kt; negative kt by mirror symmetry; complex kt not supported)."""

    def __init__(self, tab, n_per=60):
        from scipy.interpolate import CubicSpline
        self.br = tab['br']; self.n_per = n_per; self.sp = []; self.k = np.asarray(tab['k'], float)
        th = np.pi*(np.arange(n_per)+.5)/n_per
        for s in range(len(self.br)-1):
            seg = tab['R'][s*n_per:(s+1)*n_per]; self.sp.append(CubicSpline(th, np.nan_to_num(seg.reshape(n_per, 9)), axis=0))

    def __call__(self, kt, incident_evanescent=False):
        kt = np.asarray(kt, float); a = abs(kt); out = np.zeros((len(a), 3, 3), complex)
        s = np.clip(np.searchsorted(self.br, a, side='right')-1, 0, len(self.br)-2)
        for q in np.unique(s):
            m = s == q; lo, hi = self.br[q], self.br[q+1]; x = np.clip((a[m]-lo)/(hi-lo), 0, 1)
            out[m] = self.sp[q](np.arccos(1-2*x)).reshape(-1, 3, 3)
        neg = kt < 0
        if neg.any(): out[neg] *= (SIGNS[:, None]*SIGNS[None, :])[None]
        out[a > self.br[-1]] = 0.
        # propagating waves only: entries with an evanescent incident or reflected type are zeroed (their fields decay as
        # exp(-sqrt(kt^2 - k^2) X) over the >= 100 mm edge distances)
        if not incident_evanescent:
            prop = a[:, None] < self.k[None, :]
            out *= (prop[:, :, None] & prop[:, None, :])
        return out


def tabulate_imag(pc, f, dt, cell=None, kmax=250., n=40):
    """R(kt = -i kappa) (n, 3, 3) on Chebyshev kappa points of [0, kmax] (rad/m): the reflection of evanescent waves of a
    perpendicular edge (their weight at the recess is <= exp(-kappa X), X >= 0.1 m -> kmax 250 covers exp(-25))."""
    from traxis.dsm_method import Waves
    cell = cell or EdgeCell(pc); wv = Waves(pc, f, dt); th = np.pi*(np.arange(n)+.5)/n; kap = kmax*(1-np.cos(th))/2
    R = np.zeros((n, 3, 3), complex); bad = 0
    for j, kp in enumerate(kap):
        try: R[j] = np.nan_to_num(EdgeReflection(cell, wv, -1j*kp, dt).matrix())
        except ArithmeticError: bad += 1
    return dict(kappa=kap, R=R, kmax=kmax, bad=bad, k=wv.k)


class RBin:
    """R(kt) of one frequency bin for any kt met by dsm_walls: real kt from the real-axis table (RInterp), purely imaginary kt
    from the imaginary-axis table, other complex kt (the deformed evanescent legs) evaluated directly and cached. Mirror
    symmetry R(-kt) = S R(kt) S. kt beyond the tables (|kt| > 1.3 k_max real, kappa > kmax) -> 0 (negligible weight)."""

    def __init__(self, tab, itab, cell, waves, dt, n_per=60):
        from scipy.interpolate import CubicSpline
        self.real = RInterp(tab, n_per); self.k = np.asarray(tab['k'], float); self.cell, self.waves, self.dt = cell, waves, dt
        kmax = itab['kmax']; n = len(itab['kappa']); th = np.pi*(np.arange(n)+.5)/n
        self.kmax_i = kmax; self.isp = CubicSpline(th, itab['R'].reshape(n, 9), axis=0); self.cache = {}; self.direct_bad = 0
        self.SS = SIGNS[:, None]*SIGNS[None, :]

    def _direct(self, kt):
        key = (round(kt.real, 9), round(kt.imag, 9))
        if key not in self.cache:
            try: self.cache[key] = np.nan_to_num(EdgeReflection(self.cell, self.waves, complex(kt), self.dt).matrix())
            except ArithmeticError: self.cache[key] = np.zeros((3, 3), complex); self.direct_bad += 1
        return self.cache[key]

    def set_poles(self, poles, width=.05):
        """Pole subtraction for the real-kt evaluations flagged nopole (the vertical legs of corner paths, where edge waves are
        not modelled): within |kt - kt_p| < width kt_p the direct R minus Res w / (kt - kt_p), w a smooth window (1 inside
        width / 2, cos^2 to 0 at width)."""
        self.poles = poles; self.pwidth = width

    def _nopole(self, x):
        x = float(x); s = 1. if x >= 0 else -1.; a = abs(x); val = None
        for kp, res in getattr(self, 'poles', []):
            u = abs(a-kp)/(self.pwidth*kp)
            if u < 1:
                w = 1. if u < .5 else math.cos(math.pi*(u-.5))**2
                val = self._direct(complex(a))-res*w/(a-kp)
        if val is None: return None
        return val if s > 0 else self.SS*val

    def __call__(self, kt, nopole=None):
        kt = np.asarray(kt, complex); out = np.zeros((len(kt), 3, 3), complex); sc = np.abs(kt)+1e-30
        re = abs(kt.imag) <= 1e-9*sc; im = (abs(kt.real) <= 1e-9*sc) & ~re; gen = ~re & ~im
        if re.any(): out[re] = self.real(kt[re].real, incident_evanescent=True)
        if nopole is not None and getattr(self, 'poles', None):
            sel = np.flatnonzero(re & nopole); ax = np.abs(kt[sel].real); near = np.zeros(len(sel), bool)
            for kp, _ in self.poles: near |= np.abs(ax-kp) < self.pwidth*kp           # only these can change (vectorised test)
            for q in sel[near]:
                v = self._nopole(kt[q].real)
                if v is not None: out[q] = v
        if im.any():
            kap = -kt[im].imag; a = abs(kap); x = np.clip(a/self.kmax_i, 0, 1)
            v = self.isp(np.arccos(1-2*x)).reshape(-1, 3, 3); v[a > self.kmax_i] = 0.
            v[kap < 0] *= self.SS[None]; out[im] = v
        for q in np.flatnonzero(gen):
            z = kt[q]
            out[q] = self._direct(z) if z.real >= 0 else self.SS*self._direct(-z)
        return out


def edge_poles(cell, waves, dt):
    """Edge-wave poles of R on the real kt axis: the flexural (Konenkov) pole of the A0 block (kt slightly above k_A0) and the
    extensional edge-wave pole of the S0 / SH0 block (kt ~ 1.09 k_SH0). Returns [(kt_p, Res (3, 3))], Res = lim (kt - kt_p) R."""
    from scipy.optimize import brentq
    k = waves.k; out = []
    def R(kt):
        try: return np.nan_to_num(EdgeReflection(cell, waves, kt, dt).matrix())
        except ArithmeticError: return np.full((3, 3), np.nan+0j)        # wave count failed at this kt: skipped by the scan
    for j, lo, hi in ((1, k[1]*1.000001, k[1]*1.03), (2, k[2]*1.0001, min(k[2]*1.3, k[1]*.9999))):
        g = np.linspace(lo, hi, 61); v = np.array([(1/R(x)[j, j]).real if R(x)[j, j] != 0 else np.nan for x in g])
        sg = np.flatnonzero(np.isfinite(v[:-1]) & np.isfinite(v[1:]) & (np.sign(v[:-1]) != np.sign(v[1:])))
        best = None
        for q in sg:
            try: kp = brentq(lambda x: (1/R(x)[j, j]).real, g[q], g[q+1], xtol=1e-13*k[1])
            except (ValueError, ZeroDivisionError): continue
            h = 1e-6*kp; res = h*(R(kp+h)-R(kp-h))/2
            if not np.isfinite(res).all(): continue
            if best is None or abs(res[j, j]) > abs(best[1][j, j]): best = (kp, res)
        if best is not None and abs(best[1][j, j]) > 1e-3*best[0]*1e-3: out.append(best)
    return out
