"""Edge reflection interpolation v2 (amendment 2 of DSM Stage 5; NEW research module; traxis.dsm_edge is unchanged).

Defect found by guard G1 (traxis.dsm_walls2): dsm_edge.RInterp builds its splines from np.nan_to_num(table). Some
table nodes are NaN, because the wave matching in EdgeReflection fails there. They become zeros, and the cubic spline
rings around them:
  * single nodes next to a branch point (grazing incidence: kt -> k_i). At bin 3, the S0 node next to kt = k_S0 is NaN,
    and the interpolated |R_S0S0| reaches 3.3 at 1 - kt/k = 1e-8, where the direct value is 1.00. This is the power
    excess G1 flags;
  * long NaN tails of strongly evanescent incident in-plane waves (decay exp(-kappa X) < 1e-8 over the >= 0.1 m edge
    distances).
Corner paths meet grazing incidence on their second edge at both ends of their real segment, so this mostly hit
corner paths.

Second defect (same check): the 60 Chebyshev nodes per segment cannot follow R near grazing. R goes from its bulk
value to the grazing limit (R_ii -> -1) within 1 - kt / k ~ 1e-4 .. 1e-2, and the last node sits at 1e-3. Third
defect: through the edge-wave poles (kt ~ 1.09 k_SH0, ~ 1.0x k_A0) the spline errs by up to 100 in |R|. Fixes:
tabulate2 / RInterp3 (geometric end refinement) and RBin2 (direct R in the pole zones).

RInterp2 fits each segment and entry on its finite nodes only:
  * NaN runs of <= 2 nodes at a segment end are bridged by the spline (extrapolated over less than 2 % of the segment
    in the Chebyshev angle);
  * longer end runs are set to 0 beyond the last finite node (strongly evanescent, negligible);
  * interior NaN nodes are skipped.
"""
import math

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline

from traxis import dsm_edge as de


class RInterp2(de.RInterp):
    def __init__(self, tab, n_per=60):
        self.br = tab['br']; self.n_per = n_per; self.k = np.asarray(tab['k'], float)
        th = np.pi*(np.arange(n_per)+.5)/n_per; self.segs = []; self.report = []
        for s in range(len(self.br)-1):
            seg = tab['R'][s*n_per:(s+1)*n_per].reshape(n_per, 9); ent = []
            for e in range(9):
                fin = np.isfinite(seg[:, e])
                if fin.sum() < 4: ent.append(None); continue
                idx = np.flatnonzero(fin); lo_run, hi_run = idx[0], n_per-1-idx[-1]
                lo = th[0]-1 if lo_run <= 2 else th[idx[0]]; hi = th[-1]+1 if hi_run <= 2 else th[idx[-1]]
                ent.append((CubicSpline(th[fin], seg[fin, e]), lo, hi))
                if (~fin).any(): self.report.append(dict(seg=s, entry=e, nan_nodes=int((~fin).sum()), lo_run=int(lo_run), hi_run=int(hi_run)))
            self.segs.append(ent)

    def __call__(self, kt, incident_evanescent=False):
        kt = np.asarray(kt, float); a = abs(kt); out = np.zeros((len(a), 3, 3), complex)
        s = np.clip(np.searchsorted(self.br, a, side='right')-1, 0, len(self.br)-2)
        for q in np.unique(s):
            m = np.flatnonzero(s == q); lo, hi = self.br[q], self.br[q+1]; x = np.clip((a[m]-lo)/(hi-lo), 0, 1); t = np.arccos(1-2*x)
            for e, sp in enumerate(self.segs[q]):
                if sp is None: continue
                f, tl, th_ = sp; ok = (t >= tl) & (t <= th_)
                v = np.zeros(len(m), complex); v[ok] = f(t[ok]); out[m, e//3, e % 3] = v
        neg = kt < 0
        if neg.any(): out[neg] *= (de.SIGNS[:, None]*de.SIGNS[None, :])[None]
        out[a > self.br[-1]] = 0.
        if not incident_evanescent:
            prop = a[:, None] < self.k[None, :]
            out *= (prop[:, :, None] & prop[:, None, :])
        return out


class EdgeReflection2(de.EdgeReflection):
    """dsm_edge.EdgeReflection with near-grazing eigenpairs repaired. As kt -> k_i, the incident (lam = e^{-i kx h}) and
    reflected (1 / lam) waves of type i approach lam = 1 together. Their eig values lose accuracy (at bin 3,
    1 - kt / k_S0 = 1e-4: kx h = 5.5e-4 - 9e-5 i instead of 1.0e-3), or they are missed (NaN in R), and the Newton step can
    merge them. Here, for every type with 0 < kx_i / k_i < 0.3, the two eigenvalues nearest to the analytic lam+- are
    replaced by Newton refinements started from lam+- (kx_i = sqrt(k_i^2 - kt^2), k_i of dsm_method.Waves) and from the
    smallest singular vector of Q(lam+-). The pair is accepted only if the two refined roots stay distinct and closer to
    their own guesses than to each other; otherwise ArithmeticError."""

    def __init__(self, cell, waves, kt, dt, eps=1e-10):
        f = waves.f; w = 2*math.pi*f; self.kt = kt; self.waves = waves
        DLL, DLR, DRL, DRR = cell.condensed(kt, de.w2_cd(w*(1-1j*eps), dt)); N = len(DLL); Z, E = np.zeros((N, N)), np.eye(N)
        lam, V = linalg.eig(np.block([[Z, E], [-DRL, -(DLL+DRR)]]), np.block([[E, Z], [Z, DLR]]))
        ok = np.isfinite(lam) & (abs(lam) > 1e-12); lam, phi = lam[ok], V[:N, ok]; phi = phi/np.linalg.norm(phi, axis=0)
        S = DLL+DRR
        def newton(l, v, it=8):
            c = v.conj()
            for _ in range(it):
                Q = l*l*DLR+l*S+DRL; dQ = 2*l*DLR+S
                J = np.block([[Q, (dQ@v)[:, None]], [c[None, :], np.zeros((1, 1))]])
                d = np.linalg.solve(J, -np.r_[Q@v, 0.]); v = v+d[:-1]; l = l+d[-1]
            return l, v/np.linalg.norm(v)
        for j in np.flatnonzero(abs(np.log(abs(lam))) < .5):
            lam[j], phi[:, j] = newton(lam[j], phi[:, j].copy(), 4)
        kre = complex(kt).real if np.iscomplexobj(kt) else float(kt)
        if not (np.iscomplexobj(kt) and complex(kt).imag != 0):
            for i in range(3):
                ki = float(np.real(waves.k[i]))
                kx = np.sqrt(ki*ki-kre*kre+0j)                  # real below grazing, -i kappa above (evanescent)
                if kre <= 0 or abs(kx)/ki >= .3: continue
                if kx.imag != 0: kx = -1j*abs(kx)
                guesses = [np.exp(-1j*kx*cell.h), np.exp(1j*kx*cell.h)]; sep = abs(guesses[0]-guesses[1]); used = []
                for g in guesses:
                    jj = [q for q in np.argsort(abs(lam-g)) if q not in used][0]; used.append(jj)
                    U, sv, Vh = np.linalg.svd(g*g*DLR+g*S+DRL); v0 = Vh[-1].conj()
                    l, v = newton(g, v0, 12)
                    # accept the refined root if it is a root of this pair: closer to its own guess than half the pair
                    # separation; otherwise keep eig's root if that one is (far from grazing eig is accurate)
                    if abs(l-g) < .5*sep: lam[jj], phi[:, jj] = l, v
                    elif abs(lam[jj]-g) >= .5*sep:
                        raise ArithmeticError(f'near-grazing root of type {i} not refined (kt {kre:.6g}, f {f:.0f})')
        P = np.array([-w/2*np.imag(np.vdot((DLL+l*DLR)@phi[:, j], phi[:, j])) for j, l in enumerate(lam)])
        prop = abs(abs(lam)-1) < 1e-4
        if np.iscomplexobj(kt) and complex(kt).imag != 0:
            kx_ = 1j*np.log(lam)/cell.h; near = abs(np.log(abs(lam))) < .05
            ang = np.angle(kx_); right = np.where(near, (ang > -3*np.pi/4) & (ang < np.pi/4), abs(lam) < 1)
        else:
            right = np.where(prop, P > 0, abs(lam) < 1)
        self.lam, self.phi, self.P = lam, phi, P
        Rg, Lf = np.flatnonzero(right), np.flatnonzero(~right)
        if len(Lf) != N: raise ArithmeticError(f'{len(Lf)} left-going waves for {N} section DOFs (kt {kt:.3f}, f {f:.0f})')
        F = lambda idx: DRL@(phi[:, idx]/lam[idx][None, :])+DRR@phi[:, idx]
        self.FL = F(Lf); self.FR = F(Rg); self.Lf, self.Rg = Lf, Rg; self.h = cell.h; self.nzn = cell.nzn
        self.kx = 1j*np.log(lam)/cell.h


def tabulate2(pc, f, dt, cell=None, n_per=120, n_end=30, eps=(1e-9, 2e-2)):
    """R(kt) on a refined real grid: per segment between branch points (dsm_edge.kt_grid breaks), n_per Chebyshev nodes
    plus n_end geometric nodes kt = k_b (1 +- e), e in geomspace(eps), at both ends (R changes from its bulk value to the
    grazing limit within 1 - kt / k ~ 1e-4 .. 1e-2, finer than the Chebyshev nodes). NaN where the matching fails."""
    from traxis.dsm_method import Waves
    cell = cell or de.EdgeCell(pc); wv = Waves(pc, f, dt); br, _ = de.kt_grid(wv.k, 4)
    th = np.pi*(np.arange(n_per)+.5)/n_per; ee = np.geomspace(*eps, n_end); kts, segs = [], []
    for s, (a_, b_) in enumerate(zip(br[:-1], br[1:])):
        g = list(a_+(b_-a_)*(1-np.cos(th))/2)
        if a_ > 0: g += list(a_*(1+ee))
        g += list(b_*(1-ee)) if s < len(br)-2 else []
        g = np.unique(np.clip(g, a_+1e-12*b_, b_-1e-12*b_)); kts.append(g); segs += [s]*len(g)
    kt = np.concatenate(kts); R = np.full((len(kt), 3, 3), np.nan+0j); pw = np.full(len(kt), np.nan)
    for j, x in enumerate(kt):
        try:
            er = EdgeReflection2(cell, wv, float(x), dt); R[j] = er.matrix(); pw[j] = er.power_balance(R[j])
        except ArithmeticError:
            pass
    # nodes whose own power balance fails (> 1e-3: a sporadic mis-classified eigenpair, e.g. bin 0, 1 - kt / k_S0 = 5.2e-3,
    # balance 0.40) are rejected (NaN: the spline skips them); found by guard G1
    rej = pw > 1e-3; R[rej] = np.nan
    return dict(kt=kt, seg=np.array(segs), br=br, R=R, power=pw, k=wv.k, rejected=int(rej.sum()))


class RInterp3(RInterp2):
    """Spline in the Chebyshev angle of each segment through the refined nodes of tabulate2 (finite nodes only; NaN end
    runs longer than 2 nodes -> 0 beyond the last finite node, as RInterp2)."""

    def __init__(self, tab):
        self.br = tab['br']; self.k = np.asarray(tab['k'], float); self.segs = []; self.report = []
        for s in range(len(self.br)-1):
            m = tab['seg'] == s; lo, hi = self.br[s], self.br[s+1]
            x = np.clip((tab['kt'][m]-lo)/(hi-lo), 0, 1); th = np.arccos(1-2*x); o = np.argsort(th); th = th[o]
            seg = tab['R'][m][o].reshape(-1, 9); ent = []
            for e in range(9):
                fin = np.isfinite(seg[:, e]); n = len(fin)
                if fin.sum() < 4: ent.append(None); continue
                idx = np.flatnonzero(fin); lo_run, hi_run = idx[0], n-1-idx[-1]
                tl = -1. if lo_run <= 2 else th[idx[0]]; tu = 4. if hi_run <= 2 else th[idx[-1]]
                ent.append((CubicSpline(th[fin], seg[fin, e]), tl, tu))
                if (~fin).any(): self.report.append(dict(seg=s, entry=e, nan_nodes=int((~fin).sum()), lo_run=int(lo_run), hi_run=int(hi_run)))
            self.segs.append(ent)


class RBin2(de.RBin):
    """dsm_edge.RBin with the refined real-axis interpolation (RInterp3) and direct (cached) evaluation of real kt in the
    edge-wave pole zones (k_SH0, 1.3 k_SH0] and (k_A0, 1.3 k_A0], where no spline can follow the poles (errors up to 100
    in |R| there with dsm_edge.RInterp). Only the deformed legs of corner paths reach these zones."""

    def __init__(self, tab2, itab, cell, waves, dt):
        super().__init__(dict(kt=np.zeros(240), br=tab2['br'], R=np.zeros((240, 3, 3)), k=tab2['k']), itab, cell, waves, dt)
        self.real = RInterp3(tab2); kk = np.asarray(tab2['k'], float)
        self.zones = [(kk[2], 1.3*kk[2]), (kk[1], 1.3*kk[1])]

    def __call__(self, kt, nopole=None):
        out = super().__call__(kt, nopole=nopole); kt = np.asarray(kt, complex); sc = np.abs(kt)+1e-30
        re = np.abs(kt.imag) <= 1e-9*sc; a = np.abs(kt.real)
        z = np.zeros(len(kt), bool)
        for lo, hi in self.zones: z |= re & (a > lo*(1+1e-9)) & (a <= hi)
        if nopole is not None: z &= ~np.asarray(nopole, bool) | ~self._near_pole(a)
        for q in np.flatnonzero(z):
            v = self._direct(complex(a[q])); out[q] = v if kt[q].real >= 0 else self.SS*v
        # mid-plane symmetry: A0 does not couple to S0 / SH0 at a free edge. The tables carry ~1e-7 numerical couplings;
        # they seed spurious A0 chains from in-plane waves (and vice versa), which then meet R values meant for other
        # waves (found by G1: a 1e-7 A0 chain hit the A0 pole subtraction window below k_A0). Set them to exactly 0.
        out[:, 1, 0] = out[:, 1, 2] = out[:, 0, 1] = out[:, 2, 1] = 0.
        return out

    def _direct(self, kt):
        key = (round(kt.real, 9), round(kt.imag, 9))
        if key not in self.cache:
            try:
                E = EdgeReflection2 if kt.imag == 0 else de.EdgeReflection
                self.cache[key] = np.nan_to_num(E(self.cell, self.waves, complex(kt) if kt.imag else float(kt.real), self.dt).matrix())
            except ArithmeticError:
                self.cache[key] = np.zeros((3, 3), complex); self.direct_bad += 1
        return self.cache[key]

    def _near_pole(self, a):
        near = np.zeros(len(a), bool)
        for kp, _ in getattr(self, 'poles', []): near |= np.abs(a-kp) < self.pwidth*kp
        return near


def rbin3(bi, pc, cell, wv, dt, tabdir='outputs/dsm/edge2'):
    """RBin2 of bin bi from the refined table (built by examples.dsm_walls2_tables edge)."""
    rb = RBin2(dict(np.load(f'{tabdir}/R_{bi:03d}.npz')), de.tabulate_imag(pc, wv.f, dt, cell), cell, wv, dt)
    rb.set_poles(de.edge_poles(cell, wv, dt)); return rb


def rbin2(bi, pc, cell, wv, dt):
    """dsm_edge.RBin of bin bi with the v2 real-axis interpolation and its edge-wave poles (as dsm_wall_tables.build_bin)."""
    tab = dict(np.load(f'outputs/dsm/edge/R_{bi:03d}.npz'))
    rb = de.RBin(tab, de.tabulate_imag(pc, wv.f, dt, cell), cell, wv, dt); rb.real = RInterp2(tab)
    rb.set_poles(de.edge_poles(cell, wv, dt)); return rb
