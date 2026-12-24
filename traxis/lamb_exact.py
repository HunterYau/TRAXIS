"""Exact Lamb/SH normal-mode response of an infinite isotropic plate to point forces (frequency domain, complex w ok).

Plate z in [0, T] (traction-free faces), time factor exp(i w t), outgoing waves H^(2)_n(k r) with Im k < 0.
Modes: Rayleigh-Lamb roots (through-thickness GLL eigenproblem as start values, Newton-polished on the analytic
symmetric / antisymmetric Rayleigh-Lamb functions) and SH roots k^2 = w^2/c_T^2 - (m pi / T)^2 (exact).
Fields per circumferential order n (cos family: u_r, u_z ~ cos n theta, u_theta ~ sin n theta) in closed form:
  Lamb: u_h = (i U(z)/k) grad_h F, u_z = W(z) F, F = Z_n(k r) cos n theta;  SH: u_h = (V(z)/k) e_z x grad_h G, G = Z_n sin n theta.
Amplitudes by the reciprocity theorem on a cylinder r = R enclosing the forces (B = the regular J field, source free):
  integral_S (u_A . t_B - u_B . t_A) dS = sum_p F_p . u_B(x_p)   ->   a = sum_p F_p . u_J(x_p) / I(H, J),
I(H, J) = integral over the cylinder of (u_H . t_J - u_J . t_H) (independent of R; checked). No normalisation constant
is derived by hand: I is evaluated numerically from the closed-form fields.
Protocol: docs/dataset-step2-protocol-amendment-1.md, check (b) (ii).
"""
import math

import numpy as np
from numpy.polynomial import legendre as npleg
from scipy import linalg
from scipy.special import h2vp, hankel2, jv, jvp


def _gll(p):
    x = np.r_[-1., np.sort(npleg.legroots(npleg.legder([0]*p+[1]))).real, 1.]; return x


def _lag(nodes, x):
    n = len(nodes); V = np.ones((len(x), n)); D = np.zeros((len(x), n))
    for a in range(n):
        for b in range(n):
            if b == a: continue
            V[:, a] *= (x-nodes[b])/(nodes[a]-nodes[b])
        for b in range(n):
            if b == a: continue
            t = np.ones(len(x))/(nodes[a]-nodes[b])
            for c in range(n):
                if c in (a, b): continue
                t *= (x-nodes[c])/(nodes[a]-nodes[c])
            D[:, a] += t
    return V, D


class Plate:
    def __init__(self, E, nu, rho, T, *, ne=6, p=8):
        self.lam = E*nu/((1+nu)*(1-2*nu)); self.mu = E/(2*(1+nu)); self.rho = rho; self.T = T; self.h = T/2
        self.cL2 = (self.lam+2*self.mu)/rho; self.cT2 = self.mu/rho
        # through-thickness SAFE matrices (start values only)
        g = _gll(p); xq, wq = npleg.leggauss(p+3); V, Dv = _lag(g, xq); nn = ne*p+1; N = 2*nn
        K11, K12, K22, M = (np.zeros((N, N)) for _ in range(4)); D = np.array([[self.lam+2*self.mu, self.lam, 0], [self.lam, self.lam+2*self.mu, 0], [0, 0, self.mu]])
        for e in range(ne):
            z0, z1 = e*T/ne, (e+1)*T/ne; J = (z1-z0)/2; idx = np.arange(e*p, e*p+p+1)
            for q in range(len(xq)):
                Nz, dN = V[q], Dv[q]/J; B1 = np.zeros((3, N)); B2 = np.zeros((3, N)); Nm = np.zeros((2, N))
                B1[1, 2*idx+1] = dN; B1[2, 2*idx] = dN; B2[0, 2*idx] = Nz; B2[2, 2*idx+1] = Nz; Nm[0, 2*idx] = Nz; Nm[1, 2*idx+1] = Nz
                w = wq[q]*J; K11 += w*B1.T@D@B1; K12 += w*B1.T@D@B2; K22 += w*B2.T@D@B2; M += w*rho*Nm.T@Nm
        self._safe = (K11, K12, K22, M)
        zq, wz = npleg.leggauss(60); self.zq = (zq+1)/2*T; self.wz = wz*T/2

    # ------------------------------------------------------------------ dispersion
    def _pq(self, k, w):
        return np.sqrt(w*w/self.cL2-k*k+0j), np.sqrt(w*w/self.cT2-k*k+0j)

    @staticmethod
    def _sinc(a, h):
        return np.where(abs(a*h) < 1e-6, h*(1-(a*h)**2/6), np.sin(a*h)/np.where(a == 0, 1, a))

    def F(self, k, w, fam):
        p, q = self._pq(k, w); h = self.h; sp, sq = self._sinc(p, h), self._sinc(q, h); a = (k*k-q*q)**2
        if fam == 'S': return a*np.cos(p*h)*sq+4*k*k*p*p*sp*np.cos(q*h)
        return a*sp*np.cos(q*h)+4*k*k*q*q*sq*np.cos(p*h)

    def _newton(self, k, w, fam, it=60):
        for _ in range(it):
            d = 1e-7*max(abs(k), 1.); f0 = self.F(k, w, fam); df = (self.F(k+d, w, fam)-self.F(k-d, w, fam))/(2*d)
            if df == 0: break
            step = f0/df; k = k-step
            if abs(step) < 1e-13*max(abs(k), 1.): break
        scale = abs((k*k-self._pq(k, w)[1]**2)**2)+abs(4*k*k*self._pq(k, w)[0]*self._pq(k, w)[1])+1e-300
        return k, float(abs(self.F(k, w, fam))/scale)

    def lamb_roots(self, w, kim_max=2000.):
        K11, K12, K22, M = self._safe; N = len(M); T, mu = self.T, self.mu          # non-dimensional: kh = k T, stiffness / mu
        A0 = (K11-w*w*M)*T/mu; A1 = 1j*(K12.T-K12)/mu; A2 = K22/(mu*T)
        Z = np.zeros((N, N)); I = np.eye(N)
        ev = linalg.eig(np.block([[Z, I], [-A0, -A1]]), np.block([[I, Z], [Z, A2]]), right=False)/T
        ev = ev[np.isfinite(ev)]; cand = ev[(ev.imag < 0) & (ev.imag > -1.5*kim_max) & (abs(ev) < 20*kim_max)]
        out = []
        for k0 in cand:
            best = None
            for fam in ('S', 'A'):
                k1, res = self._newton(k0, w, fam)
                if abs(k1-k0) < 1e-3*abs(k0)+1e-6 and res < 1e-9 and (best is None or abs(k1-k0) < abs(best[0]-k0)): best = (k1, fam, res, abs(k1-k0)/abs(k0))
            if best is None:
                if k0.imag < -kim_max: continue          # outside the kept set anyway
                raise ArithmeticError(f'Lamb root {k0} not polished at w = {w}')
            if best[0].imag < 0 and best[0].imag >= -kim_max and not any(abs(best[0]-o[0]) < 1e-8*abs(best[0]) for o in out): out.append(best)
        return out

    def sh_roots(self, w, kim_max=2000.):
        out = []
        for m in range(0, 200):
            k = np.sqrt(w*w/self.cT2-(m*np.pi/self.T)**2+0j)
            if k.imag > 0: k = -k
            if k.imag < -kim_max: break
            out.append((k, m))
        return out

    # ------------------------------------------------------------------ mode shapes
    def lamb_shape(self, k, w, z):
        """U, W, U', W' at z (plane wave exp(-i k x)); from the 4x4 traction-free null vector."""
        p, q = self._pq(k, w); lam, mu = self.lam, self.mu

        def cols(zz):
            zz = np.atleast_1d(zz)-self.h; cp, sp, cq, sq = np.cos(p*zz), np.sin(p*zz), np.cos(q*zz), np.sin(q*zz)
            phi = [(cp, -p*sp, -p*p*cp), (sp, p*cp, -p*p*sp), (0*cp, 0*cp, 0*cp), (0*cp, 0*cp, 0*cp)]
            psi = [(0*cp, 0*cp, 0*cp), (0*cp, 0*cp, 0*cp), (cq, -q*sq, -q*q*cq), (sq, q*cq, -q*q*sq)]
            ux = np.stack([-1j*k*a[0]-b[1] for a, b in zip(phi, psi)], axis=-1); uz = np.stack([a[1]-1j*k*b[0] for a, b in zip(phi, psi)], axis=-1)
            uxp = np.stack([-1j*k*a[1]-b[2] for a, b in zip(phi, psi)], axis=-1); uzp = np.stack([a[2]-1j*k*b[1] for a, b in zip(phi, psi)], axis=-1)
            return ux, uz, uxp, uzp
        rows = []
        for zz in (self.T, 0.):
            ux, uz, uxp, uzp = cols(zz); rows += [lam*(-1j*k*ux[0])+(lam+2*mu)*uzp[0], mu*(uxp[0]-1j*k*uz[0])]
        Mb = np.array(rows); s = np.maximum(abs(Mb).max(axis=0), 1e-300); _, sv, vh = linalg.svd(Mb/s); c = vh[-1].conj()/s
        ux, uz, uxp, uzp = cols(z); return ux@c, uz@c, uxp@c, uzp@c, float(sv[-1]/sv[0])

    def sh_shape(self, m, z):
        a = m*np.pi/self.T; return np.cos(a*z), -a*np.sin(a*z)

    # ------------------------------------------------------------------ cylindrical fields (cos family)
    @staticmethod
    def _Z(kind, n, x):
        if kind == 'J': return jv(n, x), jvp(n, x)
        return hankel2(n, x), h2vp(n, x)

    def fields(self, mode, n, kind, r, z):
        """mode = ('lamb', k, (U, W, U', W') callables of z) or ('sh', k, (V, V')). Returns u = (u_r, u_t, u_z) and
        t = (s_rr, s_rt, s_rz) amplitudes (u_r, u_z, s_rr, s_rz multiply cos n theta; u_t, s_rt multiply sin n theta)."""
        typ, k, sh = mode; lam, mu = self.lam, self.mu; x = k*r; Z, Zp = self._Z(kind, n, x); Zpp = -Zp/x-(1-n*n/(x*x))*Z
        if typ == 'lamb':
            U, W, Up, Wp = sh(z)
            ur, ut, uz = 1j*U*Zp, -1j*U*n*Z/x, W*Z
            srr = lam*(-1j*k*U+Wp)*Z+2*mu*1j*U*k*Zpp
            srt = -2*mu*1j*U*n*(Zp/r-Z/(k*r*r))
            srz = mu*(1j*Up+k*W)*Zp
        else:
            V, Vp = sh(z)
            ur, ut, uz = -V*n*Z/x, V*Zp, 0*Z
            srr = -2*mu*V*n*(Zp/r-Z/(k*r*r))
            srt = mu*(V/k)*(2*n*n*Z/(r*r)-2*k*Zp/r-k*k*Z)
            srz = -mu*Vp*n*Z/x
        return (ur, ut, uz), (srr, srt, srz)

    def reciprocity(self, mA, kA, mB, kB, n, R):
        """integral over r = R of (u_A . t_B - u_B . t_A), A of Bessel kind kA, B of kind kB."""
        z = self.zq; (uA, tA), (uB, tB) = self.fields(mA, n, kA, R, z), self.fields(mB, n, kB, R, z)
        cn, sn = (2*np.pi, 0.) if n == 0 else (np.pi, np.pi)
        f = cn*(uA[0]*tB[0]+uA[2]*tB[2]-uB[0]*tA[0]-uB[2]*tA[2])+sn*(uA[1]*tB[1]-uB[1]*tA[1])
        return R*np.sum(self.wz*f)

    def cart(self, mode, n, kind, r, th, z):
        (ur, ut, uz), _ = self.fields(mode, n, kind, r, z); c, s = np.cos(n*th), np.sin(n*th)
        Ur, Ut, Uz = ur*c, ut*s, uz*c
        return np.stack([Ur*np.cos(th)-Ut*np.sin(th), Ur*np.sin(th)+Ut*np.cos(th), Uz], axis=-1)

    # ------------------------------------------------------------------ response
    def modes(self, w, kim_max=2000.):
        out = []
        for k, fam, res, mv in self.lamb_roots(w, kim_max):
            kk, ww = k, w
            out.append(('lamb', k, (lambda z, kk=kk, ww=ww: self.lamb_shape(kk, ww, z)[:4]), dict(family=fam, residual=res, safe_move=mv)))
        for k, m in self.sh_roots(w, kim_max):
            out.append(('sh', k, (lambda z, m=m: self.sh_shape(m, z)), dict(family=f'SH{m}')))
        return out

    def response(self, w, src_xyz, F, rec_xyz, centre, *, factor=2., R_check=(.006, .012), tol=1e-13, nmax=400):
        """Displacement (rec, xyz) from point forces F (Cartesian) at src_xyz; `factor` = 2 for a symmetric half model's
        forces (cos family about y = 0). Returns (u, diagnostics)."""
        c = np.asarray(centre, float); dx = src_xyz[:, 0]-c[0]; dy = src_xyz[:, 1]-c[1]; rs = np.hypot(dx, dy); ts = np.arctan2(dy, dx)
        rx = rec_xyz[:, 0]-c[0]; ry = rec_xyz[:, 1]-c[1]; rr = np.hypot(rx, ry); tr = np.arctan2(ry, rx)
        if rs.max() >= R_check[0] or rr.min() <= R_check[1]: raise ValueError('check radii must separate sources and receivers')
        ms = self.modes(w); u = np.zeros((len(rec_xyz), 3), complex); small = 0; peak = 0.; diag = dict(n_modes=len(ms), worst_I_radius=0., worst_cross=0.)
        for n in range(nmax+1):
            add = np.zeros_like(u); Is = []
            for mo in ms:
                if mo[0] == 'sh' and n == 0: Is.append(None); continue
                mode = mo[:3]; I1 = self.reciprocity(mode, 'H', mode, 'J', n, R_check[0]); I2 = self.reciprocity(mode, 'H', mode, 'J', n, R_check[1])
                diag['worst_I_radius'] = max(diag['worst_I_radius'], float(abs(I1-I2)/abs(I1))); Is.append(I1)
                uJ = self.cart(mode, n, 'J', rs, ts, src_xyz[:, 2])
                a = factor*np.sum(F*uJ)/I1
                uH = self.cart(mode, n, 'H', rr, tr, rec_xyz[:, 2])
                add += a*uH
            if n in (1, 3):     # cross-mode orthogonality check (same n, different modes)
                lm = [mo for mo in ms if not (mo[0] == 'sh' and n == 0)][:6]
                for i, mi in enumerate(lm):
                    for j, mj in enumerate(lm):
                        if i == j: continue
                        x = self.reciprocity(mi[:3], 'H', mj[:3], 'J', n, R_check[0])
                        ref = math.sqrt(abs(self.reciprocity(mi[:3], 'H', mi[:3], 'J', n, R_check[0])*self.reciprocity(mj[:3], 'H', mj[:3], 'J', n, R_check[0])))
                        diag['worst_cross'] = max(diag['worst_cross'], float(abs(x)/ref))
            u += add; mag = float(abs(add).max()); peak = max(peak, float(abs(u).max()))
            small = small+1 if mag < tol*peak else 0
            if small >= 3: diag['orders'] = n; break
        else:
            raise ArithmeticError('order sum did not converge')
        diag['modes'] = [dict(kind=m[0], k=complex(m[1]), **{a: (complex(b) if isinstance(b, complex) else b) for a, b in m[3].items()}) for m in ms]
        return u, diag
