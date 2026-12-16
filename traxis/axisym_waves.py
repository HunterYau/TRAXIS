"""Cylindrical-wave split of the round-recess harmonic model (dataset method step 2c; research component, NEW, OFF by
default -- nothing in the production path imports it).

Convention (as traxis.scattering_tables_2d): records are transformed with X(f) = sum_k x_k exp(-i omega t_k) (synthesis
e^{+i omega t}); the central-difference system at that bin is exactly (K - w2 M) U = F with w2 = (2 - z - 1/z)/dt^2,
z = exp(i omega dt) (undamped healthy interior). A right-going plane Bloch wave is U(z) exp(-i k x) with Re k > 0 or
Im k < 0, so an outgoing cylindrical wave is H_n^(2)(k r), an incoming one H_n^(1)(k r), a regular one J_n(k r).

Waves: exact discrete Bloch waves of a Cartesian healthy cell (the same order, element width h and z edges as the
axisymmetric mesh, at the CD-exact w2): Lamb (plane strain, u_x and u_z) and SH (antiplane, u_y), each normalised to unit
time-averaged power per unit width (and phased so the largest in-plane entry is real positive). Mapping of a plane wave
with section profile (U_x, U_y, U_z) to circumferential order n (cos family, Z_n = J_n, H_n^(2) or H_n^(1), x = k r):
    Lamb: U_r = i U_x Z_n'(x),  U_theta = -i n U_x Z_n(x)/x,  U_z = U_z Z_n(x)          (u_h = grad phi / (-i k))
    SH:   U_r = -i n U_y Z_n(x)/x,  U_theta = i U_y Z_n'(x)                             (u_h = z x grad psi / (-i k))
    (n = 0, SH: torsional U_theta = i U_y Z_0'(x)).
Every propagating basis function carries sqrt(pi k / 2), so equal coefficients carry equal power: with the healthy
(incident) field a J and the scattered field b H^(2), S = I + 2 T, T = B A^+ (columns: source cases) is unitary for a
lossless scatterer.
"""
import math

import numpy as np
from scipy.special import h1vp, h2vp, hankel1, hankel2, jv, jvp

from .scattering_tables_2d import Waves, w2_cd
from .tensor_hex import line_rule


def _gll(order):
    nodes, w, D, *_ = line_rule(order); return np.asarray(nodes), np.asarray(w), np.asarray(D)


def cell(order, h, z_edges, lam, mu, rho, kind):
    """One healthy element column of width h: (K, lumped M per DOF, left / right section DOFs, interior DOFs); section
    DOFs ordered by z ascending; Lamb DOFs [u_x, u_z] per node, SH DOF u_y per node."""
    p = order; q = p+1; ze = np.asarray(z_edges, float); nz = len(ze)-1; nzn = nz*p+1; nn = q*nzn
    _, w, D = _gll(p); c = 2 if kind == 'lamb' else 1; K = np.zeros((c*nn, c*nn)); m = np.zeros(nn); I = np.eye(q)
    for k in range(nz):
        hz = ze[k+1]-ze[k]; Dx = np.kron(D, I)*(2/h); Dz = np.kron(I, D)*(2/hz); W = np.diag(np.kron(w, w)*h*hz/4)
        nodes = np.array([ix*nzn+k*p+iz for ix in range(q) for iz in range(q)])
        if kind == 'lamb':
            xx = (lam+2*mu)*Dx.T@W@Dx+mu*Dz.T@W@Dz; zz = (lam+2*mu)*Dz.T@W@Dz+mu*Dx.T@W@Dx; xz = lam*Dx.T@W@Dz+mu*Dz.T@W@Dx
            Ke = np.zeros((2*q*q, 2*q*q)); Ke[0::2, 0::2] = xx; Ke[1::2, 1::2] = zz; Ke[0::2, 1::2] = xz; Ke[1::2, 0::2] = xz.T
            dof = np.empty(2*q*q, int); dof[0::2] = 2*nodes; dof[1::2] = 2*nodes+1
        else:
            Ke = mu*(Dx.T@W@Dx+Dz.T@W@Dz); dof = nodes
        K[np.ix_(dof, dof)] += Ke; m[nodes] += rho*np.kron(w, w)*h*hz/4
    sec = lambda ix: np.ravel([[c*(ix*nzn+iz)+j for j in range(c)] for iz in range(nzn)])
    return K, np.repeat(m, c), sec(0), sec(p), np.concatenate([sec(ix) for ix in range(1, p)])


class ModeSet:
    """Right-going Bloch waves (Lamb + SH) of the healthy cell at one real frequency; attributes per wave:
    kind ('lamb'/'sh'), k (complex), prof (nz_nodes, 3) section profile (U_x, U_y, U_z), prop (bool), label."""

    def __init__(self, cells, h, f, dt, *, tau=1.6, eps=1e-6):
        omega = 2*math.pi*f; self.f = f; self.h = h; self.kind, self.k, self.prof, self.prop, self.power_sign = [], [], [], [], []
        for kind, cl in cells.items():
            wv = Waves(cl, omega*(1-1j*eps), dt, tau=tau); D_LL, D_LR = wv.DLL, wv.DLR
            for j in wv.R:
                lam_, phi = wv.lam[j], wv.phi[:, j].copy(); k = 1j*np.log(lam_)/h
                prop = abs(k.imag) < max(1e-3*abs(k), .5)
                if prop: k = complex(k.real, 0.)
                fL = (D_LL+lam_*D_LR)@phi; P = -omega/2*np.imag(np.vdot(fL, phi))
                if prop:
                    if P <= 0: raise ArithmeticError(f'right-going propagating {kind} wave with non-positive power flux')
                    phi = phi/math.sqrt(P)
                else: phi = phi/np.linalg.norm(phi)
                c = 2 if kind == 'lamb' else 1; nzn = len(phi)//c; pr = np.zeros((nzn, 3), complex)
                if kind == 'lamb': pr[:, 0], pr[:, 2] = phi[0::2], phi[1::2]
                else: pr[:, 1] = phi
                inplane = pr[:, 0] if kind == 'lamb' else pr[:, 1]; j0 = int(np.argmax(abs(inplane))); pr *= abs(inplane[j0])/inplane[j0]
                self.kind.append(kind); self.k.append(k); self.prof.append(pr); self.prop.append(bool(prop)); self.power_sign.append(P)
        self.k = np.array(self.k); self.prop = np.array(self.prop); self.labels = self._labels()

    def _labels(self):
        out = [None]*len(self.k); n = len(self.k)
        lamb = [i for i in range(n) if self.kind[i] == 'lamb' and self.prop[i]]
        sym = {i: abs(self.prof[i][-1, 0]+self.prof[i][0, 0])+abs(self.prof[i][-1, 2]-self.prof[i][0, 2])
               > abs(self.prof[i][-1, 0]-self.prof[i][0, 0])+abs(self.prof[i][-1, 2]+self.prof[i][0, 2]) for i in lamb}
        for s, name, rev in ((True, 'S', False), (False, 'A', True)):
            idx = sorted([i for i in lamb if sym[i] == s], key=lambda i: -self.k[i].real if rev else self.k[i].real)
            for m, i in enumerate(idx): out[i] = f'{name}{m}'
        sh = sorted([i for i in range(n) if self.kind[i] == 'sh' and self.prop[i]], key=lambda i: -self.k[i].real)
        for m, i in enumerate(sh): out[i] = f'SH{m}'
        for i in range(n):
            if out[i] is None: out[i] = f'{self.kind[i]}-e{i}'
        return out

    def index(self, label):
        return self.labels.index(label) if label in self.labels else None


def cyl_basis(ms, n, radii, zsel, kind):
    """Basis (len(radii) * nz * 3, n_waves) of the order-n cylindrical fields of every wave at the fit points
    (radii x section nodes zsel), U ordered (U_r, U_theta, U_z); kind 'J', 'H2' or 'H1'. Propagating waves carry
    sqrt(pi k / 2)."""
    Zf = {'J': (jv, jvp), 'H2': (hankel2, h2vp), 'H1': (hankel1, h1vp)}[kind]; r = np.asarray(radii, float)
    cols = []
    for i in range(len(ms.k)):
        k = ms.k[i]; x = k*r; Z, Zp = Zf[0](n, x), Zf[1](n, x); pr = ms.prof[i][zsel]
        U = np.zeros((len(r), len(zsel), 3), complex)
        if ms.kind[i] == 'lamb':
            U[:, :, 0] = 1j*pr[None, :, 0]*Zp[:, None]; U[:, :, 1] = -1j*n*pr[None, :, 0]*(Z/x)[:, None]; U[:, :, 2] = pr[None, :, 2]*Z[:, None]
        else:
            U[:, :, 0] = -1j*n*pr[None, :, 1]*(Z/x)[:, None]; U[:, :, 1] = 1j*pr[None, :, 1]*Zp[:, None]
        if ms.prop[i]: U *= math.sqrt(math.pi*k.real/2)
        cols.append(U.ravel())
    return np.array(cols).T


def _lsq(Bas, Y):
    s = np.linalg.norm(Bas, axis=0); s[s == 0] = 1.; c, *_ = np.linalg.lstsq(Bas/s, Y, rcond=None); c = c/s[:, None]
    res = np.linalg.norm(Bas@c-Y)/max(np.linalg.norm(Y), 1e-300); return c, float(res)


def split(ms, n, radii, zsel, healthy, scattered, *, lamb_only=False, sh_only=False):
    """Least-squares split at one frequency. healthy / scattered: (len(radii) * nz * 3, sources) complex fields.
    Returns dict: A (n_prop x sources) regular amplitudes, B outgoing, C incoming (propagating waves), labels, T, residuals."""
    use = [i for i in range(len(ms.k)) if not ((lamb_only and ms.kind[i] != 'lamb') or (sh_only and ms.kind[i] != 'sh'))]
    if n == 0: pass
    J = cyl_basis(ms, n, radii, zsel, 'J')[:, use]; H2 = cyl_basis(ms, n, radii, zsel, 'H2')[:, use]; H1 = cyl_basis(ms, n, radii, zsel, 'H1')[:, use]
    prop = [j for j, i in enumerate(use) if ms.prop[i]]; labels = [ms.labels[use[j]] for j in prop]
    a, res_h = _lsq(J, healthy); bc, res_s = _lsq(np.c_[H2, H1[:, prop]], scattered)
    b, c = bc[:len(use)], bc[len(use):]
    A, B = a[prop], b[prop]; sv = np.linalg.svd(A, compute_uv=False); cond = float(sv[0]/sv[-1]) if sv[-1] > 0 else np.inf
    T = B@np.linalg.pinv(A)
    return dict(labels=labels, A=A, B=B, C=c, T=T, cond_A=cond, residual_healthy=res_h, residual_scattered=res_s,
                incoming_return_rel=float(np.linalg.norm(c)/max(np.linalg.norm(B), 1e-300)))
