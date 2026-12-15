"""Dataset method, step 1 (research, new module): exact discrete Bloch-wave (wave-finite-element) split of the 2-D
plane-strain SEM strip, recess scattering tables, wall reflection tables and the reciprocity assembly.

Works on the frequency response of the central-difference scheme of traxis.plane_strain_sem / traxis.strip_ends:
with records windowed by exp(-sigma t), a record's DFT bin at omega is the z-transform at z = exp(i (omega - i sigma) dt),
and the CD system is (K - w2 M) U = F S with w2 = (2 - z - 1/z) / dt^2 (exact, undamped healthy interior).
Nothing in the production path imports this module.
"""
import numpy as np
from scipy import linalg

from .plane_strain_sem import RHO, element_stiffness


def cell_matrices(order, h, z_edges):
    """One healthy element column (all z elements, width h): K, lumped M (per DOF), and the DOF index sets of the
    left section, right section and interior; section DOFs ordered by z ascending, [u_x, u_z] per node (strip order)."""
    p = order; q = p+1; ze = np.asarray(z_edges, float); nz = len(ze)-1; nzn = nz*p+1; nn = q*nzn
    K = np.zeros((2*nn, 2*nn)); m = np.zeros(nn)
    for k in range(nz):
        Ke, me = element_stiffness(p, h, ze[k+1]-ze[k])
        nodes = np.array([ix*nzn+k*p+iz for ix in range(q) for iz in range(q)])
        dof = np.empty(2*q*q, int); dof[0::2] = 2*nodes; dof[1::2] = 2*nodes+1
        K[np.ix_(dof, dof)] += Ke; m[nodes] += RHO*me
    sec = lambda ix: np.ravel([[2*(ix*nzn+iz), 2*(ix*nzn+iz)+1] for iz in range(nzn)])
    return K, np.repeat(m, 2), sec(0), sec(p), np.concatenate([sec(ix) for ix in range(1, p)])


def w2_cd(omega_c, dt):
    z = np.exp(1j*omega_c*dt); return (2-z-1/z)/dt**2


def condensed(cell, w2):
    K, M, L, R, I = cell; A = K-w2*np.diag(M); b = np.r_[L, R]
    D = A[np.ix_(b, b)]-A[np.ix_(b, I)]@np.linalg.solve(A[np.ix_(I, I)], A[np.ix_(I, b)]); N = len(L)
    return D[:N, :N], D[:N, N:], D[N:, :N], D[N:, N:]


class Waves:
    """Bloch waves of the periodic healthy strip at one complex frequency."""

    def __init__(self, cell, omega_c, dt, tau=.1):
        self.DLL, self.DLR, self.DRL, self.DRR = condensed(cell, w2_cd(omega_c, dt)); N = len(self.DLL); self.N = N
        Z, E = np.zeros((N, N)), np.eye(N)
        lam, V = linalg.eig(np.block([[Z, E], [-self.DRL, -(self.DLL+self.DRR)]]), np.block([[E, Z], [Z, self.DLR]]))
        if not np.all(np.isfinite(lam)): raise ArithmeticError('infinite Bloch eigenvalue')
        phi = V[:N]; phi = phi/np.linalg.norm(phi, axis=0); self.lam, self.phi = lam, phi
        # refine every candidate before classifying: at low frequency the sigma-induced decay of S0 (~3e-6 per element)
        # is below the unrefined eigenvalue error, so |lam| < 1 is only reliable after refinement
        for k in np.flatnonzero(abs(np.log(abs(lam))) < tau+.1): self._refine(k)
        lam = self.lam; g = np.log(abs(lam)); right = g < 0
        # table waves: right-going with decay < tau per element, each paired with its left-going partner lam_L = 1/lam_R
        # (chosen among all left-going waves, so a pair straddling tau by roundoff cannot unbalance the set)
        self.R = np.flatnonzero(right & (abs(g) < tau)); Lall = np.flatnonzero(~right)
        self.L = np.array([Lall[np.argmin(abs(lam[k]*lam[Lall]-1))] for k in self.R], int)
        if len(set(self.L)) != len(self.L): raise ArithmeticError('table waves do not pair')
        tab = np.zeros(len(lam), bool); tab[np.r_[self.R, self.L]] = True
        self.pair_err = float(max(abs(lam[self.R]*lam[self.L]-1))) if len(self.R) else 0.
        self.W = np.array([self.wronskian(j, k) for j, k in zip(self.L, self.R)])       # W(phi_L,i, phi_R,i)
        self.excluded_min_decay = float(abs(g[~tab]).min()) if (~tab).any() else np.inf

    def _refine(self, k, iterations=4):
        """Newton refinement of one eigenpair of Q(lam) = lam^2 D_LR + lam (D_LL + D_RR) + D_RL."""
        lam, v = self.lam[k], self.phi[:, k].copy(); c = v.conj(); S = self.DLL+self.DRR
        for _ in range(iterations):
            Q = lam*lam*self.DLR+lam*S+self.DRL; dQ = 2*lam*self.DLR+S
            J = np.block([[Q, (dQ@v)[:, None]], [c[None, :], np.zeros((1, 1))]])
            d = np.linalg.solve(J, -np.r_[Q@v, 0.]); v = v+d[:-1]; lam = lam+d[-1]
        self.lam[k], self.phi[:, k] = lam, v/np.linalg.norm(v)

    def wronskian(self, j, k):
        pj, pk, lj, lk = self.phi[:, j], self.phi[:, k], self.lam[j], self.lam[k]
        return pj@self.DLR@pk*lk-pk@self.DLR@pj*lj

    def split(self, q0, q1):
        """All 2N wave amplitudes (columns of q0/q1 = fields) referenced at the section of q0."""
        s = 1/np.maximum(1, abs(self.lam)); A = np.vstack([self.phi*s, self.phi*(self.lam*s)])
        return np.linalg.solve(A, np.vstack([q0.reshape(self.N, -1), q1.reshape(self.N, -1)]))*s[:, None]

    def labels(self):
        """'S0', 'A0', 'A1', ... for the right-going table waves (symmetry by the top/bottom section nodes; S by
        increasing, A by decreasing wavenumber, so A0 is the slowest antisymmetric wave); '+e' if evanescent."""
        out = {}; sym = []
        for k in self.R:
            v = self.phi[:, k]; ux_t, uz_t, ux_b, uz_b = v[-2], v[-1], v[0], v[1]
            sym.append(abs(ux_t+ux_b)+abs(uz_t-uz_b) > abs(ux_t-ux_b)+abs(uz_t+uz_b))
        ks = abs(np.angle(self.lam[self.R]))
        for s, name, rev in ((True, 'S', False), (False, 'A', True)):
            idx = [i for i in range(len(self.R)) if sym[i] == s]
            for n, i in enumerate(sorted(idx, key=lambda i: -ks[i] if rev else ks[i])):
                out[i] = f'{name}{n}'+('e' if abs(np.log(abs(self.lam[self.R[i]]))) > .02 else '')
        return [out[i] for i in range(len(self.R))]


def to_ref(amps, lam, n_from_ref):
    """Bloch amplitudes at section n (relative index n_from_ref = n - n_ref) -> referenced at n_ref."""
    return amps*lam[:, None]**(-n_from_ref) if amps.ndim > 1 else amps*lam**(-n_from_ref)


def assemble(wv, beta, b):
    """Reciprocity assembly at one frequency: u = sum_i W_i (beta_R,i b_L,i + beta_L,i b_R,i).
    beta: dict(R=, L=) receiver-map amplitudes of the paired table waves at x_d; b = [b_L; b_R] outgoing at x_d."""
    n = len(wv.R); bR, bL = np.reshape(beta['R'], (n, -1)), np.reshape(beta['L'], (n, -1)); b = np.reshape(b, (2*n, -1))
    return np.sum(wv.W[:, None]*(bR*b[:n]+bL*b[n:]), axis=0)


def wall_round_trips(wv, RL, RR, n_d, n_W):
    """Gamma_L (left-going at x_d -> right-going at x_d via the wall at section 0) and Gamma_R (right-going -> left-going
    via the wall at section n_W); RL / RR are referenced at their walls (rows: reflected wave, cols: incident wave)."""
    lR, lL = wv.lam[wv.R], wv.lam[wv.L]
    GL = (lR**n_d)[:, None]*RL*(lL**(-n_d))[None, :]
    GR = (lL**(n_d-n_W))[:, None]*RR*(lR**(n_W-n_d))[None, :]
    return GL, GR


def wall_operator(GL, GR):
    """M: [b_L; b_R] -> [I_L; I_R], from I_L = GL (b_L + I_R), I_R = GR (b_R + I_L) (healthy-walled reverberation)."""
    n = len(GL); E = np.eye(n); Z = np.zeros((n, n))
    return np.linalg.solve(np.block([[E, -GL], [-GR, E]]), np.block([[GL, Z], [Z, GR]]))
