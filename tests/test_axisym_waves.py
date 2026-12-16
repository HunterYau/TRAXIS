"""Frequency-domain check of the cylindrical-wave split: the CD-exact steady state of the harmonic model, solved directly
(no time stepping), is fitted by the Bloch-wave cylindrical basis and gives a unitary, reciprocal scattering matrix."""
import math
import unittest

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from traxis import axisym_harmonic as ax, axisym_waves as aw
from traxis.dispersion import wavenumber_rad_m

T = 3.175e-3


def solve(mesh, n, f, dt, F, defect):
    om = 2*math.pi*f; z = np.exp(1j*om*dt); w2 = ((2-z-1/z)/dt**2).real
    s = mesh.system(n, defect=defect)
    A = (s.K-w2*sparse.diags(s.mass)+1j*math.sin(om*dt)/dt*sparse.diags(s.eta*s.mass)).tocsc()
    return s.expand(spsolve(A, s.reduce_load(F).astype(complex)))


class Split(unittest.TestCase):
    def test_unitary_reciprocal_table_and_dispersion(self):
        R, d, h, f, dt, n = .01, .0015, 1.5e-3, 200e3, 1e-8, 2; rs, ls, L = R+.06, R+.08, .06
        fit = [R+.015+h*j for j in (0, 1, 3, 4, 6, 7, 9, 10)]
        mesh = ax.build(ax.segment_edges([0, R]+fit+[rs, ls, ls+L], h), [0, d, T], recess=(R, d), layer_start=ls, layer_m=L)
        P = mesh.points; top = abs(P[:, 1]-T) < 1e-12; surf = top | (abs(P[:, 1]) < 1e-12)
        g = np.exp(-((P[:, 0]-rs)/.002)**2)*surf*ax.nodal_weights(mesh); F = np.zeros((3*mesh.nodes, 6))
        for c in range(3): F[c::3, 2*c] = g; F[c::3, 2*c+1] = g*np.where(top, 1., -1.)
        nodes = [np.flatnonzero(abs(P[:, 0]-r) < 1e-12) for r in fit]; nodes = [nd[np.argsort(P[nd, 1])] for nd in nodes]
        pick = lambda U: np.array([[U[3*j+c] for c in range(3)] for nd in nodes for j in nd]).reshape(len(fit)*11*3, 6)
        Uh, Ud = pick(solve(mesh, n, f, dt, F, False)), pick(solve(mesh, n, f, dt, F, True))
        cells = {k: aw.cell(5, h, [0, d, T], mesh.lam, mesh.mu, mesh.rho, k) for k in ('lamb', 'sh')}
        ms = aw.ModeSet(cells, h, f, dt)
        for m in ('S0', 'A0'):
            self.assertLess(abs(ms.k[ms.index(m)].real/wavenumber_rad_m(f, T, m)-1), 1e-4)
        self.assertLess(abs(ms.k[ms.index('SH0')].real/(2*math.pi*f/math.sqrt(mesh.mu/mesh.rho))-1), 1e-4)
        out = aw.split(ms, n, fit, np.arange(11), Uh, Ud-Uh)
        self.assertEqual(sorted(out['labels']), ['A0', 'S0', 'SH0'])
        self.assertLess(out['residual_healthy'], 1e-6); self.assertLess(out['residual_scattered'], 1e-6)
        S = np.eye(3)+2*out['T']
        self.assertLess(np.linalg.norm(S.conj().T@S-np.eye(3), 2), 1e-3)
        self.assertLess(abs(out['T']-out['T'].T).max()/abs(out['T']).max(), 1e-3)


if __name__ == '__main__':
    unittest.main()
