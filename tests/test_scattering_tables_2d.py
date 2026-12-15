"""traxis.scattering_tables_2d: Bloch waves of the periodic 2-D strip, exact section split, pairing, assembly shapes."""
import unittest

import numpy as np

from traxis.scattering_tables_2d import Waves, assemble, cell_matrices, to_ref

DT = 1.7102102715278844e-08


class BlochWaves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wv = Waves(cell_matrices(5, .0015, [0., .0015, .003175]), 2*np.pi*150e3-1e4j, DT)

    def test_eigenpairs_and_pairing(self):
        wv = self.wv
        for k in np.r_[wv.R, wv.L]:
            l = wv.lam[k]; r = (l*l*wv.DLR+l*(wv.DLL+wv.DRR)+wv.DRL)@wv.phi[:, k]
            self.assertLess(np.linalg.norm(r)/np.linalg.norm(wv.DRL), 1e-13)
        self.assertLess(wv.pair_err, 1e-12)
        self.assertEqual(wv.labels(), ['A0', 'S0'])

    def test_split_round_trip(self):
        wv = self.wv; rng = np.random.default_rng(1); a = rng.standard_normal(len(wv.lam))+1j*rng.standard_normal(len(wv.lam))
        a /= np.maximum(1, abs(wv.lam))                           # bounded section fields
        q0 = wv.phi@a; q1 = wv.phi@(wv.lam*a)
        self.assertLess(abs(wv.split(q0, q1)[:, 0]-a).max()/abs(a).max(), 1e-9)

    def test_biorthogonality(self):
        wv = self.wv
        for j in wv.R:
            for k in wv.R: self.assertLess(abs(wv.wronskian(j, k))/abs(wv.W).max(), 1e-9)

    def test_assemble_is_elementwise(self):
        wv = self.wv; n = len(wv.R); bR, bL, b = np.arange(1, n+1)*1., np.arange(1, n+1)*2., np.arange(1, 2*n+1)*1.
        expect = np.sum(wv.W*(bR*b[:n]+bL*b[n:]))
        for beta in (dict(R=bR, L=bL), dict(R=bR[:, None], L=bL[:, None])):
            for bb in (b, b[:, None]): self.assertAlmostEqual(abs(assemble(wv, beta, bb)[0]-expect)/abs(expect), 0., places=12)

    def test_to_ref(self):
        lam = np.array([.9+.1j]); self.assertAlmostEqual(abs(to_ref(lam**5, lam, 5)[0]-1), 0., places=12)


if __name__ == '__main__':
    unittest.main()
