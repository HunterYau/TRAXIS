"""Fast one-defect chain (Part B): checks that need no cached outputs."""
import unittest

import numpy as np

from examples import dsm_fits_fast as ff


class PatchBasis(unittest.TestCase):
    def test_scalar_basis_reproduces_wave_columns(self):
        from traxis import dsm_method as dmm
        g = np.random.default_rng(1); r = g.uniform(.0245, .0355, 1500); t = g.uniform(0, 2*np.pi, 1500); xy = np.c_[r*np.cos(t), r*np.sin(t)]
        S = ff.Scalar(xy, 40., 1900.)
        for f in (30e3, 200e3, 465e3):
            wv = ff.waves(f); N = dmm.n_incident_waves(wv, S.rmax)
            for (H, Z, keys), (C, key) in zip(ff.basis(wv, xy, N), S.matrix(wv, N)):
                at = {tuple(k): j for j, k in enumerate(key)}; C = C[:, [at[(n, ff.FAM[fm], i)] for n, fm, i in keys]]; r_ = S.r
                A = np.concatenate([H, Z]); B = np.concatenate([S.Q@C[:r_], S.Q@C[r_:2*r_], S.Q@C[2*r_:]])
                self.assertLess((np.linalg.norm(A-B, axis=0)/np.linalg.norm(A, axis=0)).max(), 1e-6)


if __name__ == '__main__': unittest.main()
