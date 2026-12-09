"""Explicit Q5 slab meshes with rim-aligned PZT patches (seconds, < 1 GB)."""
import json
import unittest
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from traxis.config import Material, Plate
from traxis.rim_patch import build_mesh, geometry, host_system

T = .003175
PATCHES = [dict(c=(0., 0.), R=.0035, P=.0075, n_in=2, n_out=2, grade=1.3),
           dict(c=(.02, 0.), R=.0035, P=.0075, n_in=2, n_out=2, grade=1.3)]


class Mesh(unittest.TestCase):
    def test_uniform_explicit_matches_tensor_kernel(self):
        import cupy as cp
        from traxis.gpu_tensor import build_gpu_tensor, make_layout
        L, h = .02, .0025; lay = make_layout(Plate(L, L, T), (8, 8, 2), 5)
        ten = build_gpu_tensor(lay, Material()).stiffness.storage
        m = build_mesh(L, h, T); base, _, _ = host_system(m, Material()); st = base.stiffness.storage
        key = lambda p: [tuple(r) for r in np.rint(p*1e10).astype(np.int64)]
        pos = {k: i for i, k in enumerate(key(np.asarray(lay.points())))}
        perm = np.array([pos[k] for k in key(m.points)])                 # explicit node -> tensor node
        ns = len(perm); x = np.random.default_rng(0).random(3*ns)
        xt = np.zeros(3*ns)
        for c in range(3): xt[c*ns+perm] = x[c*ns:(c+1)*ns]
        ye = cp.empty(3*ns); yt = cp.empty(3*ns)
        st._launch(cp.asarray(x), ye, 1.); ten._launch(cp.asarray(xt), yt, 1.)
        ye, yt = cp.asnumpy(ye), cp.asnumpy(yt)
        ytp = np.concatenate([yt[c*ns+perm] for c in range(3)])
        self.assertLess(abs(ye-ytp).max()/abs(ytp).max(), 1e-12)
        self.assertLess(abs(base.mass_diagonal.sum()/3-2700*L*L*T)/(2700*L*L*T), 1e-13)

    def test_patch_mesh_conforming_and_exact_for_linear_fields(self):
        import cupy as cp
        L = .04; m = build_mesh(L, .0025, T, PATCHES)
        inv, vol, detmin = geometry(m); self.assertGreater(detmin, 0)
        self.assertLess(abs(vol.sum()-L*L*T)/(L*L*T), 1e-12)             # patch squares tile exactly
        r = np.hypot(m.points[:, 0], m.points[:, 1]); self.assertGreater(np.sum(abs(r-.0035) < 1e-12), 20)
        base, _, info = host_system(m, Material()); st = base.stiffness.storage; ns = len(m.points)
        A = np.random.default_rng(1).normal(size=(3, 3)); u = (m.points@A.T).T.ravel()
        y = cp.empty(3*ns); st._launch(cp.asarray(u), y, 1.); y = cp.asnumpy(y).reshape(3, ns)
        p = m.points; inner = ((p[:, 0] > 1e-9) & (p[:, 1] > 1e-9) & (p[:, 0] < L-1e-9) & (p[:, 1] < L-1e-9)
                               & (p[:, 2] > 1e-9) & (p[:, 2] < T-1e-9))
        self.assertLess(abs(y[:, inner]).max()/abs(y).max(), 1e-10)     # linear field: interior residual zero
        print(json.dumps(info))


if __name__ == '__main__':
    unittest.main()
