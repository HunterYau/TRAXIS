"""traxis.q5_force_source (new, off by default): prescribed radial body-force source on the bare Q5 plate. Small GPU tests
on a 30 x 12 x 2 mm half plate. Thresholds fixed before the first run:
  wiring: fused/graph path vs a plain CuPy central-difference loop on the deterministic host operator (FP64 plate kernel,
          general geometry; only summation order differs): max |difference| <= 1e-9 x max |u|, with frame damping on;
  S0 purity: mid-plane-symmetric source on a mid-plane-symmetric mesh: |uz_top + uz_bottom| and |ux_top - ux_bottom|
          (the A0 parts) <= 1e-9 x the peak of the same component (FP64 plate kernel);
  off by default: the default solver modules do not import it."""
import unittest
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
LX, LY, H, T = .030, .012, .003, .002
SRC, RAD, STEPS = (.012, 0.), .004, 240


def node(mesh, x, y, z):
    k = int(np.argmin(np.linalg.norm(mesh.points-np.array([x, y, z]), axis=1)))
    if np.linalg.norm(mesh.points[k]-np.array([x, y, z])) > 1e-12: raise ValueError('probe is not a node')
    return k


class ForceSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from traxis.config import Material
        from traxis.layout_slab import build_mesh, frame_eta, host_system
        cls.mesh = build_mesh(LX, LY, H, T); cls.mat = Material()
        cls.base, cls.fixed, cls.info = host_system(cls.mesh, cls.mat, deterministic=True, power_iterations=80)
        cls.eta = frame_eta(cls.mesh.points, LX, LY, .006)
        cls.probes = [node(cls.mesh, x, 0., z) for x in (.024, .006) for z in (T, 0.)]

    def solver(self, **kw):
        from traxis.q5_force_source import PlateForceSolver
        from traxis.q5_solver import SolverConfig
        cfg = SolverConfig(time_scheme='cd', plate_precision='fp64', constant_geometry=False, **kw)
        return PlateForceSolver(cfg, self.mesh, self.mat, self.base, self.fixed, self.eta)

    def force(self):
        from traxis.q5_force_source import radial_disc_force
        return radial_disc_force(self.mesh, self.base.mass_diagonal, self.fixed, SRC, RAD)

    def test_wiring_matches_plain_loop(self):
        import cupy as cp
        idx, w = self.force(); dt = .8*self.base.stable_dt_s; sig = np.hanning(40)
        st = self.base.stiffness.storage; n = 3*len(self.mesh.points)
        D = cp.asarray(self.base.mass_diagonal); keep = cp.asarray((~self.fixed).astype(float)); c = cp.asarray(self.eta*dt/2)
        f = cp.zeros(n); f[cp.asarray(idx)] = cp.asarray(w); u = cp.zeros(n); uo = cp.zeros(n); Ku = cp.empty(n); ref = []
        for k in range(STEPS):
            st._launch(u, Ku, 1.); r = -Ku+f*(sig[k] if k < len(sig) else 0.)
            un = (2*u-(1-c)*uo+dt*dt*r/D)/(1+c)*keep; uo, u = u, un
            ref.append(cp.asnumpy(cp.stack([u[self.probes], u[len(self.mesh.points)+cp.asarray(self.probes)], u[2*len(self.mesh.points)+cp.asarray(self.probes)]])))
        ref = np.array(ref)
        for graph in (0, 6):
            out = self.solver().run(dt, idx, w, sig, STEPS, probes=self.probes, graph=graph)
            err = np.abs(out.disp-ref).max()/np.abs(ref).max()
            self.assertLess(err, 1e-9, f'graph {graph}: {err:.2e}')
            self.assertGreater(np.abs(ref).max(), 0.)

    def test_source_is_symmetric_s0(self):
        idx, w = self.force(); dt = .8*self.base.stable_dt_s; sig = np.hanning(40)
        out = self.solver().run(dt, idx, w, sig, STEPS, probes=self.probes, graph=0, damping=False)
        d = out.disp                                                    # (steps, 3, P): P = [x .024 top, bottom, x .006 top, bottom]
        for a, b in ((0, 1), (2, 3)):
            ux_a0 = np.abs(d[:, 0, a]-d[:, 0, b]).max()/np.abs(d[:, 0, a]).max()
            uz_a0 = np.abs(d[:, 2, a]+d[:, 2, b]).max()/np.abs(d[:, 2, a]).max()
            self.assertLess(ux_a0, 1e-9); self.assertLess(uz_a0, 1e-9)
            self.assertGreater(np.abs(d[:, 0, a]).max(), 0.)

    def test_off_by_default(self):
        root = Path(__file__).resolve().parents[1]/'traxis'
        for name in ('q5_solver.py', 'q5_engine.py', 'q5_fast_ops.py', 'layout_slab.py'):
            self.assertNotIn('q5_force_source', (root/name).read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
