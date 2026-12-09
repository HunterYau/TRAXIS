"""PZT-to-Q5-host coupling checks on a small coupon (seconds; < 1 GB)."""
import json
import unittest
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from traxis.config import Material, Plate
from traxis.gpu_tensor import make_layout
from traxis.piezoelectric import PiezoMaterial, read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.pzt_slab import attach_spectral_disk, spectral_disk_mesh

ROOT = Path(__file__).resolve().parents[1]
PM = PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
GEOM = DiskGeometry((.0101, .0097), .0035, .0002, 'top', 1)     # off-node centre on purpose


def layout():
    return make_layout(Plate(.02, .02, .003175), (8, 8, 2), 5)


def rigid_fields(lay, att):
    """Translation x/y/z, rotation about z and x, on host nodes and free body DOFs."""
    ns = lay.screen['scalar_dofs']; host = np.asarray(lay.points()); n = len(att.points_m)
    def field(x):
        return [np.c_[np.ones(len(x)), 0*x[:, 0], 0*x[:, 0]], np.c_[0*x[:, 0], np.ones(len(x)), 0*x[:, 0]],
                np.c_[0*x[:, 0], 0*x[:, 0], np.ones(len(x))], np.c_[-x[:, 1], x[:, 0], 0*x[:, 0]],
                np.c_[0*x[:, 0], -x[:, 2], x[:, 1]]]
    out = []
    for fh, fb in zip(field(host), field(att.points_m)):
        v = np.zeros(len(att.indices)); hmask = att.indices < 3*ns
        hid = att.indices[hmask]; v[hmask] = fh[hid % ns, hid//ns]
        f = att.free_body_dofs; v[~hmask] = fb[f % n, f//n]
        out.append(v)
    return out


class Coupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lay = layout()
        global MASS
        from traxis.gpu_tensor import mass_diagonal
        MASS = mass_diagonal(cls.lay, Material())
        # Linear-tet bodies are retired (validation step (a)); the Q5 hex body is the production PZT.
        cls.bodies = {'Q5 side1': attach_spectral_disk(cls.lay, PM, GEOM, electrical='open', order=5, side_cells=1),
                      'Q5 side2': attach_spectral_disk(cls.lay, PM, GEOM, electrical='open', order=5, side_cells=2)}

    def test_q5_disk_boundary_on_circle(self):
        for side in (1, 2):
            m = spectral_disk_mesh(GEOM, order=5, side_cells=side)
            r = np.hypot(m.points_m[:, 0], m.points_m[:, 1])
            self.assertLess(abs(r.max()-GEOM.radius_m), 1e-15)
        self.assertLess(abs(self.bodies['Q5 side1'].report['volume_relative_error']), 1e-6)
        self.assertLess(abs(self.bodies['Q5 side2'].report['volume_relative_error']), 1e-6)

    def test_tie_reproduces_affine_host_fields(self):
        rng = np.random.default_rng(1); A = rng.normal(size=(3, 3)); b = rng.normal(size=3)
        ns = self.lay.screen['scalar_dofs']; host = np.asarray(self.lay.points())
        for name, att in self.bodies.items():
            n = len(att.points_m); v = np.zeros(len(att.indices)); hmask = att.indices < 3*ns
            hid = att.indices[hmask]; v[hmask] = (host[hid % ns]@A.T+b)[np.arange(len(hid)), hid//ns]
            body = (att.transform@v).reshape(3, n).T            # component-major body DOFs
            contact = np.flatnonzero(abs(att.points_m[:, 2]-self.lay.plate.thickness_m) < 1e-12)
            exact = att.points_m[contact]@A.T+b
            self.assertLess(abs(body[contact]-exact).max(), 1e-12*abs(exact).max(), name)

    def test_rigid_motion_gives_zero_body_force_and_charge(self):
        for name, att in self.bodies.items():
            q = np.random.default_rng(2).normal(size=len(att.indices)); ref = np.linalg.norm(att.stiffness@q)/np.linalg.norm(q)
            for v in rigid_fields(self.lay, att):
                self.assertLess(np.linalg.norm(att.stiffness@v)/np.linalg.norm(v)/ref, 1e-10, name)
                self.assertLess(abs(att.coupling@v)/np.linalg.norm(att.coupling)/np.linalg.norm(v), 1e-10, name)

    def test_projected_operators_symmetric_positive(self):
        for name, att in self.bodies.items():
            for m in (att.stiffness, att.mass):
                self.assertLess(abs(m-m.T).max(), 1e-12*abs(m).max(), name)
            # Body mass alone is only PSD (more host face columns than body face nodes); the
            # coupled patch mass (host GLL diagonal + T'MT) must be positive definite.
            ev = np.linalg.eigvalsh(att.mass); self.assertGreater(ev.min(), -1e-12*ev.max(), name)
            hm = att.indices < self.lay.screen['vector_dofs']
            host = np.zeros(len(att.indices)); host[hm] = MASS[att.indices[hm]]
            self.assertGreater(np.linalg.eigvalsh(att.mass+np.diag(host)).min(), 0, name)


class CoupledCD(unittest.TestCase):
    def test_energy_conserved_after_voltage_pulse(self):
        """Undamped global CD with a Q5 actuator (voltage) and a Q5 receiver (open)."""
        from traxis.gpu_pzt_body import couple_gpu_bodies
        from traxis.gpu_tensor import build_gpu_tensor
        from traxis.pzt_slab import SlabRun
        lay = make_layout(Plate(.03, .02, .003175), (12, 8, 2), 5)
        a = attach_spectral_disk(lay, PM, DiskGeometry((.0075, .01), .0035, .0002, 'top', 1), electrical='voltage',
                                 order=5, side_cells=1)
        r = attach_spectral_disk(lay, PM, DiskGeometry((.0225, .01), .0035, .0002, 'top', 1), first_dof=a.next_dof,
                                 electrical='open', order=5, side_cells=1)
        sys = couple_gpu_bodies(build_gpu_tensor(lay, Material()), [a, r], max_workspace_mib=2048)
        run = SlabRun(sys, np.zeros(lay.screen['vector_dofs']), .9*sys.stable_dt_s, actuator=a, receivers=[r])
        pulse = np.r_[np.hanning(40)[1:-1], np.zeros(1)]
        out = run.run(pulse, 1500, energy_every=50)
        e = out.energy[2:]                                      # after the pulse has ended (step 39)
        self.assertGreater(e.min(), 0)
        print(f'energy drift {(e.max()-e.min())/e.mean():.2e}')
        self.assertLess((e.max()-e.min())/e.mean(), 1e-9)
        self.assertGreater(abs(out.volt).max(), 0)


if __name__ == '__main__':
    unittest.main()
