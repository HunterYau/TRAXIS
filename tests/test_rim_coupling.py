"""Schur/Woodbury PZT coupling vs the dense couple_gpu_bodies path (quarter slab, < 1 min)."""
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
from traxis.config import Material
from traxis.pzt_receiver import DiskGeometry
from traxis.rim_patch import (CoupledSlab, attach_body, body_blocks, build_mesh, host_system,
                              top_face_locator)
from examples.q5_pzt_refinement import material

TH = .003175


def setup(patches=()):
    pm = material(); m = build_mesh(.03, .0025, TH, patches); base, fixed, info = host_system(m, Material())
    loc = top_face_locator(m); ga = DiskGeometry((0., 0.), .0035, .0002, 'top', 1); gr = DiskGeometry((.02, 0.), .0035, .0002, 'top', 1)
    return pm, m, base, fixed, loc, ga, gr


class Coupling(unittest.TestCase):
    def test_matches_dense_coupling_and_conserves_energy(self):
        from traxis.gpu_pzt_body import couple_gpu_bodies
        from traxis.pzt_slab import SlabRun
        pm, m, base, fixed, loc, ga, gr = setup([dict(c=(0., 0.), R=.0035, P=.005, n_in=1, n_out=1),
                                                  dict(c=(.02, 0.), R=.0035, P=.005, n_in=1, n_out=1)])
        nh = 3*len(m.points); probes = np.array([int(np.argmin(np.linalg.norm(m.points-[0., .0125, TH], axis=1)))])
        a = attach_body(m, loc, fixed, pm, ga, 'quarter', first_dof=nh, electrical='voltage')
        r = attach_body(m, loc, fixed, pm, gr, 'half', first_dof=a.next_dof, electrical='open')
        dense = couple_gpu_bodies(base, [a, r], max_workspace_mib=4000)
        new = CoupledSlab(base, fixed, [body_blocks(m, loc, fixed, pm, ga, 'quarter', electrical='voltage'),
                                         body_blocks(m, loc, fixed, pm, gr, 'half', electrical='open')], np.zeros(nh))
        dt = .9*min(dense.stable_dt_s, new.stable_dt()); pulse = np.r_[np.hanning(30)[1:-1]]
        ref = SlabRun(dense, np.zeros(nh), dt, actuator=a, receivers=[r], probes=(probes[:, None], np.ones((1, 1))),
                      fixed=fixed).run(pulse, 800)
        out = new.run(dt, pulse, 800, probes=probes, energy_every=40)
        self.assertLess(abs(out.disp-ref.disp).max()/abs(ref.disp).max(), 1e-9)
        self.assertLess(abs(out.volt-ref.volt).max()/abs(ref.volt).max(), 1e-9)
        e = out.energy[1:]; self.assertLess((e.max()-e.min())/e.mean(), 1e-9)
        print('stable dt dense bound / power', dense.stable_dt_s, new.stable_dt(), 'energy drift', (e.max()-e.min())/e.mean())


if __name__ == '__main__':
    unittest.main()
