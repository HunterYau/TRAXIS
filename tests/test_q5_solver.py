"""Adopted solver defaults (traxis.q5_solver): defaults, plate-precision rule, CLI, legacy mode, wiring to the engine."""
import argparse
import math
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
STEPS = 150


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_adopted_stack(self):
        from traxis.q5_solver import SolverConfig
        c = SolverConfig()
        self.assertEqual((c.body_mass, c.deterministic_cg, c.constant_geometry, c.plate_precision, c.condensed_potential, c.cuda_graph_steps,
                          c.time_scheme, c.me4_multiple), ('lumped', True, True, 'auto', True, 48, 'me4', 2))
        self.assertFalse(c.batched_transmitters); self.assertFalse(c.running_dft); self.assertFalse(c.legacy_reference)

    def test_legacy_config(self):
        from traxis.q5_solver import SolverConfig
        c = SolverConfig.legacy()
        self.assertEqual((c.body_mass, c.deterministic_cg, c.constant_geometry, c.plate_precision, c.condensed_potential, c.cuda_graph_steps,
                          c.time_scheme, c.me4_multiple, c.legacy_reference), ('consistent', False, False, 'fp64', False, 0, 'cd', 1, True))

    def test_precision_rule(self):
        from traxis.q5_solver import resolve_plate_precision
        g = lambda cc, name='GPU': dict(name=name, compute_capability=list(cc))
        self.assertEqual(resolve_plate_precision('auto', g((8, 6), 'NVIDIA GeForce RTX 3060 Ti'))[0], 'fp32')
        for cc in ((9, 0), (8, 0), (7, 0), (10, 0)): self.assertEqual(resolve_plate_precision('auto', g(cc))[0], 'fp64', cc)
        for cc in ((8, 9), (8, 6), (7, 5), (12, 0)): self.assertEqual(resolve_plate_precision('auto', g(cc))[0], 'fp32', cc)
        self.assertEqual(resolve_plate_precision('fp64', g((8, 6)))[0], 'fp64'); self.assertEqual(resolve_plate_precision('fp32', g((9, 0)))[0], 'fp32')
        with self.assertRaises(ValueError): resolve_plate_precision('fp16', g((8, 6)))

    def test_cli(self):
        from traxis.q5_solver import add_solver_arguments, config_from_args
        ap = add_solver_arguments(argparse.ArgumentParser())
        c = config_from_args(ap.parse_args([])); self.assertEqual(c.plate_precision, 'auto'); self.assertFalse(c.legacy_reference)
        c = config_from_args(ap.parse_args(['--plate-precision', 'fp64', '--running-dft'])); self.assertEqual(c.plate_precision, 'fp64'); self.assertTrue(c.running_dft)
        self.assertTrue(config_from_args(ap.parse_args(['--legacy-reference'])).legacy_reference)
        with self.assertRaises(SystemExit): config_from_args(ap.parse_args(['--legacy-reference', '--plate-precision', 'fp32']))

    def test_git_commit(self):
        from traxis.q5_solver import git_commit
        g = git_commit(); self.assertEqual(len(g['commit']), 40); self.assertIn('dirty', g)


class SolverGPUTests(unittest.TestCase):
    def setUp(self):
        from tests.test_q5_fast_ops import _small
        self._small = _small

    def system(self, lumped):
        mesh, hm, base, fixed, bodies = self._small(lumped=lumped)
        eta = np.zeros(3*len(mesh.points)); dt = .9*base.stable_dt_s*.3; imp = np.zeros(STEPS); imp[0] = 1.
        return mesh, hm, base, fixed, bodies, eta, dt, imp

    def test_default_equals_engine_stack_bitwise(self):
        from traxis.q5_engine import Engine
        from traxis.q5_fast_ops import FastSlab, plate_storage
        from traxis.q5_solver import CoupledSolver, SolverConfig
        for prec in ('fp32', 'fp64'):
            mesh, hm, base, fixed, bodies, eta, dt, imp = self.system(True)
            s = CoupledSolver(SolverConfig(plate_precision=prec), base, fixed, bodies, eta, mesh=mesh, material=hm, defect=True)
            r = s.run(dt, imp, STEPS, actuator=0, receivers=(1, 0), probes=np.array([0, 5, 17]), residual_check_every=50)
            mesh, hm, base, fixed, bodies, eta, dt, imp = self.system(True)
            st = plate_storage(mesh, hm, defect=True, affine=True, fp32=prec == 'fp32')
            e = Engine(FastSlab(base, fixed, bodies, eta, iterations=(50, 64), det_cg=True, plate=st), bodies, condensed=True, scheme='me4')
            n2 = math.ceil(STEPS/2); i2 = np.zeros(n2); i2[0] = 1.
            o = e.member(e.run(2*dt, i2, n2, probes=np.array([0, 5, 17]), graph=48, residual_check_every=50, log=None), 0)
            self.assertTrue(np.array_equal(r.disp, o.disp) and np.array_equal(r.volt, o.volt), prec)
            m = r.metadata['solver']
            self.assertEqual(m['plate_precision_used'], prec); self.assertEqual((r.dt, r.steps), (2*dt, n2))
            self.assertFalse(m['batched_transmitters']); self.assertFalse(m['running_dft']); self.assertEqual(m['path'], 'q5_engine.Engine')
            self.assertEqual(m['plate']['arithmetic'], prec); self.assertEqual(len(r.metadata['git']['commit']), 40)

    def test_legacy_equals_sparse_coupled_slab(self):
        from traxis.q5_solver import CoupledSolver, SolverConfig
        from traxis.sparse_pzt import SparseCoupledSlab
        mesh, hm, base, fixed, bodies, eta, dt, imp = self.system(False)
        r = CoupledSolver(SolverConfig.legacy(), base, fixed, bodies, eta).run(dt, imp, STEPS, probes=np.array([0, 5, 17]), residual_check_every=50)
        mesh, hm, base, fixed, bodies, eta, dt, imp = self.system(False)
        o = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64)).run(dt, imp, STEPS, actuator=0, receivers=(1, 0),
                                                                                 probes=np.array([0, 5, 17]), residual_check_every=50, log=lambda s: None)
        # the reference path uses atomic dot products in its body CG: not run-to-run bitwise (round (a): ~1e-13)
        for k in ('disp', 'volt'): self.assertLess(abs(getattr(r, k)-getattr(o, k)).max()/abs(getattr(o, k)).max(), 1e-10, k)
        self.assertTrue(r.metadata['solver']['legacy_reference']); self.assertEqual(r.metadata['solver']['plate_precision_used'], 'fp64')
        self.assertEqual(r.dt, dt)

    def test_h_j_off_guards(self):
        from traxis.q5_solver import CoupledSolver, SolverConfig
        mesh, hm, base, fixed, bodies, eta, dt, imp = self.system(True)
        s = CoupledSolver(SolverConfig(), base, fixed, bodies, eta, mesh=mesh, material=hm, defect=True)
        with self.assertRaises(ValueError): s.run(dt, imp, STEPS, actuators=(0, 1))
        with self.assertRaises(ValueError): s.run(dt, imp, STEPS, dft=dict(dofs=[0], bins=[1]))
        with self.assertRaises(ValueError): s.run(20*dt, imp, STEPS)                      # ME4 2x above the stability limit
        with self.assertRaises(ValueError): CoupledSolver(SolverConfig(), *self.system(False)[2:6], mesh=self.system(False)[0], material=None)


if __name__ == '__main__':
    unittest.main()
