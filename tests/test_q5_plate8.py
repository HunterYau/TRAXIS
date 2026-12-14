"""traxis.q5_plate8 + examples.q5_plate8_stage_a on a small 150 x 150 mm copy of the 8-PZT layout (same patches, bodies,
bond and mesh size; PZTs at 15 / 75 / 135 mm, test recess at (45, 105) mm): the Stage A checks must pass and the GPU
build must give a stable ME4 2x engine. Thresholds: geometric 1e-9 m, operators 1e-12 (as Stage A)."""
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

warnings.filterwarnings('ignore')
SMALL = {'P1': (.015, .015), 'P2': (.075, .015), 'P3': (.135, .015), 'P4': (.135, .075),
         'P5': (.135, .135), 'P6': (.075, .135), 'P7': (.015, .135), 'P8': (.015, .075)}


def small(stack):
    from traxis import q5_plate8 as Q
    stack.enter_context(mock.patch.multiple(Q, LX=.15, LY=.15, PZT_CENTERS=SMALL, CENTER=np.array([.075, .075]),
                                            RECESS_TEST=dict(Q.RECESS_TEST, center_m=(.045, .105))))
    return Q


class Plate8Small(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from contextlib import ExitStack
        from examples import q5_plate8_stage_a as S
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); d = Path(cls.tmp.name); cls.S = S
        cls.stack = ExitStack(); cls.Q = small(cls.stack)
        cls.stack.enter_context(mock.patch.multiple(S, OUT=d/'out', DOCS=d/'docs'))
        cls.docs = d/'docs'

    @classmethod
    def tearDownClass(cls):
        cls.stack.close(); cls.tmp.cleanup()

    def _load(self, name):
        return json.loads((self.docs/f'{name}.json').read_text(encoding='utf-8'))

    def test_permutations(self):
        self.assertEqual(self.Q.pzt_permutation('rot90'), {'P1': 'P3', 'P2': 'P4', 'P3': 'P5', 'P4': 'P6', 'P5': 'P7', 'P6': 'P8', 'P7': 'P1', 'P8': 'P2'})
        self.assertEqual(self.Q.pzt_permutation('mirror x=250')['P1'], 'P3')
        self.assertEqual(self.Q.pzt_permutation('mirror diagonal y=x')['P2'], 'P8')

    def test_symmetry(self):
        self.S.stage_symmetry(); r = self._load('symmetry')
        self.assertTrue(r['pass_'], r['failures']); self.assertEqual(len(r['ops']), 8)

    def test_match(self):
        self.S.stage_match(); r = self._load('match')
        self.assertTrue(r['defect_vs_healthy_shared']['pass_'], r['defect_vs_healthy_shared']['differences'])
        self.assertTrue(r['shared_vs_symmetric_healthy']['pass_'])
        self.assertGreater(r['defect_vs_healthy_shared']['recess_elements']['count'], 0)

    def test_half(self):
        self.S.stage_half(); r = self._load('half')
        self.assertTrue(r['half_model']['pass_']); self.assertEqual(r['mirror_x250']['elements_crossing'], 0)
        self.assertGreater(r['diagonal_y_eq_x']['elements_crossing'], 0)
        self.assertEqual([p['quadrant'] for p in r['half_model']['pzts']], ['full', 'half', 'half', 'full', 'full'])

    def test_gpu_engine(self):
        """Full-plate GPU build: no symmetry constraint, P-order channels, ME4 2x within the guard, a short impulse run is finite."""
        from traxis.q5_plate8 import build_cpu, engine_receivers, host_and_solver
        b = build_cpu('healthy', 'full', 'P2'); self.assertFalse(b.fixed.any())
        solver, info = host_and_solver(b)
        rec, ids = engine_receivers(b); self.assertEqual(ids, ['P1', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P2'])
        imp = np.zeros(200); imp[0] = 1.
        r = solver.run(4.6118600513066685e-09, imp, 200, actuator=1, receivers=rec)
        self.assertTrue(np.isfinite(r.volt).all()); self.assertGreater(abs(r.volt).max(), 0)
        self.assertLess(r.dt, r.metadata['solver']['stable_steps_s']['limit_s'])


    def test_stage_gpu(self):
        """The Stage A GPU build stage itself (both frames): stable steps, check 3a fields, run buffers allocated."""
        for frame, tx, name in (('half-x250', 'P2', 'gpu-half'), ('full', 'P1', 'gpu')):
            self.S.stage_gpu(frame, tx); r = self._load(name)
            c = r['dt0']['check_3a']; self.assertEqual(c['fraction'], .9)
            self.assertAlmostEqual(c['allowed_dt_s'], .9*c['me4_stability_limit_s'], delta=1e-21)
            self.assertEqual(r['receivers_engine_order'][-1], tx); self.assertGreater(r['memory']['peak_rss_bytes'], 0)



class StageBHelpers(unittest.TestCase):
    """examples.q5_plate8_stage_b: cut slot counts and the reciprocity pair map (no GPU)."""

    def test_cut_slots(self):
        from examples import q5_plate8_stage_b as B
        self.assertEqual([B.n_me4(L) for L in B.CUTS_US], [37946, 43367, 48788])
        self.assertEqual(B.steps0(450), 97575)

    def test_reciprocity_pairs(self):
        import math
        from examples import q5_plate8_stage_b as B
        from traxis.q5_plate8 import PZT_CENTERS as C
        pairs = B.reciprocity_pairs(); self.assertEqual(len(pairs), 16)
        for q in pairs:      # the mapped channels have the same transmitter-receiver distance as the physical pair
            d = math.dist(C[q['corner']], C[q['mid']])
            self.assertAlmostEqual(math.dist(C['P1'], C[q['p1_run_channel']]), d, places=12)
            self.assertAlmostEqual(math.dist(C['P2'], C[q['p2_run_channel']]), d, places=12)
        q = next(q for q in pairs if (q['corner'], q['mid']) == ('P3', 'P2')); self.assertEqual(q['p1_run_channel'], 'P8')


if __name__ == '__main__':
    unittest.main()
