"""The dataset run profile (examples/q5_plate8_protocol.py): a+b+c+d+i+g with CD; the general default stays ME4 2x."""
import unittest

from examples import q5_plate8_protocol as P
from traxis.q5_solver import SolverConfig


class DatasetProfile(unittest.TestCase):
    def test_stack_and_cd(self):
        c = P.dataset_config()
        self.assertEqual((c.body_mass, c.deterministic_cg, c.constant_geometry, c.plate_precision, c.condensed_potential,
                          c.cuda_graph_steps, c.time_scheme), ('lumped', True, True, 'auto', True, 48, 'cd'))
        self.assertFalse(c.batched_transmitters or c.running_dft or c.legacy_reference)

    def test_same_as_default_stack_with_cd(self):
        self.assertEqual(P.dataset_config().as_dict(), SolverConfig(time_scheme='cd').as_dict())

    def test_general_default_unchanged(self):
        d = SolverConfig()
        self.assertEqual((d.time_scheme, d.me4_multiple), ('me4', 2))

    def test_existing_protocol_unchanged(self):
        self.assertEqual((P.RECORD_US, P.ANALYSIS_US, P.CUTS_US, P.RECIPROCITY_LIMIT), (450, 400, (350, 400, 450), 1e-5))
        self.assertEqual(P.FREQS, (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3))


if __name__ == '__main__':
    unittest.main()
