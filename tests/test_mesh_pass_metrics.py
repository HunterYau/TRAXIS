import unittest

import numpy as np

from traxis.mesh_pass_metrics import (analytical_group_velocity, compare, defect_induced, e1_arrival,
                                      first_edge_reflection_s, windowed_errors)


def burst(t, fc, center, cycles=5, amplitude=1.):
    T = cycles/fc; s = t-(center-T/2); inside = (s >= 0) & (s <= T)
    return amplitude*np.where(inside, np.sin(np.pi*s/T)**2*np.sin(2*np.pi*fc*s), 0.)


class PassMetricTests(unittest.TestCase):
    fc = 200e3
    t = np.arange(0, 200e-6, 5.95238e-9)

    def test_known_delay_gives_arrival_and_phase(self):
        for delay in (0., 10e-9, 100e-9):
            with self.subTest(delay=delay):
                fine = burst(self.t, self.fc, 50e-6); coarse = burst(self.t, self.fc, 50e-6+delay)
                row = compare(self.t, coarse, fine, self.fc, 120e-6)
                self.assertAlmostEqual(row['arrival_difference_periods'], delay*self.fc, delta=2e-9*self.fc)
                # Pure delay: phase difference = 2 pi fc delay -> delay*fc carrier periods.
                self.assertAlmostEqual(row['phase_periods'], delay*self.fc, delta=.1*delay*self.fc+1e-6)
                self.assertEqual(row['arrival_pass'], delay*self.fc < .05)

    def test_amplitude_error_is_envelope_not_phase(self):
        fine = burst(self.t, self.fc, 50e-6); row = compare(self.t, 1.01*fine, fine, self.fc, 120e-6)
        self.assertAlmostEqual(row['envelope_relative'], .01, places=6)
        self.assertLess(row['phase_periods'], 1e-9)
        self.assertTrue(row['windowed_pass'])

    def test_late_reflection_excluded_but_counts_in_raw_l2(self):
        fine = burst(self.t, self.fc, 50e-6); coarse = fine+burst(self.t, self.fc, 150e-6)
        row = compare(self.t, coarse, fine, self.fc, 110e-6)
        self.assertLess(row['envelope_relative'], 1e-9)
        self.assertGreater(row['raw_l2_relative'], .9)

    def test_direct_packet_outside_window_is_not_applicable(self):
        fine = burst(self.t, self.fc, 100e-6); row = compare(self.t, fine, fine, self.fc, 90e-6)
        self.assertFalse(row['direct_packet_inside_window']); self.assertIsNone(row['windowed_pass'])

    def test_first_edge_reflection_geometry(self):
        v = analytical_group_velocity(50000, 'S0')
        self.assertAlmostEqual(v, 5345.697137329789)
        # Actuator (150,250) mm -> observer (300,250) mm: nearest image via x=0 edge, 450 mm.
        self.assertAlmostEqual(first_edge_reflection_s((.15, .25), (.30, .25), (.5, .5), 1000.), .45/1000.)
        self.assertAlmostEqual(first_edge_reflection_s((.15, .25), (.35, .25), (.5, .5), 1000., source_radius_m=.0035), .4965/1000.)

    def test_defect_induced_unavailable_without_healthy(self):
        self.assertEqual(defect_induced(self.t, 0, None, 0, None, self.fc, 1e-4)['status'], 'unavailable')
        d = burst(self.t, self.fc, 50e-6); h = .5*d
        self.assertEqual(defect_induced(self.t, d, h, d, h, self.fc, 120e-6)['status'], 'computed')


if __name__ == '__main__':
    unittest.main()
