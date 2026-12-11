"""Packet-matched arrival metric (traxis.packet_arrival)."""
import unittest

import numpy as np

from traxis.packet_arrival import arrival_row, packet_matched_arrival

FC, DT = 250e3, 5e-9
T = np.arange(int(400e-6/DT))*DT


def packet(t0, a, cycles=5):
    """Hann-windowed tone burst centred at t0."""
    d = cycles/FC; x = (T-t0+d/2)/d; w = np.where((x >= 0) & (x <= 1), np.sin(np.pi*np.clip(x, 0, 1))**2, 0.)
    return a*w*np.sin(2*np.pi*FC*(T-t0))


class PacketArrival(unittest.TestCase):
    def test_equal_height_switch(self):
        """Two near-equal packets whose order flips between meshes: tallest-peak fails, packet-matched passes."""
        c = packet(100e-6, 1.0) + packet(160e-6, 1.0005) + packet(250e-6, .5)
        f = packet(100e-6+1e-9, 1.0005) + packet(160e-6, 1.0) + packet(250e-6, .5)
        r = arrival_row(T, c, f, FC)
        self.assertFalse(r['tallest_peak_pass']); self.assertGreater(abs(r['tallest_peak_difference_periods']), 10)
        self.assertTrue(r['packet_arrival_pass']); self.assertEqual(len(r['packet_pairs']), 3); self.assertEqual(r['packet_unmatched'], [])
        self.assertLess(r['packet_arrival_max_periods'], .01)

    def test_uniform_shift_fails(self):
        s = .1/FC; c = packet(100e-6+s, 1.) + packet(200e-6+s, .6); f = packet(100e-6, 1.) + packet(200e-6, .6)
        r = packet_matched_arrival(T, c, f, FC)
        self.assertFalse(r['packet_arrival_pass']); self.assertAlmostEqual(r['packet_arrival_max_periods'], .1, delta=.01)

    def test_missing_packet_fails(self):
        c = packet(100e-6, 1.); f = packet(100e-6, 1.) + packet(220e-6, .5)
        r = packet_matched_arrival(T, c, f, FC)
        self.assertFalse(r['packet_arrival_pass']); self.assertEqual(len(r['packet_unmatched']), 1)
        self.assertEqual(r['packet_unmatched'][0]['signal'], 'fine')

    def test_near_threshold_packet_pairs(self):
        """A packet at 11 % on one mesh and 9 % on the other is still matched (partner level 5 %)."""
        c = packet(100e-6, 1.) + packet(200e-6, .11); f = packet(100e-6, 1.) + packet(200e-6, .09)
        r = packet_matched_arrival(T, c, f, FC)
        self.assertTrue(r['packet_arrival_pass']); self.assertEqual(len(r['packet_pairs']), 2)


if __name__ == '__main__':
    unittest.main()
