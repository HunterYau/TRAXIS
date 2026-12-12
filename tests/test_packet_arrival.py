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


S, SEP = 1.5/FC, 21.16e-6


def bumps(a2, shift=0.):
    """Known envelope: two Gaussian bumps on a carrier (used with prefiltered=True); a2 sets the dip ratio."""
    E = np.exp(-.5*((T-100e-6-shift)/S)**2) + a2*np.exp(-.5*((T-100e-6-SEP-shift)/S)**2)
    return E*np.sin(2*np.pi*FC*(T-shift))


class AmbiguousSplit(unittest.TestCase):
    """Rule 2 (2026-12-11): splits with dip ratio 0.475-0.525 on either signal are matched by individual peaks."""

    def test_knife_edge_split(self):
        c, f = bumps(.73), bumps(.67)                       # dip ratio ~0.49 (split) vs ~0.51 (merged)
        old = packet_matched_arrival(T, c, f, FC, prefiltered=True, ambiguous_split=False)
        self.assertFalse(old['packet_arrival_pass']); self.assertEqual(len(old['packet_unmatched']), 1)
        new = packet_matched_arrival(T, c, f, FC, prefiltered=True)
        ratios = sorted(x['dip_ratio'] for x in new['ambiguous_splits'])
        self.assertTrue(any(.475 <= r < .5 for r in ratios) and any(.5 < r <= .525 for r in ratios))
        self.assertTrue(new['packet_arrival_pass']); self.assertEqual(new['packet_unmatched'], [])
        self.assertEqual(len(new['packet_pairs']), 2); self.assertTrue(all(p['individual_peaks'] for p in new['packet_pairs']))

    def test_ambiguous_but_shifted_fails(self):
        s = .1/FC; new = packet_matched_arrival(T, bumps(.73, s), bumps(.67), FC, prefiltered=True)
        self.assertFalse(new['packet_arrival_pass']); self.assertAlmostEqual(new['packet_arrival_max_periods'], .1, delta=.01)

    def test_clear_split_unchanged(self):
        """No ratio in the band: rule 2 changes nothing."""
        c, f = bumps(.30), bumps(.31)
        old = packet_matched_arrival(T, c, f, FC, prefiltered=True, ambiguous_split=False)
        new = packet_matched_arrival(T, c, f, FC, prefiltered=True)
        self.assertEqual(new['ambiguous_splits'], []); self.assertEqual(old['packet_pairs'], new['packet_pairs'])
        self.assertEqual(old['packet_arrival_pass'], new['packet_arrival_pass'])

    def test_limit_parameter(self):
        """Tighter limit (speedup budget 0.005 periods) is applied to the same matched pairs."""
        s = .01/FC; c, f = bumps(.3, s), bumps(.3)
        self.assertTrue(packet_matched_arrival(T, c, f, FC, prefiltered=True)['packet_arrival_pass'])
        self.assertFalse(packet_matched_arrival(T, c, f, FC, prefiltered=True, limit_periods=.005)['packet_arrival_pass'])


if __name__ == '__main__':
    unittest.main()
