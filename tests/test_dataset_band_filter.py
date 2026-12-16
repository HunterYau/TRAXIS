import unittest

import numpy as np

from examples.dataset_2d_proof_v2 import band, band_weight


class BandFilterTest(unittest.TestCase):
    def test_weights(self):
        f = np.array([0, 10e3, 20e3, 25e3, 30e3, 100e3, 450e3, 475e3, 500e3, 600e3])
        np.testing.assert_allclose(band_weight(f), [0, 0, 0, .5, 1, 1, 1, .5, 0, 0], atol=1e-12)
        g = np.linspace(0, 600e3, 600001); w = band_weight(g)
        self.assertLess(np.abs(np.diff(w)).max(), 2e-4)            # continuous (smooth cosine ramps)
        self.assertTrue(np.all((w >= 0) & (w <= 1)))

    def test_band_passes_in_band_and_removes_out_of_band(self):
        dt = 1e-7; t = np.arange(20000)*dt; win = np.sin(np.pi*t/t[-1])**2
        inband = win*np.sin(2*np.pi*150e3*t); low = win*np.sin(2*np.pi*5e3*t)
        self.assertLess(np.abs(band(inband, dt)-inband).max(), 1e-6)
        self.assertLess(np.abs(band(low, dt)).max(), 1e-3*np.abs(low).max())


if __name__ == '__main__':
    unittest.main()
