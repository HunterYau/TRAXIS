import unittest

from plate_recordings.core import burst, maps, np, split, voltage_label


class Splitting(unittest.TestCase):
    dt = 4.6e-9

    def test_pure_delay_gives_the_delayed_burst(self):
        h = np.zeros(20000); h[6999] = 2.; t = np.arange(400)*2e-7                   # pulse arrives at 7000 dt, doubled
        for f in (1e5, 3e5): np.testing.assert_allclose(split(h, self.dt, f, t), 2*burst(t-7000*self.dt, f), atol=1e-12)

    def test_same_as_driving_the_stepper_with_the_burst(self):
        """A small vibrating system stepped like the simulator (slot k = state at (k+1) dt), once with a pulse, once with the burst itself."""
        dt, f, n = 5e-8, 2e5, 4000; w, z = 2*np.pi*2.3e5, 2e4
        def step(drive):
            u = old = 0.; out = []
            for a in drive: u, old = (2*u-(1-z*dt)*old+dt*dt*(a*w*w-w*w*u))/(1+z*dt), u; out.append(u)
            return np.array(out)
        pulse = np.zeros(n); pulse[0] = 1.; direct = step(burst(np.arange(n)*dt, f)); mine = split(step(pulse), dt, f, (np.arange(n)+1)*dt)
        self.assertLess(abs(mine-direct).max()/abs(direct).max(), 1e-11)

    def test_voltage_scales_and_channels_stay_apart(self):
        h = np.random.default_rng(1).normal(size=(9000, 3)); t = np.arange(150)*2e-7; a = split(h, self.dt, 2e5, t)
        np.testing.assert_allclose(split(h, self.dt, 2e5, t, volts=7.), 7*a, rtol=1e-12); np.testing.assert_allclose(split(h[:, 1], self.dt, 2e5, t), a[:, 1], rtol=1e-12)

    def test_short_or_broken_runs_are_refused(self):
        with self.assertRaises(ValueError): split(np.zeros(1000), self.dt, 2e5, np.array([1e-5]))
        with self.assertRaises(ValueError): split(np.full(1000, np.nan), self.dt, 2e5, np.array([1e-6]))

    def test_later_samples_do_not_change_earlier_signal(self):
        h = np.random.default_rng(2).normal(size=9000); g = h.copy(); g[5000:] = 9.; t = np.arange(0, 5000*self.dt, 2e-7)
        np.testing.assert_array_equal(split(h, self.dt, 3e5, t), split(g, self.dt, 3e5, t))


class Voltage(unittest.TestCase):
    def test_label_says_reference_or_real(self):
        self.assertEqual(voltage_label(dict(burst=dict(voltage_peak_v=1., voltage_is_real=False))), 'normalized to 1 V peak')
        self.assertEqual(voltage_label(dict(burst=dict(voltage_peak_v=12.5, voltage_is_real=True))), 'real drive voltage 12.5 V peak')


class Maps(unittest.TestCase):
    def test_position_size_depth_and_orientation(self):
        m = maps([.5, .5, .003175], [dict(center_m=[.3, .15], diameter_m=.04, depth_m=.002)], 512); y, x = np.nonzero(m['footprint'])
        self.assertAlmostEqual((x.mean()+.5)*500/512, 300, delta=.5); self.assertAlmostEqual((y.mean()+.5)*500/512, 150, delta=.5)
        self.assertAlmostEqual(m['footprint'].sum()*(500/512)**2/(np.pi*400), 1, delta=.01); self.assertEqual(float(m['depth_mm'].max()), 2.); self.assertEqual(m['center'].sum(), 1)

    def test_healthy_is_empty_and_overlap_is_refused(self):
        self.assertEqual(maps([.5, .5, .003175], [], 64)['footprint'].sum(), 0)
        with self.assertRaises(ValueError): maps([.5, .5, .003175], [dict(center_m=[.3, .15], diameter_m=.04, depth_m=.002)]*2, 512)


if __name__ == '__main__': unittest.main()
