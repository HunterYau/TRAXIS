import math
import unittest

from plate_recordings.core import burst, load_config, np
from plate_recordings.speeds import MODES, Speeds, entries, first_packet, table

M = dict(young_pa=68.9e9, poisson=.33, density_kg_m3=2700.); H = 3.175e-3; F = (100000, 150000, 200000, 250000, 300000)


class WaveSpeeds(unittest.TestCase):
    def test_agrees_with_the_other_module_where_it_works(self):
        from traxis.config import Material
        from traxis.dispersion import mode_velocity
        T = table(M, H, F)
        for m in MODES:
            for f in F[:3]:
                v = mode_velocity(f, H, m, Material()); self.assertAlmostEqual(T[m][str(f)]['phase_m_s']/v.phase_m_s, 1, delta=1e-7); self.assertAlmostEqual(T[m][str(f)]['group_m_s']/v.group_m_s, 1, delta=1e-5)

    def test_thin_plate_limits(self):
        """At low frequency S0 moves at sqrt(E/(rho(1-nu^2))), and A0's burst twice as fast as its waves."""
        s = Speeds(M['young_pa'], M['poisson'], M['density_kg_m3'], H); self.assertAlmostEqual(s.at('S0', 5000)['phase_m_s']/math.sqrt(68.9e9/2700/(1-.33**2)), 1, delta=1e-4); a = s.at('A0', 1000); self.assertAlmostEqual(a['group_m_s']/a['phase_m_s'], 2, delta=.02)

    def test_thickness_times_frequency_decides(self):
        a, b = table(M, H, F)['A0']['200000'], table(M, H/2, (400000,))['A0']['400000']; self.assertAlmostEqual(a['group_m_s']/b['group_m_s'], 1, delta=1e-6)

    def test_arrival_detector(self):
        t = np.arange(2000)*2e-7
        for f in (1e5, 3e5): p, h = first_packet(burst(t-6e-5, f)+.01*burst(t-2e-4, f), t); self.assertAlmostEqual(p*1e6, 60+2.5e6/f, delta=.3); self.assertAlmostEqual(h*1e6, 60+1.25e6/f, delta=.3)

    def test_ringing_at_the_end_does_not_reach_the_start(self):
        t = np.arange(2000)*2e-7; y = .3*burst(t-6e-5, 1e5)+np.sin(2*np.pi*1e5*t)*(t > 3e-4); self.assertAlmostEqual(first_packet(y, t)[0]*1e6, 85, delta=.3)

    def test_entry_has_one_delay_per_frequency(self):
        c = load_config(); c['wave_speeds']['physics_mode_used'] = 'A0'; p = entries(c, H)['physics']; self.assertAlmostEqual(p['packet_delay_s']['100000'], 25e-6); self.assertAlmostEqual(p['packet_delay_s']['300000'], 2.5/3e5); self.assertEqual(set(p['group_velocity_m_s']), {str(f) for f in F})

    def test_reader_uses_the_delay_of_each_frequency(self):
        import torch
        from reconstruction_ai.physics import packet_delay, physics_maps
        self.assertEqual(packet_delay(dict(packet_delay_s=0.), 1e5), 0.); self.assertIsNone(packet_delay(dict(packet_delay_s={'100000': 1e-5}), 2e5)); self.assertIsNone(packet_delay({}, 1e5))
        c = load_config(); c['wave_speeds']['physics_mode_used'] = 'A0'; meta = entries(c, H)['physics']; t = np.arange(2000)*2e-7; target = np.array([.3, .15]); tx, rx = np.array([.04, .04]), np.array([.46, .25]); path = np.hypot(*(target-tx))+np.hypot(*(target-rx)); a = (np.arange(128)+.5)*.5/128
        for f in F:
            y = burst(t-path/meta['group_velocity_m_s'][str(f)], f); x = torch.tensor(np.stack([y, y]))[None, None]; ctx = torch.tensor([[[*(tx/.5), *(rx/.5), f/1e6, .2, 0., .5, .5, 3.175, 1.]]]); m, st = physics_maps(dict(signals=x, context=ctx, observed=torch.ones(1, 1, dtype=torch.bool)), meta, 128, 'das')
            self.assertEqual(st['valid_records']['das'], 1); iy, ix = int(np.abs(a-.15).argmin()), int(np.abs(a-.3).argmin()); self.assertGreater(float(m[0, 0, iy, ix]), .9)

    def test_separate_scales_do_not_change_the_similarity_map(self):
        """The similarity (RAPID) map compares signal and healthy signal, so scaling the two channels differently must not matter."""
        import torch
        from reconstruction_ai.physics import physics_maps
        c = load_config(); c['wave_speeds']['physics_mode_used'] = 'A0'; meta = entries(c, H)['physics']; rng = np.random.default_rng(0); raw, base = rng.normal(size=(2, 3, 2000)); s = np.array([[[7.], [2.], [.5]], [[.3], [.1], [4.]]]); ctx = torch.tensor([[[.08, .08, .92, y, .1, .2, 0., .5, .5, 3.175, 1.] for y in (.5, .92, .08)]], dtype=torch.float64); o = dict(context=ctx, observed=torch.ones(1, 3, dtype=torch.bool))
        a, _ = physics_maps(dict(o, signals=torch.tensor(np.stack([raw, raw-base], 1))[None]), meta, 16, 'rapid', output_dtype=torch.float64); b, _ = physics_maps(dict(o, signals=torch.tensor(np.stack([raw/s[0], (raw-base)/s[1]], 1))[None], change_scale_ratio=torch.tensor((s[1]/s[0])[None, :, 0])), meta, 16, 'rapid', output_dtype=torch.float64); torch.testing.assert_close(a, b); self.assertGreater(float(a[0, 2].max()), 0)


if __name__ == '__main__': unittest.main()
