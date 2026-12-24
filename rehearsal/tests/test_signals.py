"""The artificial signal maker against known answers. CPU only."""
import unittest

import numpy as np
import torch

from rehearsal.common import DT, KHZ, OPT, T
from rehearsal.signals import F, MODES, PAIR, Maker, disc, hankel, wavenumber
from traxis.dispersion import mode_velocity

FLAT = lambda: dict(sensor={m: torch.stack([torch.ones(10), torch.zeros(10)], 1).double() for m in MODES}, edge={m: torch.tensor([.7, 0.], dtype=torch.float64) for m in MODES}, strength={m: torch.tensor(1., dtype=torch.float64) for m in MODES})


def envelope(y): return torch.fft.ifft(torch.fft.fft(y)*torch.tensor(np.r_[1, np.full(T//2-1, 2), 1, np.zeros(T//2-1)])).abs()


class Signals(unittest.TestCase):
    def test_wave_speeds_equal_the_project_module_where_it_works(self):
        for m in MODES:
            for f in (6e4, 1e5, 1.7e5, 2.4e5): self.assertAlmostEqual(float(wavenumber(m, f, 3.175))*1e3/mode_velocity(f, .003175, m).wavenumber_rad_m, 1, delta=1e-5)

    def test_burst_arrives_with_group_speed_and_oscillates_with_phase_speed(self):
        fit = FLAT(); M = Maker(device='cpu', order=0)
        for m, other in (('A0', 'S0'), ('S0', 'A0')):
            f = dict(fit, sensor={m: fit['sensor'][m], other: 0*fit['sensor'][other]}); y = M.healthy(f); a, b = (int(np.flatnonzero((PAIR == torch.tensor(p)).all(1))[0]) for p in ((0, 1), (0, 4))); d = 420*2**.5-210
            for k, khz in enumerate((100, 150, 200)):
                ya, yb = y[a*5+k], y[b*5+k]; ta, tb = (float((envelope(v)**2*torch.arange(T)).sum()/(envelope(v)**2).sum())*DT for v in (ya, yb)); v = mode_velocity(khz*1e3, .003175, m); self.assertAlmostEqual((tb-ta)*v.group_m_s/(d*1e-3), 1, delta=.02)
                s = [torch.fft.rfft(v, 5000)[khz] for v in (ya, yb)]; turn = float(torch.angle(s[1]/s[0])); want = -v.wavenumber_rad_m*d*1e-3; self.assertLess(abs((turn-want+np.pi) % (2*np.pi)-np.pi), .25)

    def test_scattering_matches_a_direct_solution(self):
        """Outside plus echo must equal the inside wave on the rim, and an invisible defect gives nothing."""
        self.assertLess(np.abs(disc('A0', 20, 1e-9, 12)).max(), 1e-8); a = disc('S0', 30, 1.5, 14)[180]; from scipy.special import hankel2, jv, jvp, h2vp; k0, k1 = (float(wavenumber('S0', F[180], h)) for h in (3.175, 1.675)); g = 3.175/1.675
        for n in range(8):
            out, slope = jv(n, k0*15)+a[n]*hankel2(n, k0*15), k0*(jvp(n, k0*15)+a[n]*h2vp(n, k0*15)); b = out/jv(n, k1*15); self.assertAlmostEqual(abs(slope-g*k1*b*jvp(n, k1*15))/abs(slope), 0, delta=1e-8)

    def test_hankel_recurrence(self):
        from scipy.special import hankel2
        x = torch.tensor([.9, 5., 80.], dtype=torch.float64); np.testing.assert_allclose(hankel(x, 20).numpy(), np.stack([hankel2(n, x.numpy()) for n in range(21)], -1), rtol=1e-6)      # torch Bessel functions are good to about 5e-8

    def test_echo_comes_later_than_direct_and_sizes_and_depths_differ(self):
        M = Maker(FLAT(), 'cpu', order=0); e = [M.change([d]) for d in ((150, 330, 20, 1.), (150, 330, 40, .25), (330, 150, 20, 1.))]; a = int(np.flatnonzero((PAIR == torch.tensor((0, 1))).all(1))[0])*5+2
        self.assertGreater(int((envelope(e[0][a]) > .1*envelope(e[0][a]).max()).float().argmax()), int((envelope(M.healthy()[a]) > .1*envelope(M.healthy()[a]).max()).float().argmax()))
        r = [v.square().mean(1).sqrt().reshape(28, 5) for v in e]; ratio = r[1]/r[0]; self.assertGreater(float(ratio.max()/ratio.min()), 1.5); self.assertGreater(float((r[2]-r[0]).abs().max()/r[0].max()), .05)

    def test_mirrored_defect_gives_mirrored_recordings(self):
        """x -> 500-x swaps P1/P3, P2/P2, P4/P8, P5/P7."""
        M = Maker(FLAT(), 'cpu', order=1); y = M.change([(130, 330, 24, 1.)])[OPT.und]; z = M.change([(370, 330, 24, 1.)])[OPT.und]; to = [2, 1, 0, 7, 6, 5, 4, 3]; where = {(a, b, f): i for i, (a, b, f) in enumerate(zip(OPT.tx, OPT.rx, OPT.freq))}; perm = [where[to[a], to[b], f] for a, b, f in zip(OPT.tx, OPT.rx, OPT.freq)]
        self.assertLess(float((y-z[perm]).abs().max()/y.abs().max()), 1e-9)


if __name__ == '__main__': unittest.main()
