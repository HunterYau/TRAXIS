import unittest
import numpy as np
from traxis.safe_fundamental_reference import safe_profile,parity_map
from traxis.dispersion import wavenumber_rad_m,mode_velocity
from traxis.spatial_dispersion_reference import modal_value


class SafeFundamentalTests(unittest.TestCase):
    def test_independent_parity_branches_against_analytical_roots(self):
        for t in (.003175,.001675):
            for f in (50000,300000,420000,475000):
                for mode in ('S0','A0'):
                    p=safe_profile(f,t,mode)
                    self.assertLess(abs(p.wavenumber_rad_m/wavenumber_rad_m(f,t,mode)-1),2e-8)
                    u=p.fields(np.array([-.31,.12])*t)[0]
                    mirror=p.fields(-np.array([-.31,.12])*t)[0]
                    signs=np.array([1,1,-1]) if mode=='S0' else np.array([-1,1,1])
                    self.assertLess(np.linalg.norm(mirror-signs[:,None]*u),1e-10)

    def test_reference_thickness_refinement_above_first_higher_cutoff(self):
        for t in (.003175,.001675):
            for mode in ('S0','A0'):
                a=safe_profile(600000,t,mode,layers=4);b=safe_profile(600000,t,mode,layers=8)
                self.assertLess(abs(a.wavenumber_rad_m/b.wavenumber_rad_m-1),2e-8)
                # Independent Bloch/SAFE eigenspace implementation, no parity reduction.
                row=modal_value(600000,mode,reference='safe',fourier=True,order_z=5,z_knots=tuple(np.linspace(0,t,9)))
                self.assertGreater(row['profile_overlap'],1-1e-8)
                self.assertLess(abs(row['relative_frequency_error']),2e-8)

    def test_group_speed_against_independent_SAFE_frequency_inversions(self):
        for f in (200000,300000,420000):
            for mode in ('S0','A0'):
                df=f*.0005
                lo=safe_profile(f-df,.003175,mode).wavenumber_rad_m;hi=safe_profile(f+df,.003175,mode).wavenumber_rad_m
                speed=4*np.pi*df/(hi-lo)
                self.assertLess(abs(mode_velocity(f,.003175,mode).group_m_s/speed-1),2e-6)

    def test_parity_map_is_orthonormal_and_no_transverse_components(self):
        for n in (11,21):
            for mode in ('S0','A0'):
                P=parity_map(n,mode);np.testing.assert_allclose(P.T@P,np.eye(P.shape[1]),atol=1e-14)
                self.assertTrue(np.all(P[n:2*n]==0))

    def test_first_higher_modes_above_cutoff_are_not_called_fundamentals(self):
        p=safe_profile(600000,.003175,'A1');q=safe_profile(600000,.003175,'A1',layers=8)
        self.assertLess(abs(p.wavenumber_rad_m/q.wavenumber_rad_m-1),2e-8)
        self.assertLess(p.wavenumber_rad_m,safe_profile(600000,.003175,'A0').wavenumber_rad_m)
        for mode in ('A1','SH1'):
            a=modal_value(600000,mode,reference='safe',fourier=True,order_z=5,z_knots=tuple(np.linspace(0,.003175,9)))
            self.assertGreater(a['profile_overlap'],1-1e-8)
            self.assertLess(abs(a['relative_frequency_error']),2e-8)
        with self.assertRaises(ValueError):modal_value(300000,'SH1',reference='safe',fourier=True)

if __name__=='__main__':unittest.main()
