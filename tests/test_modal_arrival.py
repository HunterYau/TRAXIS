import unittest
import numpy as np
from traxis.modal_arrival import (canonical_samples,polarization,dictionary,fit_spatial_modes,polarization_filter,spatial_spectrum,packet_arrival,matched_delay,matched_pursuit,morlet_ridge,continuous_wavelet_ridges,group_delay,symmetry_decompose,packet_track)


class ModalArrivalTests(unittest.TestCase):
    def test_duplicates_are_not_double_weighted_and_conflicts_fail(self):
        xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,0.,0.]]);y=np.array([[[1.,2.,3.],[4.,5.,6.],[1.,2.,3.]]])
        x,v,meta=canonical_samples(xyz,y);self.assertEqual(meta['duplicate_points'],1);self.assertEqual(v.shape,(1,2,3))
        y[0,-1,0]=2.
        with self.assertRaises(ValueError):canonical_samples(xyz,y)

    def test_fft_sign_and_bidirectional_fit_without_theoretical_k(self):
        rng=np.random.default_rng(6);x=np.sort(rng.uniform(.17,.23,45));k=[161.,927.] # deliberately not analytical values
        a=np.array([1+.4j,.12-.3j,.8-.2j,.2+.1j]);D=dictionary(x,200000,k);y=(D@a).reshape(-1,3)
        r=fit_spatial_modes(x,y,200000)
        np.testing.assert_allclose(r['k_rad_m'],k,atol=2e-3);self.assertLess(r['residual_fraction'],1e-6)
        self.assertTrue(all(r['mode_present']));self.assertGreater(r['mode_bic_improvement'][0],10)
        self.assertEqual(r['status'],'conditional_spatial_fit')
        t=np.arange(512)/2e6;u=np.cos(2*np.pi*200000*t[:,None]-k[0]*x[None,:]);coef=np.fft.rfft(u,axis=0)[51]
        # Independent scalar convention: frequency-positive phase decreases in +x.
        slope=np.polyfit(x,np.unwrap(np.angle(coef)),1)[0];self.assertLess(abs(slope+k[0]),1.)

    def test_absent_mode_and_wrong_spatial_model_are_not_qualified(self):
        x=np.linspace(.17,.23,41);D=dictionary(x,150000,[200.,700.]);y=(D@np.array([0.,0.,1.,.3j])).reshape(-1,3)
        r=fit_spatial_modes(x,y,150000);self.assertFalse(r['mode_present'][0]);self.assertTrue(r['mode_present'][1])
        y[:,1]=2*np.cos(1200*x);bad=fit_spatial_modes(x,y,150000)
        self.assertIn('spatial_model_mismatch',bad['flags'])
        self.assertEqual(fit_spatial_modes(x,np.zeros_like(y),150000)['status'],'no_signal')

    def test_polarization_is_conditional_and_surface_symmetry_is_exact(self):
        p=np.column_stack([polarization(300000,m) for m in ('S0','A0')]);a=np.array([1+1j,.3j]);y=(p@a)[None]
        out,meta=polarization_filter(y,300000);np.testing.assert_allclose(out[0],a,atol=1e-12);self.assertTrue(meta['not_a_bidirectional_separation'])
        top=np.arange(18.).reshape(2,3,3);bottom=top*np.array([1.,1.,-1.]);S,A=symmetry_decompose(top,bottom)
        np.testing.assert_array_equal(S,top);np.testing.assert_array_equal(A,0.)

    def test_subsample_phase_independent_matched_delay_and_group_delay(self):
        t=np.arange(3500)*1e-7;f=200000.;tau=3.237e-6
        env=lambda v:np.exp(-((v-100e-6)/8e-6)**2)
        template=env(t)*np.cos(2*np.pi*f*t);y=env(t-tau)*np.cos(2*np.pi*f*(t-tau)+.8)
        r=matched_delay(t,y,template);self.assertLess(abs(r['time_s']-tau),2e-9)
        peak=packet_arrival(t,y);self.assertLess(abs(peak['time_s']-100e-6-tau),2e-9)
        ff=np.linspace(100000,300000,101);delay=37.267e-6;r=group_delay(ff,np.exp(-2j*np.pi*ff*delay+.4j));self.assertLess(abs(r['delay_s']-delay),1e-12)
        self.assertIsNone(group_delay(ff[:3],np.ones(3))['delay_s'])

    def test_cwt_omp_and_tracking_known_packets(self):
        t=np.arange(2048)*2e-7;f=100000.;template=np.exp(-((t-60e-6)/9e-6)**2)*np.cos(2*np.pi*f*t)
        ridge=morlet_ridge(t,template,[f])[0];self.assertLess(abs(ridge['time_s']-60e-6),1e-7)
        y=np.roll(template,70)+.4*np.roll(template,250);r=matched_pursuit(y,{'known':template},max_atoms=2)
        self.assertLess(r['residual_fraction'],.01);self.assertEqual([v['lag_samples'] for v in r['atoms']],[70,250])
        x=np.linspace(0,.05,11);field=np.column_stack([np.exp(-((t-60e-6-v/3000)/9e-6)**2)*np.cos(2*np.pi*f*(t-v/3000)) for v in x])
        r=packet_track(x,t,field);self.assertLess(abs(r['speed_m_s']/3000-1),1e-5)

    def test_rotated_polarization_ridge_paths_and_clipped_packets(self):
        for mode in ('S0','A0'):
            p=polarization(150000,mode);q=polarization(150000,mode,angle_deg=90.)
            np.testing.assert_allclose(q,[0.,p[0],p[2]],atol=1e-14)
        t=np.arange(3000)*1e-7;f=150000.
        y=np.exp(-((t-80e-6)/8e-6)**2)*np.cos(2*np.pi*f*t)
        ridges=continuous_wavelet_ridges(t,y,np.linspace(.9*f,1.1*f,5),count=1)
        self.assertEqual(len(ridges),1);self.assertIsNone(ridges[0]['mode'])
        self.assertLess(max(abs(p['time_s']-80e-6) for p in ridges[0]['points']),2e-7)
        self.assertTrue(packet_arrival(t,y,interval=(76e-6,85e-6))['packet_clipped'])
        second=np.exp(-((t-150e-6)/8e-6)**2)*np.cos(2*np.pi*f*t)
        self.assertTrue(packet_arrival(t,y+second)['multiple_comparable_packets'])

if __name__=='__main__':unittest.main()
