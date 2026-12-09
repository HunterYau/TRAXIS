import unittest
import numpy as np
from scipy.signal import hilbert
from traxis.modal_arrival import polarization,dictionary
from traxis.modal_adaptive import (analytic_envelope,packets,aperture_energy,end_taper_window,quiet_gap_window,Origin,branch_basis,evaluate,
    fit_branches,separate,numerical_group_velocity,path_hypotheses,attribute,track_packets)
from traxis.modal_spatial import fit_numerical_branches,basis_matrices
from traxis.modal_nearfield import slowest_evanescent,lamb_wavenumbers,exclusion_margin
from traxis.dispersion import wavenumber_rad_m


def burst(t,fc,center,cycles=5):
    width=cycles/fc;return np.exp(-.5*((t-center)/(width/4))**2)*np.cos(2*np.pi*fc*(t-center))


class EnvelopeTests(unittest.TestCase):
    def test_padding_removes_circular_wraparound(self):
        t=np.arange(2801)*125e-9;y=burst(t,150e3,340e-6)+1e-3*burst(t,150e3,20e-6)
        circular=abs(hilbert(y));padded=analytic_envelope(y);early=t<8e-6
        self.assertGreater(circular[early].max(),20*padded[early].max())  # demonstrates the defect being fixed

    def test_subsample_peak_timing_against_known_offsets(self):
        t=np.arange(2801)*125e-9;rng=np.random.default_rng(7);errors=[]
        for fc in (50e3,150e3,300e3):
            for _ in range(20):
                c=rng.uniform(60e-6,250e-6);p=packets(t,burst(t,fc,c))
                errors.append(abs(p[0]['time_s']-c))
        self.assertLess(max(errors),2e-9)  # Gaussian envelope: log-parabola is exact up to sampling of the envelope

    def test_packet_separation_and_clipping(self):
        t=np.arange(2801)*125e-9;y=burst(t,200e3,60e-6)+.5*burst(t,200e3,110e-6)
        p=packets(t,y);self.assertEqual(len(p),2);self.assertAlmostEqual(p[1]['time_s'],110e-6,delta=5e-9)
        self.assertTrue(packets(t,y,interval=(0,62e-6))[0]['clipped'])


class WindowTests(unittest.TestCase):
    def test_quiet_gap_window_and_common_window(self):
        t=np.arange(2801)*125e-9
        a=np.stack([burst(t,200e3,40e-6)+.05*burst(t,200e3,150e-6)]*4,axis=1)[:,:,None].repeat(3,axis=2)
        b=np.stack([burst(t,200e3,45e-6)+.05*burst(t,200e3,140e-6)]*4,axis=1)[:,:,None].repeat(3,axis=2)
        ea=aperture_energy(t,a);eb=aperture_energy(t,b);ra=quiet_gap_window(t,ea,taper_s=1e-5);rc=quiet_gap_window(t,[ea,eb],taper_s=1e-5)
        self.assertEqual(ra['status'],'quiet_gap');self.assertTrue(55e-6<ra['end_s']<120e-6);self.assertLess(ra['taper_max_relative_energy'],1e-3)
        self.assertGreaterEqual(rc['end_s'],ra['end_s']);w=end_taper_window(t,rc['end_s'],1e-5);self.assertEqual(w[0],1.);self.assertEqual(w[-1],0.)


class BranchTests(unittest.TestCase):
    def test_two_origin_fit_reproduces_qualified_estimator(self):
        x=np.linspace(.17,.23,45);k=[180.,730.];E=basis_matrices(x,k,cylindrical_origins=[.15,.25]);rng=np.random.default_rng(1)
        a=np.array([polarization(150000,'S0'),.1*polarization(150000,'S0',angle_deg=180),.6j*polarization(150000,'A0'),.1j*polarization(150000,'A0',angle_deg=180)])
        y=evaluate(E,a)+.003*(rng.normal(size=(45,3))+1j*rng.normal(size=(45,3)))
        old=fit_numerical_branches(x,y,150000,cylindrical_origins=[.15,.25]);new=fit_branches(x,y,150000,[Origin('cylindrical',.15,1),Origin('cylindrical',.25,-1)])
        np.testing.assert_allclose(new['k_rad_m'],old['k_rad_m'],atol=1e-6);self.assertLess(abs(new["residual_fraction"]/old["residual_fraction"]-1),1e-3)  # optimizer tolerance
        for m in ('S0','A0'):
            self.assertAlmostEqual(new['modes'][m]['conditional_95_k_halfwidth_rad_m'],old['modes'][m]['conditional_95_k_halfwidth_rad_m'],places=6)
            self.assertEqual(new['modes'][m]['status'],old['modes'][m]['status'])

    def test_mixed_forward_spreading_identified_and_simpler_models_fail(self):
        f=200000;x=np.linspace(.277,.322,40);k=[1.01*wavenumber_rad_m(f,.003175,'S0'),.985*wavenumber_rad_m(f,.003175,'A0')]
        truth=[Origin('cylindrical',.15,1),Origin('cylindrical',.25,1),Origin('cylindrical',.35,-1)];E=branch_basis(x,k,truth,x.mean())
        P=lambda m,d:polarization(f,m,angle_deg=0. if d>0 else 180.)
        a=np.array([P('S0',1),.6j*P('S0',1),.05*P('S0',-1),.9*P('A0',1),-.7*P('A0',1),.08j*P('A0',-1)]);y=evaluate(E,a)
        # Polarization of cylindrical columns differs slightly from plane; fit is free-vector, so exact recovery is expected.
        mixed=fit_branches(x,y,f,truth);np.testing.assert_allclose(mixed['k_rad_m'],k,atol=1e-4);self.assertLess(mixed['residual_fraction'],1e-6)
        self.assertEqual(mixed['modes']['S0']['branch_index'],0);self.assertEqual(mixed['modes']['A0']['branch_index'],1)
        plane=fit_branches(x,y,f,[Origin('plane',None,1),Origin('plane',None,-1)]);source=fit_branches(x,y,f,[Origin('cylindrical',.15,1),Origin('cylindrical',.35,-1)])
        self.assertGreater(plane['residual_fraction'],10*mixed['residual_fraction']);self.assertGreater(source['residual_fraction'],10*mixed['residual_fraction'])

    def test_no_false_label_for_noise(self):
        rng=np.random.default_rng(5);x=np.sort(rng.uniform(.17,.23,50));y=rng.normal(size=(50,3))+1j*rng.normal(size=(50,3))
        r=fit_branches(x,y,150000,[Origin('cylindrical',.15,1),Origin('cylindrical',.25,-1)])
        self.assertFalse(any(v['status']=='conditional_mode' for v in r['modes'].values()))


class SeparationTimingTests(unittest.TestCase):
    def test_dispersive_overlap_arrivals_group_velocity_and_tracking(self):
        fc=200000.;dt=125e-9;t=np.arange(2801)*dt;x=np.sort(np.r_[np.linspace(.17,.231,40),.2]);x=np.unique(x);n=len(t);freq=np.fft.rfftfreq(n,dt)
        source=np.fft.rfft(burst(t,fc,30e-6));origins=[Origin("cylindrical",.15,1),Origin("cylindrical",.25,-1)]  # burst >4.8 sigma from t=0: no periodic wrap in the fixture
        kS=lambda f:1.012*wavenumber_rad_m(f,.003175,'S0');kA=lambda f:.99*wavenumber_rad_m(f,.003175,'A0')  # deliberately non-analytical
        U=np.zeros((len(freq),len(x),3),complex);truth={m:np.zeros(len(freq),complex) for m in ('S0','A0')}
        for j in np.flatnonzero((freq>.3*fc)&(freq<1.8*fc)):
            f=freq[j];k=[kS(f),kA(f)];E=branch_basis(x,k,origins,.2)
            a=np.array([polarization(f,'S0'),.1*polarization(f,'S0',angle_deg=180),.8*polarization(f,'A0'),.05*polarization(f,'A0',angle_deg=180)])*source[j]
            # Normalization at .2 means the coefficient IS the forward field at x=.2
            U[j]=evaluate(E,a);truth['S0'][j]=a[0,0];truth['A0'][j]=a[2,2]
        fields=np.fft.irfft(U,n=n,axis=0);E0=aperture_energy(t,fields);win=quiet_gap_window(t,E0,taper_s=2/fc)
        w=end_taper_window(t,win['end_s'],2/fc);r=separate(t,x,fields,fc,w,origins,reference_x_m=.2)
        for m in ('S0','A0'):
            exact=np.fft.irfft(truth[m],n=n);te=packets(t,exact)[0]['time_s'];got=packets(t,r['modes'][m]['forward_history'],interval=(0,win['end_s']))[0]['time_s']
            self.assertGreater(r['modes'][m]['qualified_spectral_energy_fraction'],.9);self.assertLess(abs(got-te),.02/fc)
            v=numerical_group_velocity(r['frequency_hz'],r['modes'][m]['k_rad_m'],r['modes'][m]['k_ci_rad_m'],r['modes'][m]['valid_bins'],fc)
            kf=kS if m=='S0' else kA;true_cg=2*np.pi*2e3/(kf(fc+1e3)-kf(fc-1e3));self.assertLess(abs(v['group_velocity_m_s']/true_cg-1),.01)
            trk=track_packets(t,x,r['modes'][m]['point_histories'],interval=(0,win['end_s']),reference_x_m=.2);self.assertLess(abs(trk['arrival_s']-te),.1/fc)


class AttributionTests(unittest.TestCase):
    def test_unique_ambiguous_and_unattributed(self):
        v={'S':(5400.,20.),'A':(3000.,15.)};h=[path_hypotheses((20e-6,.05e-6),v,[(.1,'S')],'S0->S0','direct'),path_hypotheses((20e-6,.05e-6),v,[(.1,'A')],'A0->A0','direct'),
            path_hypotheses((20e-6,.05e-6),v,[(.05,'S'),(.05,'A')],'S0->A0','converted')]
        p=[dict(time_s=h[0]['time_s']+1e-8),dict(time_s=h[1]['time_s']-2e-8),dict(time_s=90e-6)];a=attribute(p,h,minimum_tolerance_s=.1e-6)
        self.assertEqual([q['attribution'] for q in a],['attributed','attributed','unattributed']);self.assertEqual(a[0]['candidates'][0]['label'],'S0->S0')
        close=[path_hypotheses((20e-6,.5e-6),v,[(.1,'S')],'x','direct'),path_hypotheses((20.3e-6,.5e-6),v,[(.1,'S')],'y','converted')]
        self.assertEqual(attribute([dict(time_s=close[0]['time_s'])],close,minimum_tolerance_s=.1e-6)[0]['attribution'],'ambiguous')

    def test_merged_packet_is_not_called_a_single_path_arrival(self):
        v={'S':(5400.,20.),'A':(3000.,15.)};h=[path_hypotheses((0.,.05e-6),v,[(.15,'A')],'A0->A0','direct'),path_hypotheses((0.,.05e-6),v,[(.115,'S'),(.035,'A')],'S0->A0','converted')]
        merged=dict(time_s=h[0]['time_s'],fwhm_s=2*abs(h[0]['time_s']-h[1]['time_s'])+1e-6);short=dict(time_s=h[0]['time_s'],fwhm_s=1e-6)
        self.assertEqual(attribute([merged],h,minimum_tolerance_s=.5e-6)[0]['attribution'],'overlapping_paths')
        self.assertEqual(attribute([short],h,minimum_tolerance_s=.5e-6)[0]['attribution'],'attributed')


class NearFieldTests(unittest.TestCase):
    def test_propagating_roots_match_analytical_and_evanescent_roots_satisfy_rayleigh_lamb(self):
        for f in (50e3,200e3,300e3):
            r=slowest_evanescent(f,.003175)
            for m in ('S0','A0'):self.assertTrue(any(abs(k/wavenumber_rad_m(f,.003175,m)-1)<1e-6 for k in r['propagating_k_rad_m']))
            self.assertLess(r['rayleigh_lamb_relative_residual'],1e-7);self.assertGreater(r['decay_length_m'],5e-4)
        coarse=slowest_evanescent(420e3,.003175,order=5,layers=6);fine=slowest_evanescent(420e3,.003175,order=8,layers=8)
        self.assertLess(abs(coarse['decay_rate_np_m']/fine['decay_rate_np_m']-1),1e-7)
        m=exclusion_margin([180e3,300e3,420e3],epsilon=1e-2);self.assertAlmostEqual(m['margin_m'],np.log(100)/m['worst']['decay_rate_np_m'])


if __name__=='__main__':unittest.main()
