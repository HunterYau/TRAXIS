import unittest
import numpy as np
from traxis.modal_arrival import dictionary,polarization
from traxis.modal_spatial import fit_numerical_branches,basis_matrices,evaluate,directional_scan


class NumericalBranchTests(unittest.TestCase):
    def test_one_absent_branch_does_not_veto_the_identifiable_mode(self):
        x=np.linspace(.17,.23,45);y=(dictionary(x,150000,[180.,710.])@np.array([1.,.1j,0.,0.])).reshape(-1,3)
        r=fit_numerical_branches(x,y,150000)
        self.assertEqual(r['selected_branch_count'],1);self.assertEqual(r['modes']['S0']['status'],'conditional_mode');self.assertEqual(r['modes']['A0']['status'],'weak_or_absent')
        self.assertLess(abs(r['modes']['S0']['k_rad_m']-180.),1e-4)

    def test_fit_cache_is_revalidated_and_does_not_change_diagnostic_histories(self):
        from traxis.modal_pipeline import separate_band
        t=np.arange(512)*1e-7;f=10/(len(t)*1e-7);x=np.linspace(.17,.23,30);Y=(dictionary(x,f,[200.,790.])@np.array([1.,.1j,.8,.05])).reshape(-1,3)
        field=np.real(np.exp(2j*np.pi*f*t)[:,None,None]*Y[None]);a=separate_band(t,x,field,f);b=separate_band(t,x,field,f,prior_rows=a['rows'])
        self.assertGreater(b['revalidated_cached_fits'],0)
        for m in ('S0','A0'):np.testing.assert_allclose(a['modes'][m]['modal_history'],b['modes'][m]['modal_history'],atol=1e-12)
        changed=separate_band(t,x,field*1.1,f,prior_rows=a['rows']);self.assertGreater(changed['rejected_cached_fits'],0);self.assertGreater(changed['new_fits'],0)
        np.testing.assert_allclose(changed['modes']['S0']['modal_history'],1.1*a['modes']['S0']['modal_history'],atol=1e-8)

    def test_data_branch_and_learned_polarization_are_not_forced_to_theory(self):
        x=np.linspace(.17,.23,45);true=[151.,921.];a=np.array([1.,.15j,.8j,.05]);y=(dictionary(x,200000,true)@a).reshape(-1,3)
        r=fit_numerical_branches(x,y,200000);np.testing.assert_allclose(r['k_rad_m'],true,atol=1e-4)
        self.assertTrue(all(v['identified'] for v in r['modes'].values()));self.assertLess(r['residual_fraction'],1e-7)

    def test_conditional_covariance_is_invariant_to_displacement_units(self):
        rng=np.random.default_rng(3);x=np.sort(rng.uniform(.17,.23,50));y=(dictionary(x,150000,[180.,710.])@np.array([1.,.1j,.7,.2])).reshape(-1,3)
        y+=.01*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape));r=fit_numerical_branches(x,y,150000);s=fit_numerical_branches(x,y*1e-12,150000)
        for m in ('S0','A0'):
            self.assertLess(abs(r['modes'][m]['k_rad_m']-s['modes'][m]['k_rad_m']),1e-3)
            self.assertLess(abs(r['modes'][m]['conditional_95_k_halfwidth_rad_m']/s['modes'][m]['conditional_95_k_halfwidth_rad_m']-1),1e-3)

    def test_cylindrical_spreading_and_2d_directional_discovery(self):
        x=np.linspace(.17,.23,45);k=[180.,730.];sources=[.15,.25];E=basis_matrices(x,k,cylindrical_origins=sources);a=np.array([polarization(150000,'S0'),.1*polarization(150000,'S0',angle_deg=180),.6j*polarization(150000,'A0'),.1j*polarization(150000,'A0',angle_deg=180)])
        y=evaluate(E,a);r=fit_numerical_branches(x,y,150000,cylindrical_origins=sources)
        np.testing.assert_allclose(r['k_rad_m'],k,atol=1e-3);self.assertLess(r['residual_fraction'],1e-6)
        rng=np.random.default_rng(4);xy=rng.uniform(-.04,.04,(80,2));angle=30.;n=[np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))];p=polarization(150000,'A0',angle_deg=angle)
        y=np.exp(-1j*650*(xy@n))[:,None]*p;angles=np.arange(0,360,15);grid=np.arange(500,801,5)
        spectrum=directional_scan(xy,y,150000,grid,angles,mode='A0');i,j=np.unravel_index(np.argmax(spectrum),spectrum.shape)
        self.assertEqual(angles[i],angle);self.assertEqual(grid[j],650)

if __name__=='__main__':unittest.main()
