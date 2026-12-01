import unittest
import numpy as np
from traxis.defect_edge_measurement_research import integrate_edge_observation
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from examples.defect_physics_audit import ROOT


class EdgeObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        patches,count,c=base_patches(pm)
        cls.a=mesh_from_patches(patches[:count],1,[0,.0002],half_y=True,quarter_voltage=True)
        cls.b=mesh_from_patches(patches[:count],2,[0,.0001,.0002],half_y=True,quarter_voltage=True)
        cls.eps=1e-8;cls.t=.0002;cls.g=np.array([1.,2.,3.,0.,0.,0.])/cls.t

    def fields(self,m,normal=(1e-6,1.1e-6),common=0.,shear=(0.,0.)):
        result=[]
        for alpha,gamma in zip(normal,shear):
            u=np.zeros((3,len(m.points_m)));u[2]=alpha*m.points_m[:,2]
            u[0]=common*m.points_m[:,0]+gamma*m.points_m[:,2]
            result.append(u.ravel()[None])
        return np.array(result)

    def evaluate(self,a,b):return integrate_edge_observation(self.a,self.b,a,b,self.g,self.eps,self.t)

    def test_uniform_normal_strain_has_exact_voltage_and_error_bound(self):
        r=self.evaluate(self.fields(self.a,normal=(1e-6,1.1005e-6)),self.fields(self.b))
        expected=3*(.0005e-6)*self.t/self.eps
        actual=(r['independent_voltages_v'][0,1]-r['independent_voltages_v'][0,0])-(r['independent_voltages_v'][1,1]-r['independent_voltages_v'][1,0])
        self.assertLess(abs(actual[0]/expected-1),1e-10)
        self.assertLess(abs(r['unsigned_defect_voltage_error_estimate_v'][0]/expected-1),1e-10)
        self.assertLess(abs(r['regional_defect_voltage_error_v'].sum()/expected-1),1e-10)

    def test_common_mode_error_cancels_from_defect_voltage(self):
        r=self.evaluate(self.fields(self.a,common=1e-7),self.fields(self.b))
        self.assertGreater(abs(r['independent_voltages_v'][0,0,0]-r['independent_voltages_v'][1,0,0]),1e-4)
        self.assertLess(abs(r['regional_defect_voltage_error_v'].sum()),1e-14)

    def test_shear_error_has_no_direct_normal_electrode_observation(self):
        r=self.evaluate(self.fields(self.a,shear=(1e-5,2e-5)),self.fields(self.b))
        self.assertLess(np.max(abs(r['independent_voltages_v'][0]-r['independent_voltages_v'][1])),1e-14)
        self.assertLess(r['componentwise_unsigned_defect_voltage_error_estimate_v'][0],1e-14)

    def test_complex_influence_is_rejected_instead_of_discarding_losses(self):
        g=self.g.astype(complex);g[0]+=1j
        with self.assertRaisesRegex(ValueError,'real influence'):
            integrate_edge_observation(self.a,self.b,self.fields(self.a),self.fields(self.b),g,self.eps,self.t)


if __name__=='__main__':unittest.main()
