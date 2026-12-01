import unittest
import numpy as np
from traxis.defect_transfer_fields_research import compare_fields
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from examples.defect_physics_audit import ROOT


class FieldTransferTests(unittest.TestCase):
    def test_common_quadrature_affine_strain_and_charge(self):
        pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        patches,count,c=base_patches(pm)
        a=mesh_from_patches(patches[:count],1,[0,.0002],half_y=True,quarter_voltage=True)
        b=mesh_from_patches(patches[:count],2,[0,.0001,.0002],half_y=True,quarter_voltage=True)
        def fields(m,scale):
            u=(m.points_m*np.array([1,2,3])*1e-6).T.ravel()*scale
            return np.array([u,np.zeros_like(u)])
        result=compare_fields(a,b,fields(a,1.01),fields(b,1),piezo_charge_vector=np.array([1,1,1,0,0,0]),q=4)
        self.assertAlmostEqual(result['strain_relative_percent'][0],1.,places=9)
        charge=result['charge'][1]
        expected=4*result['quarter_volume_m3']*6e-6
        self.assertLess(abs(charge['net_mechanical_charge_c'][0]/expected-1),1e-12)
        self.assertLess(abs(charge['unsigned_charge_c'][0]/expected-1),1e-12)
        self.assertLess(abs(charge['cancellation'][0]),1e-12)


if __name__=='__main__':unittest.main()
