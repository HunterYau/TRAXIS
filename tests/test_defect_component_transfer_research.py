import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches,ContactCoupon,segmented_contact,host_assembly
from traxis.defect_component_transfer_research import recessed_host,coupled_maps,SparsePortDefectComponent,stacked_contact_mesh,five_angular_mesh,streamed_host_assembly
from traxis.defect_piezo_research import CoupledDefectReference
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from traxis.defect_accuracy import research_lamb_profile
from examples.defect_physics_audit import ROOT,FREQUENCIES


class DefectTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        cls.patches,cls.count,cls.component=base_patches(cls.pm)
        cls.h=mesh_from_patches(cls.patches,1,[0,.0015875,.003175],half_y=True,quarter_voltage=True)
        cls.b=mesh_from_patches(cls.patches[:cls.count],1,[0,.0002],half_y=True,quarter_voltage=True)

    def test_sparse_port_equations_match_raw_reference_with_and_without_recess(self):
        for depth in (0.,.0015875):
            h=recessed_host(self.h,depth)
            raw=ContactCoupon(h,self.b,Material(),self.pm,self.patches,self.count,method='shared')
            port=SparsePortDefectComponent(h,self.b,Material(),self.pm)
            for f in FREQUENCIES:
                a,b=raw.solve(f),port.solve(f)
                for mode in ('S0','A0'):
                    self.assertLess(abs(a[mode]['voltage_v']-b[mode]['voltage_v'])/abs(a[mode]['voltage_v']),1e-10)
                    self.assertLess(abs(b[mode]['port_charge_c']),1e-22)
                    check=port.saved_field_residual(f,b[mode]['mechanical_displacement_m'],b[mode]['full_potential_v'],b[mode]['voltage_v'])
                    self.assertLess(max(check.values()),1e-10)

    def test_original_condensed_class_agrees(self):
        h=mesh_from_patches(self.patches,1,[0,.0015875,.003175]);b=mesh_from_patches(self.patches[:self.count],1,[0,.0002])
        h=recessed_host(h,.0015875);a=host_assembly(h,Material(),8)
        original=CoupledDefectReference(SimpleNamespace(mesh=h,stiffness=a.k,mass=a.m),self.component,[[0.,0.]])
        port=SparsePortDefectComponent(h,b,Material(),self.pm,quadrature=8)
        xyz=h.points_m;edge=np.flatnonzero(np.any(abs(abs(xyz[:,:2])-.003)<1e-12,axis=1));n=len(xyz)
        results=port.solve(300000)
        for mode in ('S0','A0'):
            p=research_lamb_profile(300000,.003175,mode,Material())
            values=(1e-9*p.fields(xyz[edge,2]-.003175/2)[0]*np.exp(1j*p.wavenumber_rad_m*xyz[edge,0])[None]).ravel()
            fixed=np.concatenate([edge+c*n for c in range(3)])
            old=original.solve(300000,prescribed=dict(zip(fixed,values)))
            self.assertLess(abs(old['voltage_v'][0]-results[mode]['voltage_v'])/abs(old['voltage_v'][0]),1e-10)

    def test_nested_trace_both_directions_is_continuous_between_nodes(self):
        rng=np.random.default_rng(51)
        for hsub,bsub in ((1,2),(2,1)):
            h=mesh_from_patches(self.patches,hsub,[0,.003175],half_y=True,quarter_voltage=True)
            b=mesh_from_patches(self.patches[:self.count],bsub,[0,.0002],half_y=True,quarter_voltage=True)
            integral=segmented_contact(h,b,self.patches,self.count,6)
            for method in ('nested','legacy_nodal'):
                q,t,xyz,components,report=coupled_maps(h,b,method)
                u=rng.normal(size=t.shape[1]);hu=(q@u).reshape(3,-1).T;bu=(t@u).reshape(3,-1).T
                gap=integral['slave']@bu[integral['bottom']]-integral['master']@hu
                relative=np.linalg.norm(gap)/np.linalg.norm(integral['master']@hu)
                if method=='nested' or hsub<bsub:self.assertLess(relative,1e-12)
                else:self.assertGreater(relative,.01)

    def test_defect_removes_only_actual_aluminum_volume(self):
        intact=host_assembly(recessed_host(self.h),Material())
        defect=host_assembly(recessed_host(self.h,.0015875),Material())
        area=self.component.report['volume_m3']/.0002/4
        self.assertLess(abs((intact.volume_m3-defect.volume_m3)/(area*.0015875)-1),1e-12)
        self.assertEqual(len(np.unique(recessed_host(self.h,.0015875).element_nodes)),len(recessed_host(self.h,.0015875).points_m))
        one=np.ones(defect.m.shape[0]);self.assertLess(abs(one@defect.m@one/(3*Material().density_kg_m3*defect.volume_m3)-1),1e-12)

    def test_non_nested_trace_and_nonconforming_floor_are_rejected(self):
        h=mesh_from_patches(self.patches,2,[0,.003175]);b=mesh_from_patches(self.patches[:self.count],3,[0,.0002])
        with self.assertRaises(ValueError):coupled_maps(h,b,'nested')
        with self.assertRaises(ValueError):recessed_host(self.h,.00031)

    def test_both_parities_reconstruct_complete_incident_field(self):
        h=mesh_from_patches(self.patches,1,[0,.0015875,.003175]);b=mesh_from_patches(self.patches[:self.count],1,[0,.0002])
        lookup={tuple(np.round(p,14)):i for i,p in enumerate(b.points_m)}
        indices=[lookup[tuple(np.round(p,14))] for p in self.b.points_m]
        for depth in (0.,.0015875):
            raw=ContactCoupon(recessed_host(h,depth),b,Material(),self.pm,self.patches,self.count,method='shared')
            quarter=SparsePortDefectComponent(recessed_host(self.h,depth),self.b,Material(),self.pm)
            full=raw.solve(300000);even=quarter.solve(300000);odd=quarter.solve(300000,parity='odd')
            for mode in ('S0','A0'):
                expected=full[mode]['pzt_displacement_m'].reshape(3,-1)[:,indices]
                actual=(even[mode]['pzt_displacement_m']+odd[mode]['pzt_displacement_m']).reshape(3,-1)
                self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),1e-10)
                self.assertEqual(odd[mode]['voltage_v'],0j)
                self.assertLess(abs(even[mode]['voltage_v']-full[mode]['voltage_v'])/abs(full[mode]['voltage_v']),1e-10)

    def test_stacked_mesh_is_identical_to_original_mesh(self):
        z=np.linspace(0,.003175,9);grading=dict(disk=[-1,0,1],outside=[-1,0,1])
        full=mesh_from_patches(self.patches,1,z,grading=grading,half_y=True,quarter_voltage=True)
        stacked=stacked_contact_mesh(self.patches,1,z,grading=grading)
        def geometry(mesh):return np.round(mesh.points_m[mesh.element_nodes],14)
        np.testing.assert_array_equal(geometry(full),geometry(stacked))
        a=SparsePortDefectComponent(recessed_host(full),self.b,Material(),self.pm)
        b=SparsePortDefectComponent(recessed_host(stacked),self.b,Material(),self.pm)
        for mode in ('S0','A0'):
            x=a.solve(300000)[mode]['voltage_v'];y=b.solve(300000)[mode]['voltage_v']
            self.assertLess(abs(x-y)/abs(x),1e-11)

    def test_angular_reference_constructor_matches_original(self):
        grading=dict(disk=[-1,0,1],outside=[-1,0,1]);z=[0.,.001,.003175]
        old=mesh_from_patches(self.patches,3,z,grading=grading,half_y=True,quarter_voltage=True)
        new=five_angular_mesh(self.patches,3,z,grading=grading)
        np.testing.assert_allclose(old.points_m,new.points_m,rtol=0,atol=1e-17)
        np.testing.assert_array_equal(old.element_nodes,new.element_nodes)
        np.testing.assert_array_equal(old.atlas,new.atlas)

    def test_streamed_assembly_preserves_stiffness_mass_and_volume(self):
        grading=dict(disk=[-1,0,1],outside=[-1,0,1]);z=[0.,.001,.003175]
        mesh=stacked_contact_mesh(self.patches,2,z,grading=grading)
        a=host_assembly(mesh,Material());b=streamed_host_assembly(mesh,Material(),batch_elements=7)
        for name in ('k','m'):
            x,y=getattr(a,name),getattr(b,name)
            self.assertLess(sparse.linalg.norm(x-y)/sparse.linalg.norm(x),1e-14)
        self.assertLess(abs(a.volume_m3-b.volume_m3)/a.volume_m3,1e-14)

    def test_invalid_material_mirror_assumption_is_rejected(self):
        d=self.pm.d_c_n.copy();d[0,0]=1e-12
        asymmetric=PiezoMaterial('test-asymmetric',self.pm.compliance_E_m2_n,d,self.pm.permittivity_T_f_m,self.pm.density_kg_m3,self.pm.provenance)
        with self.assertRaisesRegex(ValueError,'mirror symmetry'):
            SparsePortDefectComponent(recessed_host(self.h),self.b,Material(),asymmetric)


if __name__=='__main__':unittest.main()
