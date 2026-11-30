"""Small interface references: algebra, work, trace continuity and voltage."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.pzt_contact_coupon_research import *
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from traxis.defect_piezo_research import CoupledDefectReference
from examples.defect_physics_audit import ROOT


class ContactCouponTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        cls.patches,cls.count,cls.c=base_patches(cls.pm)
        cls.h=mesh_from_patches(cls.patches,1,[0,.0015875,.003175])
        cls.b=mesh_from_patches(cls.patches[:cls.count],1,[0,.0002])
        cls.shared=ContactCoupon(cls.h,cls.b,Material(),cls.pm,cls.patches,cls.count,method='shared')

    def test_matching_nodal_mortar_and_shared_are_identical(self):
        for method in ('nodal','mortar'):
            model=ContactCoupon(self.h,self.b,Material(),self.pm,self.patches,self.count,method=method)
            for key in ('k','m','b','d'):
                a,b=getattr(model,key),getattr(self.shared,key)
                self.assertLess(sparse.linalg.norm(a-b)/sparse.linalg.norm(b),1e-12)

    def test_reverse_matching_trace_has_same_physical_solution(self):
        model=ContactCoupon(self.h,self.b,Material(),self.pm,self.patches,self.count,method='reverse')
        a,b=self.shared.solve(150000),model.solve(150000)
        for mode in a:
            self.assertLess(abs(a[mode]['voltage_v']-b[mode]['voltage_v'])/abs(a[mode]['voltage_v']),1e-10)
            self.assertLess(np.linalg.norm(a[mode]['host_displacement_m']-b[mode]['host_displacement_m'])/np.linalg.norm(a[mode]['host_displacement_m']),1e-10)

    def test_reverse_nested_trace_is_continuous_between_nodes(self):
        h=mesh_from_patches(self.patches,2,[0,.003175])
        integral=segmented_contact(h,self.b,self.patches,self.count,6)
        rng=np.random.default_rng(19)
        for method in ('reverse','nodal'):
            m=ContactCoupon(h,self.b,Material(),self.pm,self.patches,self.count,method=method)
            u=rng.normal(size=m.nd);hu=(m.hmap@u).reshape(3,-1).T;bu=(m.t@u).reshape(3,-1).T
            gap=integral['slave']@bu[m.lower]-integral['master']@hu
            relative=np.linalg.norm(gap)/np.linalg.norm(integral['master']@hu)
            if method=='reverse':self.assertLess(relative,1e-12)
            else:self.assertGreater(relative,.01)  # A node tie is not a surface tie.

    def test_work_rigid_motion_and_full_mass(self):
        m=self.shared;u=np.ones(m.nd)
        expected=3*(Material().density_kg_m3*m.report['host_volume_m3']+self.pm.density_kg_m3*m.report['pzt_volume_m3'])
        self.assertLess(abs(u@m.m@u/expected-1),1e-12)
        rng=np.random.default_rng(2);x=rng.normal(size=m.nd);f=rng.normal(size=m.t.shape[0])
        self.assertLess(abs((m.t@x)@f-x@(m.t.T@f))/(np.linalg.norm(x)*np.linalg.norm(f)),1e-13)
        self.assertLess(np.linalg.norm(m.k@u)/(sparse.linalg.norm(m.k)*np.linalg.norm(u)),1e-12)

    def test_raw_electrostatics_matches_original_condensed_reference(self):
        h=self.h;h.plate=SimpleNamespace(thickness_m=.003175)
        h.boundary_faces=[('top',e,2,1) for e in h.planar.values()]
        matrices=host_assembly(h,Material(),8)
        host=SimpleNamespace(mesh=h,stiffness=matrices.k,mass=matrices.m)
        original=CoupledDefectReference(host,self.c,[[0.,0.]])
        xyz=h.points_m;edge=np.flatnonzero(np.any(abs(abs(xyz[:,:2])-.003)<1e-12,axis=1));nh=len(xyz)
        a=ContactCoupon(h,self.b,Material(),self.pm,self.patches,self.count,method='shared',quadrature=8).solve(150000)
        for mode in ('S0','A0'):
            p=research_lamb_profile(150000,.003175,mode,Material())
            v=(1e-9*p.fields(xyz[edge,2]-.003175/2)[0]*np.exp(1j*p.wavenumber_rad_m*xyz[edge,0])[None]).ravel()
            fixed=np.concatenate([edge+c*nh for c in range(3)])
            b=original.solve(150000,prescribed=dict(zip(fixed,v)))
            self.assertLess(abs(a[mode]['voltage_v']-b['voltage_v'][0])/abs(b['voltage_v'][0]),1e-10)

    def test_segmented_mortar_quadrature_and_affine_patch(self):
        h=mesh_from_patches(self.patches,2,[0,.003175])
        a=segmented_contact(h,self.b,self.patches,self.count,6)
        b=segmented_contact(h,self.b,self.patches,self.count,10)
        self.assertLess(sparse.linalg.norm(a['map']-b['map'])/sparse.linalg.norm(b['map']),1e-12)
        xy=a['map']@h.points_m[:,:2]
        self.assertLess(np.max(abs(xy-self.b.points_m[a['bottom'],:2])),1e-12)
        self.assertLess(a['weak_residual_relative'],1e-12)

    def test_edge_grading_preserves_geometry_volume_and_complete_shared_trace(self):
        from examples.defect_interface_mechanism import make_meshes,schedule
        from traxis.recess_hex import evaluate_geometry
        from traxis.defect_accuracy import integration_rule
        ref,w=integration_rule(2,3)
        for case in schedule('edge'):
            h,b=make_meshes(case,self.patches,self.count)
            def volume(mesh):
                return sum(float(w@np.linalg.det(evaluate_geometry(mesh,i,ref)[1])) for i in range(len(mesh.element_nodes)))
            self.assertLess(abs(volume(h)/(.006**2*.003175)-1),1e-12)
            self.assertLess(abs(volume(b)/self.c.report['volume_m3']-1),1e-12)
            lower=b.points_m[abs(b.points_m[:,2])<1e-14]
            host_lookup={tuple(np.round(p,14)) for p in h.points_m}
            self.assertTrue(all(tuple(np.round([*p[:2],.003175],14)) in host_lookup for p in lower))

    def test_exact_y_symmetry_matches_full_3d_fields_and_voltage(self):
        h=mesh_from_patches(self.patches,1,[0,.0015875,.003175],half_y=True)
        b=mesh_from_patches(self.patches[:self.count],1,[0,.0002],half_y=True)
        half=ContactCoupon(h,b,Material(),self.pm,self.patches,self.count,method='shared')
        full_response=self.shared.solve(300000);half_response=half.solve(300000)
        lookup={tuple(np.round(x,14)):i for i,x in enumerate(self.h.points_m)}
        indices=[lookup[tuple(np.round(x,14))] for x in h.points_m]
        self.assertLess(abs(half.report['host_volume_m3']/self.shared.report['host_volume_m3']-.5),1e-12)
        for mode in ('S0','A0'):
            a,b=full_response[mode],half_response[mode]
            self.assertLess(abs(a['voltage_v']-b['voltage_v'])/abs(a['voltage_v']),1e-10)
            x=a['host_displacement_m'].reshape(3,-1)[:,indices];y=b['host_displacement_m'].reshape(3,-1)
            self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(x),1e-10)

    def test_x_even_projection_preserves_voltage_not_complete_field(self):
        h=mesh_from_patches(self.patches,1,[0,.0015875,.003175],half_y=True,quarter_voltage=True)
        b=mesh_from_patches(self.patches[:self.count],1,[0,.0002],half_y=True,quarter_voltage=True)
        quarter=ContactCoupon(h,b,Material(),self.pm,self.patches,self.count,method='shared')
        full=self.shared.solve(300000);projected=quarter.solve(300000)
        for mode in ('S0','A0'):
            self.assertLess(abs(full[mode]['voltage_v']-projected[mode]['voltage_v'])/abs(full[mode]['voltage_v']),1e-10)
            self.assertIn('x-even',projected[mode]['field_scope'])
        self.assertLess(abs(quarter.report['host_volume_m3']/self.shared.report['host_volume_m3']-.25),1e-12)


if __name__=='__main__':unittest.main()
