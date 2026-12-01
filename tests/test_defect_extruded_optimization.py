import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.defect_extruded_optimization import ExtrudedOperators, ConsistentRegionMass, SeparatedDielectric
from traxis.defect_component_optimized import StructuredDefectComponent, isotropic_tensor
from traxis.defect_component_transfer_research import SparsePortDefectComponent, recessed_host, coupled_maps
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches,host_assembly
from traxis.spectral_piezoelectric import assemble
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES


def relative(a,b):return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300)
def sparse_relative(a,b):return sparse.linalg.norm(a-b)/sparse.linalg.norm(b)


class ExtrudedDefectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        cls.patches,cls.count,_=base_patches(cls.pm)
        cls.host=mesh_from_patches(cls.patches,1,[0,.00049375,.0015,.003175],half_y=True,quarter_voltage=True)
        cls.body=mesh_from_patches(cls.patches[:cls.count],1,[0,.00002,.0002],half_y=True,quarter_voltage=True)

    def test_all_bilinear_forms_and_matrix_free_actions(self):
        op=ExtrudedOperators(self.body);c,e,eps=self.pm.stress_charge
        new=op.assemble(c,e,eps,self.pm.density_kg_m3);old=assemble(self.body,self.pm,quadrature_order=6)
        rng=np.random.default_rng(43);forms=op.forms(c,e,eps)
        for name in ('stiffness','mass','coupling','dielectric'):
            self.assertLess(sparse_relative(getattr(new,name),getattr(old,name)),1e-12,name)
            if name=='mass':continue
            for transpose in (False,True):
                a=getattr(old,name);a=a.T if transpose else a
                x=rng.normal(size=(a.shape[1],3))+1j*rng.normal(size=(a.shape[1],3))
                self.assertLess(relative(op.action(forms,x,name,transpose=transpose),a@x),2e-12,name)

    def test_recessed_host_consistent_forms_and_volume(self):
        for depth in (0.,.00049375):
            h=recessed_host(self.host,depth);op=ExtrudedOperators(h)
            a=op.assemble(isotropic_tensor(Material()),np.zeros((3,6)),np.zeros((3,3)),Material().density_kg_m3)
            b=host_assembly(h,Material())
            self.assertLess(sparse_relative(a.stiffness,b.k),2e-12)
            self.assertLess(sparse_relative(a.mass,b.m),2e-12)
            self.assertLess(abs(a.volume_m3/b.volume_m3-1),2e-12)
            self.assertEqual(len(op.regions),1 if depth==0 else 2)

    def test_constrained_mass_inverse_both_trace_directions_and_recess(self):
        rng=np.random.default_rng(17)
        for hsub,bsub in ((1,2),(2,1)):
            host=mesh_from_patches(self.patches,hsub,[0,.00049375,.003175],half_y=True,quarter_voltage=True)
            body=mesh_from_patches(self.patches[:self.count],bsub,[0,.00002,.0002],half_y=True,quarter_voltage=True)
            for depth in (0.,.00049375):
                h=recessed_host(host,depth);hm,t,xyz,components,_=coupled_maps(h,body)
                columns=np.flatnonzero(components==0);hs=hm[:len(h.points_m),:][:,columns];ts=t[:len(body.points_m),:][:,columns]
                ho,bo=ExtrudedOperators(h),ExtrudedOperators(body)
                inverse=ConsistentRegionMass([(ho,2700.,hs),(bo,self.pm.density_kg_m3,ts)],len(columns))
                oldh=host_assembly(h,Material()).m[:len(h.points_m),:len(h.points_m)]
                oldb=assemble(body,self.pm,quadrature_order=6).mass[:len(body.points_m),:len(body.points_m)]
                m=(hs.T@oldh@hs+ts.T@oldb@ts).tocsc();factor=splu(m)
                rhs=rng.normal(size=(len(columns),3));x=inverse.solve(rhs)
                self.assertLess(relative(x,factor.solve(rhs)),2e-11)
                self.assertLess(relative(m@x,rhs),2e-11)
                self.assertGreater(float(np.sum(rhs*x)),0.)

    def test_dielectric_no_truncation_and_electrode_guards(self):
        op=ExtrudedOperators(self.body);c,e,eps=self.pm.stress_charge
        a=assemble(self.body,self.pm,quadrature_order=6);f=SeparatedDielectric(op,eps)
        rng=np.random.default_rng(92);b=rng.normal(size=(len(f.inside),3))+1j*rng.normal(size=(len(f.inside),3))
        ref=splu(a.dielectric[f.inside][:,f.inside].tocsc())
        y=ref.solve(b.real)+1j*ref.solve(b.imag)
        self.assertLess(relative(f.solve(b),y),2e-11)
        eps=eps.copy();eps[0,2]=eps[2,0]=eps[2,2]*.1
        with self.assertRaises(ValueError):SeparatedDielectric(op,eps)

    def test_complete_and_defect_voltage_all_six_frequencies(self):
        recorded=[]
        for depth in (0.,.00049375):
            h=recessed_host(self.host,depth)
            old=SparsePortDefectComponent(h,self.body,Material(),self.pm)
            new=StructuredDefectComponent(h,self.body,Material(),self.pm)
            for name in ('k','m','bi','di'):
                self.assertLess(sparse_relative(getattr(new,name),getattr(old,name)),2e-12,name)
            self.assertLess(relative(new.g,old.g),2e-12)
            values=[]
            for f in FREQUENCIES:
                a,b=old.solve(f),new.solve(f)
                for mode in ('S0','A0'):
                    self.assertLess(abs(a[mode]['voltage_v']-b[mode]['voltage_v'])/abs(a[mode]['voltage_v']),2e-9)
                    self.assertLess(relative(a[mode]['mechanical_displacement_m'],b[mode]['mechanical_displacement_m']),2e-9)
                    self.assertLess(relative(a[mode]['full_potential_v'],b[mode]['full_potential_v']),2e-9)
                    values.append((a[mode]['voltage_v'],b[mode]['voltage_v']))
            recorded.append(np.array(values))
        delta=recorded[1]-recorded[0]
        self.assertLess(float(np.max(abs(delta[:,1]-delta[:,0])/abs(delta[:,0]))),2e-9)

    def test_ineligible_geometry_rejected_without_changing_reference(self):
        mesh=SimpleNamespace(**vars(self.body));mesh.points_m=mesh.points_m.copy()
        mesh.points_m[1,0]+=1e-6
        with self.assertRaises(ValueError):ExtrudedOperators(mesh)

    def test_general_constant_constitutive_tensors_are_not_simplified(self):
        rng=np.random.default_rng(91);a=rng.normal(size=(6,6));b=rng.normal(size=(3,3))
        c=(a.T@a+np.eye(6))*1e10;e=rng.normal(size=(3,6));eps=(b.T@b+np.eye(3))*1e-8
        material=SimpleNamespace(stress_charge=(c,e,eps),density_kg_m3=7850.)
        op=ExtrudedOperators(self.body);new=op.assemble(c,e,eps,7850.);old=assemble(self.body,material,quadrature_order=6)
        for name in ('stiffness','mass','coupling','dielectric'):
            self.assertLess(sparse_relative(getattr(new,name),getattr(old,name)),2e-12)

    def test_constraints_inside_an_eliminated_plane_are_rejected(self):
        op=ExtrudedOperators(self.body);mapping=sparse.eye(op.n,format='csr')
        node=op.regions[0].grid[0,1];mapping.data[mapping.indptr[node]]=.8
        with self.assertRaises(ValueError):ConsistentRegionMass([(op,7850.,mapping)],op.n)


if __name__=='__main__':unittest.main()
