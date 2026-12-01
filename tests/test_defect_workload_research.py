import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.defect_workload_research import line_restriction,ThicknessSubspace,RestrictedHarmonic
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_extruded_optimization import ConsistentRegionMass
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        patches,count,_=base_patches(cls.pm)
        cls.h=mesh_from_patches(patches,1,[0,.00049375,.001,.002,.003175],half_y=True,quarter_voltage=True)
        cls.b=mesh_from_patches(patches[:count],1,[0,.00001,.00004,.0001,.0002],half_y=True,quarter_voltage=True)

    def test_polynomial_subspace_preserves_endpoints_and_polynomials(self):
        z=np.linspace(0,1,13);r,labels=line_restriction(z,[dict(lo=0.,hi=1.,degree=4)])
        self.assertEqual(r.shape,(13,5))
        self.assertEqual(r[0].nnz,1);self.assertEqual(r[-1].nnz,1)
        for degree in range(5):
            q=np.linalg.lstsq(r.toarray(),z**degree,rcond=None)[0]
            np.testing.assert_allclose(r@q,z**degree,rtol=1e-12,atol=1e-12)
        same,_=line_restriction(z,[dict(lo=0.,hi=1.,degree=12)])
        np.testing.assert_array_equal(same.toarray(),np.eye(13))

    def test_identity_subspace_matches_coupled_reference_all_frequencies(self):
        for depth in (0.,.00049375):
            model=StructuredDefectComponent(recessed_host(self.h,depth),self.b,Material(),self.pm)
            reduced=RestrictedHarmonic(model,ThicknessSubspace(model))
            for f in FREQUENCIES:
                old,new=model.solve(f),reduced.solve(f)
                for mode in ('S0','A0'):
                    self.assertLess(abs(old[mode]['voltage_v']-new[mode]['voltage_v'])/abs(old[mode]['voltage_v']),1e-10)
                    self.assertLess(np.linalg.norm(old[mode]['mechanical_displacement_m']-new[mode]['mechanical_displacement_m'])/np.linalg.norm(old[mode]['mechanical_displacement_m']),1e-10)

    def test_projected_consistent_mass_reuses_exact_region_inverse(self):
        for depth in (0.,.00049375):
            model=StructuredDefectComponent(recessed_host(self.h,depth),self.b,Material(),self.pm)
            p=ThicknessSubspace(model,[dict(lo=.001,hi=.003175,degree=2)],[dict(lo=.00001,hi=.0002,degree=3)])
            m=(p.r.T@model.m@p.r).tocsc();mass=m[p.scalar_columns][:,p.scalar_columns].tocsc()
            inv=ConsistentRegionMass(p.projected_mass_inputs(),len(p.scalar_columns))
            rhs=np.random.default_rng(78).normal(size=(len(p.scalar_columns),3));a=inv.solve(rhs);b=splu(mass).solve(rhs)
            self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(b),2e-11)
            self.assertLess(np.linalg.norm(mass@a-rhs)/np.linalg.norm(rhs),2e-11)

    def test_boundary_lift_is_exact_and_not_polynomial_fitted(self):
        from traxis.defect_workload_research import prescribed_profile
        model=StructuredDefectComponent(recessed_host(self.h),self.b,Material(),self.pm)
        p=ThicknessSubspace(model,[dict(lo=0.,hi=.003175,degree=2)])
        homogeneous,_=p.homogeneous();fixed=model.boundary_indices()[-1]
        self.assertEqual(homogeneous[fixed].nnz,0)
        response=RestrictedHarmonic(model,p).solve(300000)
        for mode in ('S0','A0'):
            lift=prescribed_profile(model,300000,mode)
            np.testing.assert_array_equal(response[mode]['mechanical_displacement_m'][fixed],lift[fixed])

    def test_overlapping_and_non_nodal_interval_are_rejected(self):
        with self.assertRaises(ValueError):line_restriction(np.linspace(0,1,13),[dict(lo=.01,hi=1.,degree=2)])
        with self.assertRaises(ValueError):line_restriction(np.linspace(0,1,13),[dict(lo=0.,hi=1.,degree=2),dict(lo=0.,hi=.5,degree=2)])

    def test_exact_leaf_plane_elimination_with_and_without_restriction(self):
        from traxis.defect_mass_leaf_research import LeafCondensedMass
        for depth in (0.,.00049375):
            model=StructuredDefectComponent(recessed_host(self.h,depth),self.b,Material(),self.pm)
            for slabs in ([],[dict(lo=.001,hi=.003175,degree=2)]):
                space=ThicknessSubspace(model,slabs);reference=ConsistentRegionMass(space.projected_mass_inputs(),len(space.scalar_columns))
                new=LeafCondensedMass(reference);rhs=np.random.default_rng(91).normal(size=(new.n,3))+1j*np.random.default_rng(14).normal(size=(new.n,3))
                x,y=new.solve(rhs),reference.solve(rhs)
                self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(y),1e-11)
                self.assertLess(new.report['core_schur_dofs'],new.report['old_schur_dofs'])

    def test_observable_symmetry_is_exact_and_rejects_broken_physics(self):
        from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
        from copy import copy
        for depth in (0.,.00049375):
            model=StructuredDefectComponent(recessed_host(self.h,depth),self.b,Material(),self.pm)
            space=DiagonalVoltageSubspace(model);reduced=RestrictedHarmonic(model,space)
            for f in FREQUENCIES:
                reference,new=model.solve(f),reduced.solve(f)
                for mode in ('S0','A0'):
                    self.assertLess(abs(reference[mode]['voltage_v']-new[mode]['voltage_v'])/abs(reference[mode]['voltage_v']),1e-10)
            wrong=copy(model);wrong.g=model.g.copy();wrong.g[0]+=max(abs(model.g))
            with self.assertRaises(ValueError):DiagonalVoltageSubspace(wrong)


if __name__=='__main__':unittest.main()
