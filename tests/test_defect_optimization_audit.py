import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from examples.defect_fine_reduction_audit import fixture
from traxis.fine_pzt_reduction_research import FineCoupledCMS,ProjectedExactComponent,basis_cache_key
from traxis.grouped_component_mass_research import group_leaf_inverses
from traxis.dynamic_pzt_port_research import DynamicPZTPort,prepare_dynamic_body
from traxis.circular_port_research import circular_trace_basis


class DefectOptimizationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=fixture('intact',True)
        cls.study=FineCoupledCMS(cls.model,full_static=True)

    def test_mass_lift_preserves_contact_work_electrical_and_full_inertia(self):
        model,study=self.model,self.study;rng=np.random.default_rng(56)
        x=rng.normal(size=(study.n,3));u=study.r@x;k,m=study.matrices()
        np.testing.assert_allclose(study.mass.solve(m@x),x,rtol=2e-10,atol=2e-10)
        self.assertLess(np.linalg.norm(study.r.T@(model.m@u)-m@x)/np.linalg.norm(m@x),2e-11)
        self.assertLess(np.linalg.norm(k@x-np.column_stack([study.stiffness(v) for v in x.T]))/np.linalg.norm(k@x),2e-11)
        self.assertEqual(study.r[model.boundary_indices()[-1]].nnz,0)
        q,report=study.voltage_sector(k,m)
        self.assertLess(max(report['symmetry_residuals'].values()),1e-10)
        self.assertLess(np.linalg.norm((q.T@q-sparse.eye(q.shape[1])).data),1e-12)

    def test_direct_sum_mass_matches_scalar_and_intermediate_fallback(self):
        rng=np.random.default_rng(105)
        exact=ProjectedExactComponent(self.model)
        for inputs,cols,n in ((exact.mass,exact.columns,exact.n),(self.study.mass.parts,self.study.mass.columns,self.study.mass.nh)):
            merged=group_leaf_inverses(inputs,cols,n);x=rng.normal(size=(n,3))+1j*rng.normal(size=(n,3));expected=np.empty_like(x)
            for ids,part in zip(cols,inputs):expected[ids]=part.solve(x[ids])
            for value in (merged.solve(x),merged.reference.solve(x)):
                self.assertLess(np.linalg.norm(value-expected)/np.linalg.norm(expected),2e-11)

    def test_cache_key_includes_density_electrodes_and_quadrature(self):
        model=self.model;basis=self.study.basis
        options=dict(degree=4,modes=8,shifts=[0.,100000.,250000.],tolerance=1e-9,full_static=True)
        original=basis_cache_key(model,basis.allowed,options)
        changed=SimpleNamespace(**vars(model));changed.pzt_material=SimpleNamespace(stress_charge=model.pzt_material.stress_charge,density_kg_m3=model.pzt_material.density_kg_m3*1.01)
        self.assertNotEqual(original,basis_cache_key(changed,basis.allowed,options))
        changed=SimpleNamespace(**vars(model));changed.psi=model.psi.copy();changed.psi[model.inside[0]]+=1e-8
        self.assertNotEqual(original,basis_cache_key(changed,basis.allowed,options))
        changed=SimpleNamespace(**vars(model));changed.body_tensor=SimpleNamespace(quadrature=5)
        self.assertNotEqual(original,basis_cache_key(changed,basis.allowed,options))

    def test_dynamic_mixed_port_against_independent_dense_piezo(self):
        model=self.model;idx=self.study.basis;ops=prepare_dynamic_body(model,idx)
        from scipy.sparse.linalg import splu
        k=ops.k.toarray()+ops.bi@splu(model.di).solve(ops.bi.T.toarray());m=ops.mass.toarray();g=ops.g
        rng=np.random.default_rng(88)
        for f in (50000.,300000.):
            port=DynamicPZTPort(model,idx,f,ops);a=k-(2*np.pi*f)**2*m
            ub=rng.normal(size=idx.nb)*1e-9;voltage=.7
            u=np.zeros(len(idx.allowed));u[idx.b]=ub
            u[idx.i]=np.linalg.solve(a[np.ix_(idx.i,idx.i)],-a[np.ix_(idx.i,idx.b)]@ub-g[idx.i]*voltage)
            expected=np.r_[(a@u+g*voltage)[idx.b],g@u-model.cap*voltage]
            actual=port.mixed@np.r_[ub,voltage]
            self.assertLess(np.linalg.norm(actual[:-1]-expected[:-1])/np.linalg.norm(expected[:-1]),2e-10)
            self.assertLess(abs(actual[-1]-expected[-1])/max(abs(expected[-1]),1e-30),2e-10)

    def test_regular_circular_displacement_modes_and_axis_conditions(self):
        idx=self.study.basis;f,labels=circular_trace_basis(self.model,idx)
        n=len(self.model.body.points_m);physical=idx.allowed[idx.b];xy=self.model.body.points_m[physical%n,:2];axis=physical//n
        a=np.linalg.norm(xy,axis=1).max();radial=np.where(axis==0,xy[:,0]/a,np.where(axis==1,xy[:,1]/a,0.))
        np.testing.assert_allclose(f[:,0],radial,atol=1e-14)
        self.assertTrue(np.isfinite(f).all());self.assertEqual(len(labels),f.shape[1])


if __name__=='__main__':unittest.main()
