import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from examples.defect_coupled_cms_study import coupon,OPTIONS
from traxis.config import Material
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_coupled_cms_research import LocalBasis,CoupledCMS,ExactCouponOperator,mass_orthogonalize


class CoupledReductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.host,cls.body,cls.pzt=coupon()

    def model(self,depth=0.):return StructuredDefectComponent(recessed_host(self.host,depth),self.body,Material(),self.pzt)

    def test_coupled_consistent_mass_and_complete_electrical_action(self):
        rng=np.random.default_rng(38)
        for depth in (0.,.00049375):
            model=self.model(depth)
            for candidate in ('response','response-closed'):
                cms=CoupledCMS(model,**OPTIONS[candidate]);m=(cms.r.T@model.m@cms.r).tocsc()
                rhs=rng.normal(size=(cms.n,3))+1j*rng.normal(size=(cms.n,3))
                lu=splu(m);expected=lu.solve(rhs.real)+1j*lu.solve(rhs.imag);actual=cms.mass.solve(rhs)
                self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),2e-9)
                self.assertLess(np.linalg.norm(m@actual-rhs)/np.linalg.norm(rhs),2e-9)
                x=rng.normal(size=cms.n);u=cms.r@x
                k=cms.r.T@(model.k@u+model.bi@splu(model.di).solve(model.bi.T@u)+model.g*(model.g@u)/model.cap)
                self.assertLess(np.linalg.norm(k-cms.stiffness(x))/np.linalg.norm(k),2e-11)
                self.assertEqual(cms.r[model.boundary_indices()[-1]].nnz,0)

    def test_exact_mass_schur_closure_and_coordinate_equivalence(self):
        m=self.model();a=CoupledCMS(m,**OPTIONS['response-closed'])
        options=dict(OPTIONS['response-closed']);options['mass_decouple']=False;b=CoupledCMS(m,**options)
        self.assertLess(a.report['interface_inertial_schur_relative_error'],1e-10)
        existing=ExactCouponOperator(m)
        for previous,new in zip(existing.mass,a.mass.parts):
            self.assertEqual(previous.matrix.shape,new.matrix.shape)
            self.assertLess(sparse.linalg.norm(previous.matrix-new.matrix)/sparse.linalg.norm(previous.matrix),1e-10)
        # Both bases span the same physical subspace; congruence cannot change
        # harmonic voltages, resonance frequencies, or physical contact trace.
        change=np.linalg.lstsq(b.basis.t,a.basis.t,rcond=None)[0]
        self.assertLess(np.linalg.norm(b.basis.t@change-a.basis.t)/np.linalg.norm(a.basis.t),1e-11)
        np.testing.assert_allclose(change.T@b.basis.m@change,a.basis.m,rtol=1e-9,atol=1e-10)
        for f in (50000.,150000.,300000.):
            nb=a.basis.nb;ub=np.random.default_rng(42).normal(size=nb)*1e-9;volt=[]
            for basis in (a.basis,b.basis):
                k=basis.open_k-(2*np.pi*f)**2*basis.m
                q=np.r_[ub,np.linalg.solve(k[nb:,nb:],-k[nb:,:nb]@ub)];volt.append(basis.g@q/basis.cap)
            self.assertLess(abs(volt[0]-volt[1])/max(abs(volt[0]),1e-30),1e-8)

    def test_reference_reuses_old_exact_optimizations(self):
        m=self.model();ref=ExactCouponOperator(m);x=np.random.default_rng(201).normal(size=ref.n)
        free=ref.free;u=np.zeros(m.nd);u[free]=x;d=splu(m.di)
        force=(m.k@u+m.bi@d.solve(m.bi.T@u)+m.g*(m.g@u)/m.cap)[free]
        actual=ref.action(x);mass=m.m[free][:,free]
        self.assertLess(np.linalg.norm(mass@actual-force)/np.linalg.norm(force),2e-11)

    def test_residual_rank_detection_independent_of_load_units(self):
        rng=np.random.default_rng(41);a=rng.normal(size=(18,18));m=a.T@a+np.eye(18)
        v=rng.normal(size=(18,7));q=mass_orthogonalize(v,m)
        r=mass_orthogonalize(v*np.logspace(-18,18,7),m)
        np.testing.assert_allclose(q@q.T@m,r@r.T@m,atol=1e-11)
        self.assertEqual(mass_orthogonalize(v,m,q).shape[1],0)

    def test_full_internal_basis_is_an_exact_coordinate_change(self):
        c=CoupledCMS(self.model(),modes=0,degree=1).component
        basis=LocalBasis(c,modes=len(c.interior),degree=1)
        self.assertEqual(basis.t.shape,(len(c.m),len(c.m)))
        a=eigh(basis.open_k,basis.m,eigvals_only=True);b=eigh(c.k+np.outer(c.g,c.g)/c.cap,c.m,eigvals_only=True)
        # This isolated mirror-even PZT has a free rigid z translation. Its
        # numerical zero is judged against the spectral roundoff scale.
        self.assertLess(max(abs(a[0]),abs(b[0])),1e-12*b[-1])
        np.testing.assert_allclose(a[1:],b[1:],rtol=5e-10,atol=1.)


if __name__=='__main__':unittest.main()
