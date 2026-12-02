import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from examples.defect_fine_reduction_audit import fixture
from traxis.defect_unified_solver import UnifiedDefectSolver,DefectOptions
from traxis.defect_dynamic_transient import CausalPZTPort
from traxis.defect_fine_transient_reference import hann_rational,transient_tail_l2_bound


class UnifiedTransientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=fixture('recessed',True)
        cls.original=UnifiedDefectSolver(cls.model,DefectOptions(pzt_modes=True))
        cls.dynamic=UnifiedDefectSolver(cls.model,DefectOptions(pzt_modes=True,dynamic_condensation=True))

    def test_dynamic_congruence_force_voltage_and_consistent_mass(self):
        b=self.dynamic;a=b.cpu.reference;rng=np.random.default_rng(10)
        t=sparse.block_diag([sparse.eye(b.nh),sparse.csr_matrix(b.cpu.port.phi)])
        x=rng.normal(size=(b.n,2));np.testing.assert_allclose(b.stiffness(x),t.T@a.stiffness(t@x),rtol=2e-9,atol=2e-7)
        expected=(t.T@a.matrices()[1]@t).toarray();scale=1/np.sqrt(expected.diagonal())
        self.assertLess(np.linalg.norm((b.m.toarray()-expected)*scale[:,None]*scale[None,:])/np.sqrt(b.n),2e-10)
        np.testing.assert_allclose(b.observation@x,(a.r.T@self.model.g/self.model.cap)@(t@x),rtol=2e-9,atol=1e-6)
        np.testing.assert_allclose(b.action(x),t.T@a.action(t@x),rtol=2e-9,atol=1e-2)

    def test_causal_internal_recurrence_has_current_interface_feedback(self):
        rng=np.random.default_rng(12);a=rng.normal(size=(15,15));k=a.T@a+np.eye(15);g=rng.normal(size=15)
        port=CausalPZTPort(k,g,1.,5);old=rng.normal(size=10);eta=rng.normal(size=10);ub=rng.normal(size=5);h=.01
        physical=port.phi@eta;old_physical=port.phi@old
        expected=2*physical-old_physical-h*h*(k[5:,5:]@physical+k[5:,:5]@ub)
        np.testing.assert_allclose(port.phi@port.central_step(old,eta,ub,h),expected,rtol=2e-13,atol=2e-13)
        for f in (.01,.1):
            expected=k[:5,:5]-k[:5,5:]@np.linalg.solve(k[5:,5:]-(2*np.pi*f)**2*np.eye(10),k[5:,:5])
            np.testing.assert_allclose(port.dynamic_schur(f),expected,rtol=2e-12,atol=2e-12)
        surface=np.eye(5)*.2;physical=CausalPZTPort(k,g,1.,5,surface_mass=surface)
        f=.1;expected=k[:5,:5]-(2*np.pi*f)**2*surface-k[:5,5:]@np.linalg.solve(k[5:,5:]-(2*np.pi*f)**2*np.eye(10),k[5:,:5])
        np.testing.assert_allclose(physical.dynamic_schur(f),expected,rtol=2e-12,atol=2e-12)
        interior=-np.linalg.solve(k[5:,5:]-(2*np.pi*f)**2*np.eye(10),k[5:,:5]@ub)
        self.assertAlmostEqual(physical.frequency_voltage_row(f)@ub,g@np.r_[ub,interior],places=11)

    def test_mass_closure_and_stability_reject_invalid_choices(self):
        s=self.dynamic;fine=np.zeros(s.n,bool);fine[-s.cpu.port.nr:]=True
        load=np.zeros(s.n);load[-1]=1.;s.validate_partition(fine,load)
        fine[0]=True
        with self.assertRaises(ValueError):s.validate_partition(fine,load)
        with self.assertRaises(ArithmeticError):s.component_trace(np.zeros(s.n),lambda t:0.,1.,2)

    def test_original_sparse_reference_batched_action(self):
        s=UnifiedDefectSolver(self.model);x=np.random.default_rng(16).normal(size=(s.n,2));u=s.projection@x
        from scipy.sparse.linalg import splu
        bi=self.model.bi;di=splu(self.model.di)
        k=self.model.k@u+bi@di.solve(bi.T@u)+self.model.g[:,None]*(self.model.g@u)[None,:]/self.model.cap
        np.testing.assert_allclose(s.m@s.action(x),s.projection.T@k,rtol=2e-10,atol=1e-7)

    def test_hann_rational_identity(self):
        f=300000.;w=2*np.pi*f;nu=np.array([w,1.2*w,.8*w]);a=np.array([.5,-.25,-.25])
        lam=np.array([(2*np.pi*1e6)**2,(2*np.pi*4e6)**2])
        expected=np.sum(a*nu/(lam[:,None]-nu**2),axis=1)
        np.testing.assert_allclose(hann_rational(lam,f),expected,rtol=2e-12,atol=1e-23)

    def test_fused_modal_subcycles_equal_original_lf2(self):
        from traxis.local_time import lf2_step
        s=self.dynamic;op=s.cpu;rng=np.random.default_rng(20)
        current=rng.normal(size=s.n)*1e-10;previous=rng.normal(size=s.n)*1e-10
        fine=np.arange(s.n)>=op.host_dofs;load=np.zeros(s.n);load[fine]=rng.normal(size=fine.sum())*1e-4
        source=lambda t:np.sin(2*np.pi*200000*t)
        for p in (1,2,3,4,8,16):
            expected=lf2_step(previous,current,1e-9,p,s.action,lambda x:s.action(x*fine),fine,load,source,4e-6)
            actual=op.fused_lf2(previous,current,1e-9,p,load,source,4e-6)
            self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),2e-11)

    def test_disjoint_oscillatory_tail_bound(self):
        from traxis.defect_modal_validation import norm_squared
        rng=np.random.default_rng(92);w=2*np.pi*np.array([6.3e6,7.24e6,11.9e6]);b=rng.normal(size=3)+1j*rng.normal(size=3)
        for f in (50000,100000,150000,200000,250000,300000):
            T=5/f;D=350e-6-T;nu=2*np.pi*f*np.array([1.,1.2,.8]);a=rng.normal(size=3)*.02
            on=norm_squared(np.r_[w,nu],np.r_[b,a],np.zeros(6),T)[0]
            off=norm_squared(w,b*(np.cos(w*T)-1),b*np.sin(w*T),D)[0]
            bound=transient_tail_l2_bound(sum(abs(b)),sum(abs(a)),(2*np.pi*6e6)**2,f)
            self.assertGreaterEqual(bound,np.sqrt(on+off))

    def test_fused_global_step_accepts_same_host_forcing(self):
        from traxis.local_time import lf2_step
        s=self.dynamic;op=s.cpu;rng=np.random.default_rng(30);u=rng.normal(size=s.n)*1e-10;old=u.copy();load=rng.normal(size=s.n)*1e-7
        expected=lf2_step(old,u,1e-10,1,s.action,s.action,np.ones(s.n,bool),load,lambda t:1.,0.)
        actual=op.fused_lf2(old,u,1e-10,1,load,lambda t:1.,0.)
        self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),2e-12)

    def test_unrelated_basis_cache_is_preserved(self):
        import tempfile,json
        from pathlib import Path
        from traxis.defect_unified_solver import guard_basis_cache
        root=Path('outputs/defect-unified-transient/unit-cache').resolve();root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            path=Path(temp)/'reference';self.assertTrue(path.resolve().is_relative_to(root))
            path.with_suffix('.json').write_text(json.dumps({'fingerprint':'another-study'}))
            path.with_suffix('.npz').write_bytes(b'preserved prior data')
            with self.assertRaises(ValueError):guard_basis_cache(self.model,path)
            self.assertEqual(path.with_suffix('.npz').read_bytes(),b'preserved prior data')


if __name__=='__main__':unittest.main()
