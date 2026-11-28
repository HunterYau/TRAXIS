import unittest
import numpy as np
from scipy.linalg import eigh,expm
from scipy.signal import fftconvolve
from traxis.fourth_lts_research import me4_step,me4_horner,cheb4_step,ME4Component,multilevel_delta,yoshida_chebyshev_step,composition_matrix
from traxis.time_workload_research import fourth_order_step
from traxis.lts_configuration_research import stabilized_split_step


class FourthLTSTests(unittest.TestCase):
    def setUp(self):
        self.A=np.array([[4.,-2.,0.],[-2.,25.,-6.],[0.,-6.,100.]])
        self.fine=np.array([False,True,True]);self.full=lambda x:self.A@x
        self.local=lambda x:self.A@(x*self.fine.reshape((-1,)+(1,)*(x.ndim-1)))

    def test_global_limit_and_counts(self):
        x=np.array([.1,.3,-.2]);f=x*.3;f2=x*.8
        np.testing.assert_allclose(me4_step(x,x,.01,1,self.full,self.local,f,f2),
            fourth_order_step(x,x,.01,self.full,f,f2),rtol=1e-14,atol=1e-14)
        for p in (2,3,4,8):
            count=[0,0]
            def a(v):count[0]+=1;return self.full(v)
            def b(v):count[1]+=1;return self.local(v)
            me4_step(x,x,.01,p,a,b,f,f2)
            self.assertEqual(count,[2,2*p-1])

    def test_independent_published_algorithm(self):
        x=np.array([.1,.3,-.2]);H=.03;p=3;h=H/p
        P=np.diag(self.fine);w1=self.A@(np.eye(3)-P)@x;w2=self.A@(np.eye(3)-P)@self.A@x
        older=x;v=x-h*h/2*self.full(x)+h**4/24*self.full(self.full(x))
        for j in range(1,p):
            v1=-w1+(j*h)**2*w2/2-self.local(v);v2=w2-self.local(v1)
            newer=2*v-older+h*h*v1+h**4/12*v2;older,v=v,newer
        zero=np.zeros(3)
        np.testing.assert_allclose(me4_step(x,x,H,p,self.full,self.local,zero,zero),-x+2*v,atol=1e-15)

    def test_horner_equivalence_and_counts(self):
        rng=np.random.default_rng(623);x=rng.normal(size=3);old=rng.normal(size=3);f=rng.normal(size=3);f2=rng.normal(size=3)
        for p in (1,2,3,4,8):
            for H in (.01,.07,.14):
                count=[0,0]
                def a(v):count[0]+=1;return self.full(v)
                def b(v):count[1]+=1;return self.local(v)
                actual=me4_horner(old,x,H,p,a,b,f,f2)
                np.testing.assert_allclose(actual,me4_step(old,x,H,p,self.full,self.local,f,f2),rtol=1e-12,atol=1e-12)
                self.assertEqual(count,[2,2*(p-1)])

    def test_me4_fourth_order_forcing_and_weighted_energy(self):
        errors=[]
        for H in (.04,.02,.01):
            # exact u(t)=b*cos(2t); nonzero initial acceleration, no fitted shift
            b=np.array([.1,.3,-.2]);u=b.copy();old=b*np.cos(2*H)
            for n in range(round(1/H)):
                f=(self.A-4*np.eye(3))@b*np.cos(2*n*H)
                old,u=u,me4_step(old,u,H,3,self.full,self.local,f,-4*f)
            errors.append(np.linalg.norm(u-b*np.cos(2)))
        self.assertGreater(errors[0]/errors[1],14);self.assertGreater(errors[1]/errors[2],14)
        c=ME4Component(self.A,self.fine,.04,3);self.assertLess(c.symmetry_residual,1e-12)
        old=np.array([.1,.2,.3]);u=np.array([.12,.22,.32]);B=c.B
        def energy(a,b):return .5*(b-a)@self.A@(b-a)+.5*b@self.A@B@a
        start=energy(old,u)
        for _ in range(1000):old,u=u,2*u-old-B@u
        self.assertLess(abs(energy(old,u)/start-1),1e-11)

    def test_source_lift_exact_and_analytic_fourth_order(self):
        c=ME4Component(self.A,self.fine,.02,3);load=np.array([0.,1.,-.2]);q,d=c.lifted(load);d0,d2=c.source_vectors(load)
        N=200;n=np.arange(N+1);s=np.sin(n*.02)**4;s[0]=0
        second=np.empty_like(s);second[0]=(s[1]-2*s[0])/c.H**2
        second[1:-1]=(s[2:]-2*s[1:-1]+s[:-2])/c.H**2
        second[-1]=0
        old=np.zeros(3);u=old.copy();w=u.copy();wold=w.copy();values=[u.copy()];lift=[w.copy()]
        for j in range(N):
            old,u=u,2*u-old-c.B@u+d0*s[j]+d2*second[j]
            wold,w=w,2*w-wold-c.B@w+q*s[j]
            values.append(u.copy());lift.append(w+d*s[j+1])
        np.testing.assert_allclose(values,lift,rtol=1e-9,atol=1e-12)

    def test_nested_limits(self):
        x=np.array([.1,.2,.3]);f=x*.2;zero=np.zeros(3);H=.02
        result=2*x-x+2*multilevel_delta(x,H,3,1,self.full,self.local,lambda x:0*x,f)
        expected=stabilized_split_step(x,x,H,3,self.full,self.local,f)
        np.testing.assert_allclose(result,expected,atol=1e-15)

    def test_composition_fourth_order_and_reversal(self):
        q=np.array([.1,.2,.3]);v=np.array([.3,.2,.1]);zero=lambda t:np.zeros(3)
        exact=expm(np.block([[np.zeros((3,3)),np.eye(3)],[-self.A,np.zeros((3,3))]]))@np.r_[q,v]
        errors=[]
        for H in (.02,.01,.005):
            x=q.copy();w=v.copy();t=0.
            for _ in range(round(1/H)):x,w,t=yoshida_chebyshev_step(x,w,t,H,3,self.full,self.local,zero)
            errors.append(np.linalg.norm(np.r_[x,w]-exact))
        self.assertGreater(errors[0]/errors[1],14);self.assertGreater(errors[1]/errors[2],14)
        x,w,t=yoshida_chebyshev_step(q,v,0.,.01,3,self.full,self.local,zero)
        x,w,t=yoshida_chebyshev_step(x,w,t,-.01,3,self.full,self.local,zero)
        np.testing.assert_allclose(x,q,atol=1e-14);np.testing.assert_allclose(w,v,atol=1e-14)
        T=composition_matrix(self.A,self.fine,.01,3);J=np.block([[np.zeros((3,3)),np.eye(3)],[-np.eye(3),np.zeros((3,3))]])
        self.assertLess(np.linalg.norm(T.T@J@T-J),1e-12)

    def test_no_naive_symmetric_eigh(self):
        c=ME4Component(self.A,self.fine,.1,2)
        self.assertGreater(np.linalg.norm(c.B-c.B.T),1e-7)
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(c.B)),c.eigen,rtol=1e-11,atol=1e-12)

    def test_closed_discrete_trace_matches_direct_and_sparse_observation(self):
        from traxis.discrete_wave_reference import hann_discrete_trace
        from scipy.signal import lfilter
        from examples.time_workload_component_check import pulse
        H=.00017;f=73.;b=np.array([.04,.17,.7]);w=np.array([.1,-.3,.2]);n=np.arange(1301)
        src=pulse(f,n*H,0).real
        direct=sum(wi*lfilter([0.,1.],[1.,-2+bi,1.],src) for wi,bi in zip(w,b))
        expected=hann_discrete_trace(b,w,H,f,n)
        np.testing.assert_allclose(expected,direct,rtol=1e-8,atol=1e-11)
        np.testing.assert_allclose(hann_discrete_trace(b,w,H,f,n[::7]),expected[::7],rtol=1e-12,atol=1e-12)

    def test_fourth_chebyshev_moments_convergence_and_counts(self):
        b=np.array([.1,.3,-.2]);errors=[]
        for H in (.04,.02,.01):
            u=b.copy();old=b*np.cos(2*H)
            for n in range(round(1/H)):
                f=(self.A-4*np.eye(3))@b*np.cos(2*n*H)
                old,u=u,cheb4_step(old,u,H,4,self.full,self.local,f,-4*f)
            errors.append(np.linalg.norm(u-b*np.cos(2)))
        self.assertGreater(errors[0]/errors[1],14);self.assertGreater(errors[1]/errors[2],14)
        for stages in (2,3,4,6,8):
            for nu in (0.,.05,.5):
                c=ME4Component(self.A,self.fine,.02,stages,filter_family='cheb4',nu=nu)
                self.assertLess(c.symmetry_residual,1e-12)
                count=[0,0]
                def a(x):count[0]+=1;return self.full(x)
                def l(x):count[1]+=1;return self.local(x)
                zero=np.zeros(3);actual=cheb4_step(zero,b,.02,stages,a,l,zero,zero,nu)
                np.testing.assert_allclose(actual,2*b-c.B@b,atol=1e-14)
                self.assertEqual(count,[2,stages-2])

    def test_fourth_multilevel_forced_convergence(self):
        from traxis.fourth_lts_research import yoshida_multilevel_step
        P2=np.array([False,False,True]);level2=lambda x:self.A@(x*P2)
        b=np.array([.1,.3,-.2]);errors=[]
        for H in (.02,.01,.005):
            q=b.copy();v=np.zeros(3);t=0.
            def force(t):return (self.A-4*np.eye(3))@b*np.cos(2*t)
            for _ in range(round(1/H)):
                q,v,t=yoshida_multilevel_step(q,v,t,H,2,2,self.full,self.local,level2,force)
            errors.append(np.linalg.norm(q-b*np.cos(2)))
        self.assertGreater(errors[0]/errors[1],14);self.assertGreater(errors[1]/errors[2],14)

    def test_generic_source_vectors_equal_delta_reference(self):
        f=np.array([.3,.1,-.2]);z=np.zeros(3)
        for p in (1,2,4,8):
            c=ME4Component(self.A,self.fine,.07,p);d0,d2=c.source_vectors(f)
            np.testing.assert_allclose(d0,me4_step(z,z,.07,p,self.full,self.local,f,z),rtol=1e-12,atol=1e-15)
            np.testing.assert_allclose(d2,me4_step(z,z,.07,p,self.full,self.local,z,f),rtol=1e-12,atol=1e-15)

    def test_chebyshev_full_fine_scalar_limit_and_coarse_limit(self):
        from numpy.polynomial import Chebyshev
        lam,U=eigh(self.A);H=.1
        for s in (3,4,6):
            for nu in (0.,.05):
                T=Chebyshev.basis(s);delta=1+nu/s**2;omega=6*T.deriv(2)(delta)/T.deriv()(delta);amp=omega*T(delta)/T.deriv()(delta)
                scalar=amp*(1-T(delta-H*H*lam/omega)/T(delta))
                c=ME4Component(self.A,np.ones(3,bool),H,s,filter_family='cheb4',nu=nu)
                np.testing.assert_allclose(c.B,(U*scalar)@U.T,rtol=1e-12,atol=1e-13)
                c=ME4Component(self.A,np.zeros(3,bool),H,s,filter_family='cheb4',nu=nu)
                np.testing.assert_allclose(c.B,H*H*self.A-H**4/12*self.A@self.A,rtol=1e-13,atol=1e-13)

    def test_margin_rejection_is_distinct_from_instability(self):
        c=ME4Component(np.diag([4.,100.]),np.ones(2,bool),.3,6,filter_family='cheb4')
        self.assertTrue(c.theoretically_stable)
        self.assertFalse(c.passes_existing_3p8_margin)
        self.assertFalse(c.stable)

if __name__=='__main__':unittest.main()
