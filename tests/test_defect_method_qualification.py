import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.defect_method_qualification import DiscreteBurst,matched_step,waveform,compare,difference
from traxis.defect_modal_validation import hann_coefficients
from traxis.time_workload_research import fourth_order_step
from traxis.fourth_lts_research import cheb4_step


class IndependentQualificationTests(unittest.TestCase):
    def fixture(self):
        omega=2*np.pi*np.array([170000.,410000.,900000.]);g=np.array([.7,.2,.9])
        model=SimpleNamespace(k=np.diag(omega**2)-np.outer(g,g),m=np.eye(3),g=g,cap=1.,
            bi=sparse.csr_matrix((3,0)))
        modal=SimpleNamespace(omega=omega,modes=np.eye(3),p=sparse.eye(3),model=model,
            observation=g,di=SimpleNamespace(solve=lambda x:x))
        return modal,np.array([1e-9,-2e-9,3e-9])

    def test_grid_matches_all_source_endpoints(self):
        h=matched_step(3.87e-9)
        for f in range(50000,300001,50000):self.assertLess(abs(5/f/h-round(5/f/h)),1e-8)
        self.assertLess(abs(350e-6/h-round(350e-6/h)),1e-8)

    def test_closed_recurrence_matches_actual_steps_and_burst_removal(self):
        m,lift=self.fixture();f=300000;H=matched_step(120e-9);T=5/f
        nu=2*np.pi*f*np.array([1.,1.2,.8]);amp=np.array([.5,-.25,-.25])
        force=(-m.omega[:,None]**2*lift[:,None]+lift[:,None]*nu**2)*amp
        a=lambda x:m.omega**2*x
        for method in ('lf2','fourth','cheb4'):
            d=DiscreteBurst(m,H,method,3,mass_lift=False)
            self.assertTrue(d.stable)
            with patch('traxis.defect_workload_research.prescribed_profile',return_value=lift):r=d.coefficients(f,'S0')
            q1=H**3/6*(force@nu)
            if method!='lf2':q1-=H**5/120*((force@nu)*m.omega**2+force@(nu**3))
            old=np.zeros(3);u=q1.copy();samples=[0.,m.observation@u+(m.model.g@lift)*float(amp@np.sin(nu*H))]
            steps=int(round(T/H))+100
            for j in range(1,steps):
                t=j*H;active=j<int(round(T/H));s=force@np.sin(nu*t) if active else np.zeros(3)
                s2=-force@(nu**2*np.sin(nu*t)) if active else np.zeros(3)
                if method=='fourth':new=fourth_order_step(old,u,H,a,s,s2)
                elif method=='cheb4':new=cheb4_step(old,u,H,3,a,a,s,s2)
                else:new=2*u-old+H*H*(s-a(u))
                old,u=u,new;t=(j+1)*H
                direct=(m.model.g@lift)*float(amp@np.sin(nu*t)) if j+1<=round(T/H) else 0.
                samples.append(m.observation@u+direct)
            analytic=waveform(r,np.arange(steps+1)*H)
            self.assertLess(np.linalg.norm(analytic-samples)/np.linalg.norm(samples),2e-10)

    def test_stability_rejects_beyond_first_cutoff(self):
        m,_=self.fixture();d=DiscreteBurst(m,4/m.omega[-1],'fourth')
        self.assertFalse(d.stable)
        with self.assertRaises(ArithmeticError):d.coefficients(50000,'S0')

    def test_complete_waveform_has_expected_fourth_order_refinement(self):
        m,lift=self.fixture();f=150000
        # Use genuine boundary forcing rather than a displacement lift wholly
        # inside the free space (which can cancel the observable exactly).
        m.model.k[0,1]+=2e10;m.model.k[1,0]+=2e10
        f0=-(m.model.k+np.outer(m.model.g,m.model.g))@lift
        ref=hann_coefficients(m.omega,m.observation,f0,-lift,m.model.g@lift,f)
        for method in ('fourth','cheb4'):
            errors=[]
            for target in (80e-9,40e-9,20e-9):
                d=DiscreteBurst(m,matched_step(target),method,3)
                with patch('traxis.defect_workload_research.prescribed_profile',return_value=lift):q=d.coefficients(f,'S0')
                errors.append(compare(ref,q)['error_percent'])
            self.assertGreater(errors[0]/errors[1],10.)
            self.assertGreater(errors[1]/errors[2],10.)

    def test_no_gain_or_phase_fit_in_metrics(self):
        w=np.array([2*np.pi*170000]);r=hann_coefficients(w,np.ones(1),np.ones(1),np.zeros(1),0.,50000)
        other=SimpleNamespace(**vars(r))
        for key in ('sine','cosine','natural_sine'):setattr(other,key,getattr(other,key)*1.005)
        result=compare(r,other)
        self.assertAlmostEqual(result['error_percent'],.5,places=6)
        self.assertGreaterEqual(result['upper_percent']+1e-12,.5)
        z=difference(r,other);self.assertGreater(np.linalg.norm(waveform(z,np.linspace(0,350e-6,1000))),0.)

    def test_verification_tail_allowance_covers_full_series(self):
        from traxis.defect_method_qualification import bounded_norm
        from traxis.defect_modal_validation import norm_squared
        rng=np.random.default_rng(91);w=np.linspace(1e5,2e8,100)
        s=rng.normal(size=100)*np.geomspace(1,1e-12,100);c=s*.2
        value,bound,kept=bounded_norm(w,s,c,350e-6,goal=1e-6)
        exact,noise=norm_squared(w,s,c,350e-6)
        self.assertLess(kept,100)
        self.assertLessEqual(abs(value-np.sqrt(exact)),bound+np.sqrt(noise))

    def test_runtime_boundary_lift_preserves_consistent_mass_equations_and_voltage(self):
        from traxis.defect_boundary_source_qualification import lift_boundary_source
        rng=np.random.default_rng(19);x=rng.normal(size=(6,6));mass=x.T@x+np.eye(6)
        x=rng.normal(size=(6,6));k=x.T@x+np.eye(6);A=np.linalg.solve(mass,k)
        a0=np.linalg.solve(mass,rng.normal(size=6));a2=np.linalg.solve(mass,rng.normal(size=6))
        obs=rng.normal(size=6);port=lift_boundary_source(lambda u:A@u,a0,a2,obs,.7)
        w=rng.normal(size=6);s=.25;s2=-.8;q=w+a2*s
        qdd=-A@w+port.acceleration*s+a2*s2
        np.testing.assert_allclose(qdd+A@q,a0*s+a2*s2,atol=2e-14)
        self.assertAlmostEqual(obs@q+.7*s,obs@w+port.direct_observation*s,places=14)
        with self.assertRaises(TypeError):lift_boundary_source(lambda u:A@u,a0.astype('float32'),a2,obs)


if __name__=='__main__':unittest.main()
