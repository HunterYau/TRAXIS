import unittest
from types import SimpleNamespace
import numpy as np
from scipy.linalg import solve
from traxis.convergence_time import PolynomialAction
from traxis.convergence_cutoff import analytic_cutoff,weighted_cutoff_ritz,combine_checks,verify


class TheoreticalCutoffTests(unittest.TestCase):
    def screen_diagonal(self,values,**kwargs):
        B=np.diag(values);M=np.diag(np.linspace(.5,2.,len(values)))
        return weighted_cutoff_ritz(np,lambda x:B@x,lambda x:M@x,len(values),ncv=len(values),need_minimum=True,**kwargs)

    def test_no_3p8_margin_and_theoretical_boundary_is_excluded(self):
        for value in (3.8,3.9,3.999,3.99999999):
            self.assertTrue(analytic_cutoff(1.,value,'lts2')['accepted'])
            self.assertEqual(self.screen_diagonal([0.,.1,1.,value])['decision'],'accepted')
        for value in (4.,4.00001):self.assertFalse(analytic_cutoff(1.,value,'lts2')['accepted'])
        self.assertNotEqual(self.screen_diagonal([0.,.1,1.,4.],cycles=2)['decision'],'accepted')

    def test_above_boundary_stops_before_iteration_convergence(self):
        seen=[];r=self.screen_diagonal([0.,.5,1.,4.001],cycles=120,progress=lambda **q:seen.append(q))
        self.assertEqual(r['decision'],'limit_exceeded');self.assertEqual(r['cycles'],1);self.assertEqual(len(seen),1)

    def test_negative_eigenvalue_is_also_unstable(self):
        self.assertEqual(self.screen_diagonal([-.001,.1,1.,3.])['decision'],'negative_mode')

    def test_recurrence_growth_and_modified_energy_confirm_cutoff(self):
        for value in (3.9,3.9999,4.,4.001):
            old=0.;u=1.;energies=[];states=[]
            for _ in range(1000):
                energies.append((u-old)**2+value*u*old);states.append(u)
                old,u=u,2*u-old-value*u
            if value<4:
                self.assertLess(np.ptp(energies)/abs(energies[0]),1e-8)
                self.assertLess(max(abs(np.array(states))),1000)
            elif value==4:self.assertAlmostEqual(abs(states[-1]),1000.)
            else:self.assertGreater(abs(states[-1]),1e6)

    def test_true_residuals_and_weighted_generalized_projection(self):
        rng=np.random.default_rng(7);L=np.diag(np.linspace(1.,2.,9));L[5,4]=.2;M=L@L.T
        U,_=np.linalg.qr(rng.normal(size=(9,9)));S=U@np.diag(np.linspace(.01,3.99,9))@U.T
        B=np.linalg.solve(L.T,S@L.T)
        r=weighted_cutoff_ritz(np,lambda x:B@x,lambda x:M@x,9,ncv=9,need_minimum=True)
        self.assertEqual(r['decision'],'accepted')
        np.testing.assert_allclose([v['value'] for v in r['endpoints']],[.01,3.99],atol=2e-13)
        self.assertLess(max(v['residual'] for v in r['endpoints']),1e-12)

    def test_wrong_metric_is_detected(self):
        B=np.array([[3.,50.,0.],[0.,2.,0.],[0.,0.,1.]])
        with self.assertRaises(ArithmeticError):weighted_cutoff_ritz(np,lambda x:B@x,lambda x:x,3,ncv=3)

    def test_two_start_agreement_uses_residuals_not_old_fixed_tolerance(self):
        def row(value,residual):return dict(decision='accepted',converged=True,endpoints=[dict(value=value,residual=residual)])
        r=combine_checks([row(3.19844,2.5e-5),row(3.19846,2.5e-5)],True)
        self.assertTrue(r['accepted']);self.assertFalse(r['formal_global_ritz_bound'])
        self.assertFalse(combine_checks([row(3.99,1e-5),row(3.98,1e-5)],True)['accepted'])
        self.assertFalse(combine_checks([row(3.99999,2e-5)]*2,True)['accepted'])

    def test_iteration_budget_does_not_fabricate_instability(self):
        B=np.diag(np.linspace(.01,3.99,80))
        r=weighted_cutoff_ritz(np,lambda x:B@x,lambda x:x,80,ncv=4,cycles=1)
        self.assertEqual(r['decision'],'unresolved')
        self.assertFalse(combine_checks([r,r],True)['accepted'])

    def system(self,diagonal,fine):
        n=len(diagonal);M=np.linspace(1.,2.,n);K=np.diag(diagonal)*M[:,None]
        A=np.diag(diagonal)
        class Actions:
            def full_into(self,x,out):out[:]=A@x
            def local_into(self,x,out):out[:]=A@x
        storage=SimpleNamespace(diagonal=M,device_patches=[])
        system=SimpleNamespace(body_patches=[],mass_diagonal=M,stiffness=SimpleNamespace(storage=storage))
        op=PolynomialAction(np,Actions(),np.array(fine),n,1.,'lts2')
        return system,op

    def test_large_conservative_upper_does_not_mean_actual_instability(self):
        system,op=self.system([.1,1.,2.,3.95],[False]*4)
        r=verify(system,op,dict(upper_s2=5.),ncv=4,xp=np)
        self.assertTrue(r['accepted']);self.assertAlmostEqual(r['maximum_estimated_score'],3.95)
        self.assertEqual(r['threshold'],4.);self.assertFalse(r['formal_global_ritz_bound'])

    def test_analytic_acceptance_still_checks_mass_closure_and_AP(self):
        system,op=self.system([.1,.2,.3,.4],[True,False,True,True])
        system.body_patches=[SimpleNamespace(indices=np.array([0,1]))]
        with self.assertRaises(ValueError):verify(system,op,dict(upper_s2=1.),ncv=4,xp=np)
        system.body_patches=[];op.actions.local_into=lambda x,out:out.fill(0.)
        with self.assertRaises(ArithmeticError):verify(system,op,dict(upper_s2=1.),ncv=4,xp=np)

    def test_polynomial_matches_direct_LTS_and_other_reference_methods(self):
        from traxis.local_time import split_lf2_step
        rng=np.random.default_rng(876);X=rng.normal(size=(8,8));K=X.T@X+np.eye(8);M=np.diag(np.linspace(1.,2.,8));A=solve(M,K);fine=np.arange(8)>3;H=.1
        class Actions:
            def full_into(self,x,out):out[:]=A@x
            def local_into(self,x,out):out[:]=A@x
        x=rng.normal(size=8);zero=np.zeros(8)
        op=PolynomialAction(np,Actions(),fine,8,H,'lts2');b=zero.copy();op.apply(x,b)
        direct=split_lf2_step(zero,x,H,2,lambda u:A@u,lambda u:A@(u*fine),fine,zero,lambda t:0.,0.)
        np.testing.assert_allclose(2*x-b,direct,rtol=2e-14,atol=2e-14)
        for method in ('lts2','plain4','cheb4'):
            op=PolynomialAction(np,Actions(),fine,8,H,method);B=np.empty_like(A)
            for j in range(8):op.apply(np.eye(8)[:,j],B[:,j])
            metric=M if method=='lts2' else K
            r=weighted_cutoff_ritz(np,lambda u:B@u,lambda u:metric@u,8,ncv=8,need_minimum=True)
            np.testing.assert_allclose([e['value'] for e in r['endpoints']],np.sort(np.linalg.eigvals(B).real)[[0,-1]],atol=1e-12)

    def test_random_coupled_models_match_complete_spectrum_classification(self):
        for seed in range(12):
            rng=np.random.default_rng(seed);X=rng.normal(size=(9,9));K=X.T@X+np.eye(9);M=np.diag(np.linspace(1.,2.,9));A=solve(M,K);fine=np.arange(9)>3
            class Actions:
                def full_into(self,x,out):out[:]=A@x
                def local_into(self,x,out):out[:]=A@x
            for H in (.08,.5,1.2):
                for method in ('lts2','plain4','cheb4'):
                    op=PolynomialAction(np,Actions(),fine,9,H,method);B=np.empty_like(A)
                    for j in range(9):op.apply(np.eye(9)[:,j],B[:,j])
                    metric=M if method=='lts2' else K;exact=np.sort(np.linalg.eigvals(B).real)
                    r=weighted_cutoff_ritz(np,lambda u:B@u,lambda u:metric@u,9,ncv=9,need_minimum=True)
                    self.assertEqual(r['decision']=='accepted',bool(exact[0]>=0. and exact[-1]<4.),(seed,H,method,exact[[0,-1]],r))


if __name__=='__main__':unittest.main()
