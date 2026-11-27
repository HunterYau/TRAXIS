import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from traxis.spectral_partial import component
from traxis.spectral_mass_remedies import family,xy_spectral_bounds,chebyshev_plan
from traxis.pzt_receiver import DiskGeometry
from tests.test_quadratic_piezoelectric import material


class MassRemedyTests(unittest.TestCase):
    def test_directional_masses_and_polynomial_bounds(self):
        d=component(DiskGeometry((.02,.02),.005,.0005,'top',1),material(),rings=1,sectors=8,layers=1)
        choices,diagnostics=family(d);self.assertLess(diagnostics['row_sum_vs_gll_relative'],1e-12)
        total=diagnostics['consistent_mass_kg']
        for name,choice in choices.items():
            self.assertAlmostEqual(float(choice.matrix.sum())/total,1.,places=12)
            self.assertGreater(np.linalg.eigvalsh(choice.z_mass).min(),0.)
        for fraction,label in [(1.,'consistent'),(.25,'xy_quarter_consistent_z_consistent'),(.5,'xy_half_consistent_z_consistent')]:
            choice=choices[label];D=choices['gll'].xy_mass.diagonal()
            H=choice.xy_mass.toarray()/np.sqrt(D[:,None]*D[None,:]);values=np.linalg.eigvalsh(H)
            lo,hi=xy_spectral_bounds(d,fraction);self.assertGreaterEqual(values.min(),lo);self.assertLessEqual(values.max(),hi)
            plan=chebyshev_plan(lo,hi)
            t=(values-plan.center)/plan.halfwidth
            poly=np.polynomial.chebyshev.chebval(t,plan.coefficients)
            self.assertLess(max(abs(1-values*poly)),max(plan.inverse_residual_bound*1.1,1e-14))
            self.assertTrue(np.all(poly>0))

    def test_analytic_transient_against_independent_ode_integration(self):
        from scipy.integrate import solve_ivp
        from examples.gll_mass_temporal_remedies import analytic_trace
        rng=np.random.default_rng(182);f=5.;T=5/f;carrier=2*np.pi*f;side=carrier/5
        lam=(2*np.pi*np.array([31.,47.,73.]))**2
        kfc=1000*rng.normal(size=(3,2));mfc=.1*rng.normal(size=(3,2))
        shape=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2));gfree=rng.normal(size=3);gfixed=rng.normal(size=2)
        t=np.linspace(0,1.6*T,1201)
        predicted,state=analytic_trace(lam,np.eye(3),kfc,mfc,shape,gfree,gfixed,2.,f,t)
        def boundary(time):
            if time>T:return np.zeros((2,2)),np.zeros((2,2))
            W=3/8-.5*np.cos(side*time)+.125*np.cos(2*side*time)
            W1=.5*side*np.sin(side*time)-.25*side*np.sin(2*side*time)
            W2=.5*side**2*np.cos(side*time)-.5*side**2*np.cos(2*side*time)
            u=np.real(shape*np.exp(1j*carrier*time)*W)
            udd=np.real(shape*np.exp(1j*carrier*time)*(W2+2j*carrier*W1-carrier**2*W))
            return u,udd
        def ode(time,y):
            u,udd=boundary(time);q=y[:6].reshape(3,2);v=y[6:].reshape(3,2)
            acc=-lam[:,None]*q-kfc@u-mfc@udd
            return np.r_[v.ravel(),acc.ravel()]
        actual=solve_ivp(ode,(0,t[-1]),np.zeros(12),t_eval=t,rtol=2e-10,atol=1e-12,max_step=1/4000)
        self.assertTrue(actual.success)
        q=actual.y[:6].reshape(3,2,-1);observed=np.empty_like(predicted)
        for i,time in enumerate(t):observed[i]=(gfree@q[:,:,i]+gfixed@boundary(time)[0])/2
        self.assertLess(np.linalg.norm(predicted-observed)/np.linalg.norm(observed),2e-8)
        self.assertLess(max(state.tail_energy_relative_drift),1e-12)

if __name__=='__main__':unittest.main()
