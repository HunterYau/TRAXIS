import unittest
import numpy as np
from scipy.integrate import quad,solve_ivp
from traxis.defect_modal_validation import harmonic_gram,norm_squared,hann_coefficients,compare_voltage


class ContinuousModalTests(unittest.TestCase):
    def test_analytic_grams_against_independent_quadrature(self):
        frequencies=np.array([0.,.7,2.3]);ss,cc,sc=harmonic_gram(frequencies,frequencies,1.4)
        for i,a in enumerate(frequencies):
            for j,b in enumerate(frequencies):
                for matrix,fn in ((ss,lambda t:np.sin(a*t)*np.sin(b*t)),(cc,lambda t:np.cos(a*t)*np.cos(b*t)),(sc,lambda t:np.sin(a*t)*np.cos(b*t))):
                    self.assertAlmostEqual(matrix[i,j],quad(fn,0,1.4,epsabs=1e-13)[0],places=12)

    def test_complex_norm_against_independent_quadrature(self):
        w=np.array([.3,1.7,2.8]);s=np.array([1+2j,-.7j,.2]);c=np.array([.5,.4j,.2])
        expected=quad(lambda t:abs(s@np.sin(w*t)+c@np.cos(w*t))**2,0,2.7,epsabs=1e-12)[0]
        value,roundoff=norm_squared(w,s,c,2.7,batch=2)
        self.assertLess(abs(value-expected),max(roundoff,1e-12))

    def test_all_mode_hann_response_matches_numerical_ode(self):
        wn=2*np.pi*.47;f=.3;T=5/f;f0=.9;f2=.03;obs=1.2;direct=.7
        record=hann_coefficients(np.array([wn]),np.array([obs]),np.array([f0]),np.array([f2]),direct,f)
        carrier=np.array([2*np.pi*f,2*np.pi*f+2*np.pi/T,2*np.pi*f-2*np.pi/T]);amplitude=np.array([.5,-.25,-.25])
        def source(t):
            if t>T:return 0.
            return np.sum(amplitude*(f0-f2*carrier**2)*np.sin(carrier*t))
        times=np.linspace(0,24,800)
        solution=solve_ivp(lambda t,y:[y[1],-wn*wn*y[0]+source(t)],(0,24),[0.,0.],t_eval=times,rtol=1e-11,atol=1e-12,method='DOP853')
        actual=[];expected=[]
        for t,x in zip(times,solution.y[0]):
            if t<=T:
                actual.append(record.sine@np.sin(record.omega*t));boundary=direct*np.sum(amplitude*np.sin(carrier*t))
            else:actual.append(record.natural_sine@(np.sin(record.natural_omega*t)-np.sin(record.natural_omega*(t-T))));boundary=0.
            expected.append(obs*x+boundary)
        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-9)
        result=compare_voltage(record,record,recording=24.)
        self.assertLess(result['roundoff_adjusted_error_percent'],.001)


if __name__=='__main__':unittest.main()
