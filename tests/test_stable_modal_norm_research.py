import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
from types import SimpleNamespace
import numpy as np
from traxis.stable_modal_norm_research import positive_norm,stable_compare
from traxis.defect_modal_validation import norm_squared


class StableModalNormTests(unittest.TestCase):
    def test_complex_series_against_independent_analytic_gram(self):
        w=np.array([31.,175.,423.]);s=np.array([1+2j,.2-.3j,1e-4]);c=np.array([.7j,.3,1e-5j]);T=.13
        result=positive_norm(w,s,c,T,relative_target=1e-8);expected=np.sqrt(norm_squared(w,s,c,T)[0])
        self.assertLessEqual(abs(result['norm']-expected),result['absolute_uncertainty']+1e-13)

    def test_large_common_terms_cancel_before_norm(self):
        w=np.array([10.,23.]);T=.2
        a=np.array([1e6,1.]);b=np.array([-1e6,-1.+1e-8]);z=np.zeros(4)
        result=positive_norm(np.r_[w,w],np.r_[a,b],z,T,relative_target=1e-7)
        delta=b[1]+a[1];expected=abs(delta)*np.sqrt(T/2-np.sin(2*23*T)/(4*23))
        self.assertLessEqual(abs(result['norm']-expected),result['absolute_uncertainty'])

    def test_time_synthesis_and_double_precision_trigonometry(self):
        import mpmath as mp
        mp.mp.dps=60
        for x in (1e-4,10.,1000.,170000.):
            for name in ('sin','cos'):
                actual=getattr(np,name)(x);exact=float(getattr(mp,name)(mp.mpf(x)))
                self.assertLess(abs(actual-exact),16*np.finfo(float).eps*max(1.,abs(x)))

    def test_negative_or_nonfinite_frequencies_rejected(self):
        for w in (np.array([-1.]),np.array([np.nan])):
            with self.assertRaises(ValueError):positive_norm(w,np.ones(1),np.zeros(1),1.)

    def test_constant_signal_norm(self):
        result=positive_norm(np.array([0.]),np.array([0.]),np.array([2.+3j]),.5)
        self.assertLess(abs(result['norm']-np.sqrt(6.5)),result['absolute_uncertainty'])


if __name__=='__main__':unittest.main()
