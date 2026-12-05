import unittest
import numpy as np
from scipy import sparse
from traxis.defect_compact_inverse import sparsify,polynomial,certificate

class CompactInverseTests(unittest.TestCase):
    def test_fixed_polynomials_meet_energy_error(self):
        n=35;S=sparse.diags([np.full(n-1,.1),np.ones(n),np.full(n-1,.1)],[-1,0,1],format='csr');inverse=sparse.csr_matrix(np.linalg.inv(S.toarray()))
        for drop in (.0001,.001,.01,.05):
            for method in ('richardson','chebyshev'):
                B,r=sparsify(S,inverse,drop,1e-10,method);b=np.eye(n);x=B@b;k=r['fixed_applications']
                if method=='richardson':
                    for _ in range(1,k):x+=B@(b-S@x)
                else:
                    q=r['contraction_infinity_upper'];rho=q;old=np.zeros_like(x)
                    for _ in range(1,k):
                        nxt=1/(2/q-rho);tmp=(x+2*nxt/q*(B@(b-S@x)))+nxt*rho*(x-old);old,x=x,tmp;rho=nxt
                e=np.linalg.eigvalsh(np.eye(n)-np.linalg.cholesky(S.toarray()).T@x@np.linalg.cholesky(S.toarray()));self.assertLess(abs(e).max(),max(2e-14,2*r['analytic_relative_energy_error_upper']));np.testing.assert_allclose(x,x.T,atol=5e-15)
    def test_invalid_spd_certificate_rejected(self):
        S=sparse.csr_matrix([[1.,.99],[.99,1.]]);B=sparse.eye(2,format='csr')
        with self.assertRaises(ArithmeticError):sparsify(S,B,.1)
    def test_real_physical_matrix_not_mutated(self):
        S=sparse.diags([np.ones(9)*.1,np.ones(10),np.ones(9)*.1],[-1,0,1],format='csr');data=S.data.copy();B=sparse.csr_matrix(np.linalg.inv(S.toarray()));sparsify(S,B,.001);np.testing.assert_array_equal(S.data,data)

if __name__=='__main__':unittest.main()
