import unittest
import numpy as np
from scipy import sparse
from traxis.defect_reflection_orbits import orbit_labels
from traxis.defect_reflection_mass import reflection_blocks


class ReflectionMatchingTests(unittest.TestCase):
    def test_real_defect_rounding_boundary_regression(self):
        center=np.array([.25,.25])
        # Exact coordinates captured from the actual 30-mm recessed Q2 patch.
        xyz=np.array([[x,y,.0015] for x in (.24278861324064893,.25721138675935107)
                      for y in (.23586435507915002,.26413564492085)])
        A=sparse.eye(4,format='csr')*2+sparse.csr_matrix(np.ones((4,4))*.1)
        with self.assertRaises(ValueError):reflection_blocks(A,xyz,center,orbit_matching='rounded-reference')
        before=xyz.copy();Q,inv,r=reflection_blocks(A,xyz,center);rhs=np.arange(12.).reshape(4,3)
        got=sum((q@(v@(q.T@rhs)) for q,v in zip(Q,inv)),np.zeros_like(rhs))
        np.testing.assert_allclose(got,np.linalg.solve(A.toarray(),rhs),rtol=2e-13,atol=2e-13)
        np.testing.assert_array_equal(xyz,before);self.assertLess(r['inverse_energy_error_bound'],1e-10)
    def test_missing_and_ambiguous_nodes_fail_closed(self):
        xyz=np.array([[-.01,-.01,0.],[-.01,.01,0.],[.01,-.01,0.],[.01,.01,0.]])
        with self.assertRaises(ValueError):orbit_labels(xyz[:-1],[0.,0.])
        with self.assertRaises(ValueError):orbit_labels(np.r_[xyz,xyz[:1]],[0.,0.])
        shifted=xyz.copy();shifted[0,0]+=.0001
        with self.assertRaises(ValueError):orbit_labels(shifted,[0.,0.])
    def test_matrix_asymmetry_remains_rejected(self):
        xyz=np.array([[-.01,-.01,0.],[-.01,.01,0.],[.01,-.01,0.],[.01,.01,0.]])
        A=np.eye(4)+np.ones((4,4))*.1;A[-1,-1]*=1.1
        with self.assertRaises(ArithmeticError):reflection_blocks(sparse.csr_matrix(A),xyz,[0.,0.])
    def test_axes_translation_and_node_permutation(self):
        grid=np.linspace(-.01,.01,5);xy=np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1).reshape(-1,2)
        xyz=np.c_[xy,np.zeros(25)];labels=orbit_labels(xyz,[0.,0.])[1];permutation=np.random.default_rng(2).permutation(25)
        moved=np.c_[xy+[.15,.25],np.zeros(25)][permutation];other=orbit_labels(moved,[.15,.25])[1];inverse=np.argsort(permutation)
        # Label numbering may change; compare equivalence relations.
        np.testing.assert_array_equal(labels[:,None]==labels[None,:],other[inverse,None]==other[None,inverse])

if __name__=='__main__':unittest.main()
