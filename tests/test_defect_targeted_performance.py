import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.defect_factored_mass import factorized_inverse
from traxis.defect_targeted_gpu import stability_decision
from traxis.defect_symmetric_component import verify_mesh_reflection,half_mesh

class TargetedTests(unittest.TestCase):
    def test_fsai_polynomial_is_symmetric_and_exact_to_certificate(self):
        n=31;A=sparse.diags([np.full(n-1,.24),np.full(n,2.),np.full(n-1,.24)],[-1,0,1],format='csr')
        for power in (1,2,3):
            S,G,GT,d,r=factorized_inverse(A,power=power);C=(G@S@GT).toarray();np.testing.assert_allclose(C,C.T,atol=1e-15);self.assertLess(np.linalg.norm(np.diag(C)-1),1e-13)
            lo,hi=r['lower'],r['upper'];ev=np.linalg.eigvalsh(C);self.assertGreater(ev[0],lo);self.assertLess(ev[-1],hi)
            # Independent scalar Chebyshev polynomial, applied through eigh.
            w,U=np.linalg.eigh(C);c=(hi-lo)/2;mid=(hi+lo)/2;k=r['degree'];T=np.polynomial.chebyshev.chebval((mid-w)/c,[0]*k+[1]);den=np.cosh(k*np.arccosh(mid/c));inv=(1-T/den)/w
            X=d[:,None]*(GT@((U*inv)@U.T)@G.toarray())*d[None,:]
            np.testing.assert_allclose(X,np.linalg.inv(A.toarray()),rtol=2e-12,atol=2e-14);np.testing.assert_allclose(X,X.T,atol=1e-15)
    def test_controlled_stability_inflation_is_not_ignored(self):
        bound=dict(lambda_upper_s2=1.);H=np.sqrt(12)*(1-1e-10);receipt=dict(qualified=True,method='fourth',H_s=H)
        with self.assertRaises(ArithmeticError):stability_decision(H,bound,receipt,inverse_error=1e-8)
        H=3.;receipt['H_s']=H;r=stability_decision(H,bound,receipt,inverse_error=1e-8);self.assertEqual(r['H_s'],H);self.assertFalse(r['automatic_halving']);self.assertGreater(r['score'],9.)
    def test_symmetry_checks_connectivity_not_just_nodes(self):
        xyz=np.array([[0,-1,0],[1,-1,0],[0,0,0],[1,0,0],[0,1,0],[1,1,0]],float);cells=np.array([[0,1,2,3],[2,3,4,5]])
        mesh=SimpleNamespace(points_m=xyz,hexahedra=cells);self.assertTrue(verify_mesh_reflection(mesh,0.)['node_and_element_reflection_verified'])
        with self.assertRaises(ValueError):verify_mesh_reflection(SimpleNamespace(points_m=xyz,hexahedra=cells[:1]),0.)
    def test_reflection_may_not_cut_elements(self):
        mesh=SimpleNamespace(points_m=np.array([[0,-1,0],[1,1,0]],float),hexahedra=np.array([[0,1]]))
        with self.assertRaises(ValueError):half_mesh(mesh,0.)
    def test_targeted_schedule_remains_two_manual_meshes(self):
        import json
        from pathlib import Path
        from examples.defect_targeted_study import validate
        from examples.defect_optimized_study import plan
        cfg=json.loads(Path('configs/research/defect-h100-targeted-two-mesh.json').read_bytes());validate(cfg);p=plan(cfg)
        self.assertTrue(p['launch_inactive']);self.assertEqual(len(p['schedule']),2);self.assertEqual([r['steps'] for r in p['schedule']],[58800,58800]);self.assertFalse(cfg['enabled']['pzt_reduction']);self.assertEqual(len(cfg['ports']),2)
        cfg['targeted_mass']['fused']=True
        with self.assertRaises(ValueError):validate(cfg)

if __name__=='__main__':unittest.main()
