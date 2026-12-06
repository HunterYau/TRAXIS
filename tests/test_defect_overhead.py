import json,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy import sparse
from traxis.defect_setup_reuse import ArrayCache,digest


class OverheadTests(unittest.TestCase):
    def test_array_cache_exact_and_input_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            cache=ArrayCache(d);a=np.arange(12.,dtype=float).reshape(3,4);calls=[]
            def compute():calls.append(1);return a*2
            np.testing.assert_array_equal(cache.array('test',[a],compute),a*2)
            np.testing.assert_array_equal(cache.array('test',[a],compute),a*2)
            self.assertEqual(len(calls),1)
            cache.array('test',[a+1],compute);self.assertEqual(len(calls),2)
            self.assertEqual([r['hit'] for r in cache.report],[False,True,False])

    def test_cache_corruption_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            c=ArrayCache(d);c.array('x',[np.ones(1)],lambda:np.ones((2,2)))
            path=next(Path(d).glob('*.npy'))
            with path.open('wb') as f:np.save(f,np.zeros((2,2)))
            with self.assertRaises(ValueError):c.array('x',[np.ones(1)],lambda:np.ones((2,2)))

    def test_digest_sparse_representation_and_all_inputs(self):
        a=sparse.eye(4,format='csr');self.assertEqual(digest([a]),digest([a.tocsc()]))
        self.assertNotEqual(digest([a]),digest([-a]));self.assertNotEqual(digest([np.ones(2)]),digest([np.ones(2,dtype='f4')]))

    def test_batched_curved_forms_original_quadrature(self):
        from traxis.defect_scalable_assembly import planar_forms as original
        from traxis.defect_vectorized_forms import planar_forms
        # Curved non-affine Q2 element and a translated duplicate, not a plate.
        xy=np.stack(np.meshgrid(np.linspace(0,.01,3),np.linspace(0,.008,3),indexing='ij'),axis=-1).reshape(-1,2);xy[4,0]+=.0002
        xy=np.r_[xy,xy+[.02,0]];cells=np.arange(18).reshape(2,9)
        for quadrature in (3,6,8):
            ref=original(xy,cells,quadrature,batch=1);got=planar_forms(xy,cells,quadrature,batch=2)
            for a in range(3):
                for b in range(3):self.assertLess(sparse.linalg.norm(got[a][b]-ref[a][b])/max(sparse.linalg.norm(ref[a][b]),1e-300),5e-14)
        bad=xy.copy();bad[:9]=bad[:9].reshape(3,3,2)[::-1].reshape(9,2)
        with self.assertRaises(ValueError):planar_forms(bad,cells,6)

    def test_shared_mass_factory_checks_mapping(self):
        from traxis.defect_setup_reuse import SharedMassFactory
        from traxis.defect_extruded_optimization import ExtrudedOperators
        from types import SimpleNamespace
        xyz=np.stack(np.meshgrid(np.linspace(0,.01,3),np.linspace(0,.01,3),np.linspace(0,.002,3),indexing='ij'),axis=-1).reshape(-1,3)
        mesh=SimpleNamespace(points_m=xyz,hexahedra=np.arange(27)[None],order=2)
        op=ExtrudedOperators(mesh);factory=SharedMassFactory();a=[(op,2700.,sparse.eye(27,format='csr'))]
        first=factory(a,27);self.assertIs(first,factory(a,27))
        other=factory([(op,2701.,a[0][2])],27);self.assertIsNot(first,other)
        self.assertEqual([x['hit'] for x in factory.report],[False,True,False])
        from traxis.defect_setup_reuse import shared_group,SharedGroupedMass
        columns=[np.arange(27)+j*27 for j in range(3)];group=shared_group([first]*3,columns,81)
        self.assertIsInstance(group,SharedGroupedMass);self.assertIsNone(group.fallback)
        b=np.random.default_rng(1).normal(size=(81,2));want=np.concatenate([first.solve(b[c]) for c in columns])
        np.testing.assert_allclose(group.solve(b),want,rtol=2e-13,atol=1e-5);self.assertIsNone(group.fallback)
        self.assertGreater(group.factor.nnz,0);self.assertIsNotNone(group.fallback)

    def test_plan_preserves_physical_and_temporal_settings(self):
        from examples.defect_regional_study import plan
        root=Path(__file__).resolve().parents[1];cfg=json.loads((root/'configs/research/defect-h100-regional-two-mesh.json').read_bytes())
        result=plan(cfg);self.assertEqual(len(result['schedule']),2);self.assertFalse(result['config']['auto_start']);self.assertEqual(result['schedule'][0]['steps'],58800);self.assertFalse(result['config']['regional_operator']['experimental_time_methods_enabled'])

if __name__=='__main__':unittest.main()
