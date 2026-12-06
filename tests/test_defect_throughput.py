import unittest
import numpy as np
from traxis.defect_throughput_gpu import ThroughputPolynomial
from traxis.defect_regional_gpu import RegionalPolynomial


class ThroughputTests(unittest.TestCase):
    def test_candidate_preserves_two_mesh_physical_configuration(self):
        import json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        old=json.loads((root/'configs/research/defect-h100-regional-two-mesh.json').read_bytes());new=json.loads((root/'configs/research/defect-h100-throughput-two-mesh.json').read_bytes())
        flags=new.pop('throughput');self.assertEqual(new,old);self.assertTrue(flags['sparse_lift']);self.assertFalse(flags['async_snapshots'])
    def test_sparse_interface_inverse_and_error_enclosure(self):
        from types import SimpleNamespace
        from scipy import sparse
        from traxis.gpu_sparse_lift_mass import coupling_bound
        with self.assertRaises(ValueError):coupling_bound(None,-1.)
        rng=np.random.default_rng(6)
        for _ in range(8):
            X=rng.normal(size=(7,7));A=X.T@X+np.eye(7);Y=rng.normal(size=(3,3));S=Y.T@Y+np.eye(3);C=rng.normal(size=(7,3))*.3;Ai=np.linalg.inv(A);Si=np.linalg.inv(S);M=np.block([[A,C],[C.T,S+C.T@Ai@C]])
            ref=SimpleNamespace(boundary_background=np.arange(3),background=SimpleNamespace(entries=lambda rows,cols,inverse:Si[np.ix_(rows,cols)]),H=np.zeros((3,3)),parts=[SimpleNamespace(ib=sparse.csr_matrix(C),T=Ai@C)])
            vals,V=np.linalg.eigh(A);root=(V*(1/np.sqrt(vals)))@V.T;E=rng.normal(size=(7,7));E=(E+E.T)/2;E*=1e-11/np.linalg.norm(E,2);B=Ai+root@E@root
            P=np.block([[B+B@C@Si@C.T@B,-B@C@Si],[-Si@C.T@B,Si]]);L=np.linalg.cholesky(M);actual=np.linalg.norm(L.T@(P-np.linalg.inv(M))@L,2);bound=coupling_bound(ref,1e-11)
            self.assertLess(actual,bound['inverse_energy_error_bound'])
            rhs=rng.normal(size=(10,2));v=Ai@rhs[:7];e=Si@(rhs[7:]-C.T@v);u=Ai@(rhs[:7]-C@e);np.testing.assert_allclose(np.r_[u,e],np.linalg.solve(M,rhs),rtol=2e-13,atol=2e-13)
    def test_factory_scope_restored_on_constructor_failure(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        for existing in (False,True):
            p=SimpleNamespace(throughput_options=dict(projection=True))
            if existing:p.reflection_factor_factory='original'
            with patch.object(RegionalPolynomial,'__init__',side_effect=RuntimeError('test')):
                with self.assertRaises(RuntimeError):ThroughputPolynomial(p)
            self.assertEqual(hasattr(p,'reflection_factor_factory'),existing)
            if existing:self.assertEqual(p.reflection_factor_factory,'original')
    def test_linux_preflight_does_not_load_windows_dlls(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from traxis.defect_throughput_environment import cuda_paths
        with TemporaryDirectory() as d,patch('sys.platform','linux'),patch.dict('os.environ',{},clear=False):
            self.assertEqual(cuda_paths(Path(d),Path(d)),[])
    def test_original_physical_update_methods_inherited(self):
        for name in ('advance','apply','_forces'):
            self.assertIs(getattr(ThroughputPolynomial,name),getattr(RegionalPolynomial,name))
    def test_exact_recovery_index_partition(self):
        for n in (19,33,65,305,457):
            for stride in (1,5,7,21):
                outer=3;total=n*stride*outer;nrhs=3;lines=total//n*nrhs;seen=[]
                for l in range(lines):
                    base=((l//stride)%outer)*n*stride+l%stride+(l//(stride*outer))*total
                    for v in range((n+1)//2):
                        seen.append(base+2*v*stride)
                        if v<(n+1)//2-1:seen.append(base+(2*v+1)*stride)
                np.testing.assert_array_equal(np.sort(seen),np.arange(total*nrhs))
    def test_connected_fourth_stability_and_source_endpoints(self):
        from traxis.defect_accelerated_time import scalar_cutoff,burst_sources
        self.assertEqual(scalar_cutoff('fourth'),12.)
        cfg=dict(frequencies_hz=list(range(50000,300001,50000)));N=58800;H=350e-6/N;actual,forcing=burst_sources(cfg,N,H)
        for f in actual:
            end=round(5/f/H);self.assertEqual(actual[f][end],0.);self.assertEqual(forcing[f][end],0.);self.assertFalse(np.any(actual[f][end+1:]));self.assertEqual(len(actual[f]),N+1)

if __name__=='__main__':unittest.main()
