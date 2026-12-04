import unittest,tempfile,json
from pathlib import Path
import numpy as np
from scipy import sparse
from traxis.defect_accelerated_time import scalar_cutoff,accepted_step,burst_sources
from traxis.defect_local_inverse_mass import local_inverse

class AccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):Path('outputs').mkdir(exist_ok=True)
    def test_fourth_connected_stability_interval(self):
        self.assertAlmostEqual(scalar_cutoff(),12.)
        for stages in (3,4,8):self.assertGreater(scalar_cutoff('cheb4',stages),12.)
    def test_cutoff_rejects_without_halving(self):
        H=np.sqrt(12)*(1-1e-10);r=dict(qualified=True,method='fourth',H_s=H)
        d=accepted_step(H,dict(lambda_upper_s2=1),r);self.assertFalse(d['automatic_halving']);self.assertEqual(d['H_s'],H)
        with self.assertRaises(ArithmeticError):accepted_step(np.sqrt(12),dict(lambda_upper_s2=1),dict(r,H_s=np.sqrt(12)))
        with self.assertRaises(ArithmeticError):accepted_step(H,dict(lambda_upper_s2=1),dict(r,H_s=H/2))
    def test_actual_burst_is_physical_hann_not_filtered_voltage(self):
        N=58800;H=350e-6/N;cfg=dict(frequencies_hz=list(range(50000,300001,50000)));actual,corrected=burst_sources(cfg,N,H);t=np.arange(N+1)*H
        for f,s in actual.items():
            ref=np.where(t<=5/f,.5*(1-np.cos(2*np.pi*t/(5/f)))*np.sin(2*np.pi*f*t),0.)
            np.testing.assert_allclose(s,ref,atol=3e-15);self.assertGreater(np.linalg.norm(s-corrected[f]),0.)
            self.assertEqual(s[round(5/f/H)],0.)
    def test_symmetric_consistent_mass_inverse_and_verified_cache(self):
        xy=np.stack(np.meshgrid(np.arange(7),np.arange(6),indexing='ij'),axis=-1).reshape(-1,2);n=len(xy)
        A=sparse.diags([np.ones(n-1)*.13,np.ones(n)*2,np.ones(n-1)*.13],[-1,0,1],format='csr')
        with tempfile.TemporaryDirectory(dir=Path('outputs')) as temp:
            s,B,d,report=local_inverse(A,xy,target=8,halo=2,cache=temp);s2,B2,d2,r2=local_inverse(A,xy,target=8,halo=2,cache=temp)
            self.assertTrue(r2['cache_reused']);np.testing.assert_array_equal(B.data,B2.data);self.assertLess(np.linalg.norm((B-B.T).toarray()),1e-15)
            b=np.random.default_rng(99).normal(size=(n,3));rhs=d[:,None]*b;x=B@rhs
            for _ in range(report['fixed_applications']-1):x+=B@(rhs-s@x)
            np.testing.assert_allclose(d[:,None]*x,np.linalg.solve(A.toarray(),b),rtol=1e-12,atol=1e-14)
            self.assertLess(report['analytic_relative_energy_error_upper'],1e-14)
            meta=next(Path(temp).glob('*.json'));data=json.loads(meta.read_bytes());data['sha256']='bad';meta.write_text(json.dumps(data))
            with self.assertRaises(ValueError):local_inverse(A,xy,target=8,halo=2,cache=temp)
    def test_two_mesh_inactive_configuration(self):
        from examples.defect_optimized_study import validate,grid,plan
        p=Path('configs/research/defect-h100-optimized-two-mesh.json');cfg=json.loads(p.read_bytes());validate(cfg);N,H=grid(cfg)
        self.assertEqual(N,58800);self.assertAlmostEqual(H,5.9523809523809525e-9);self.assertTrue(plan(cfg)['launch_inactive'])
        cfg['automatic_additional_runs']=True
        with self.assertRaises(ValueError):validate(cfg)
    def test_source_archive_is_recoverable_and_checksum_verified(self):
        from examples.defect_optimized_study import archive_sources,archived_sources
        cfg=dict(frequencies_hz=list(range(50000,300001,50000)),integration=dict(method='fourth'));N=840;H=350e-6/N
        with tempfile.TemporaryDirectory(dir=Path('outputs')) as temp:
            out=Path(temp);h=archive_sources(cfg,N,H,out);state=dict(config=cfg,N=N,H_s=H,source_sha256=h);actual,forcing=archived_sources(state,out)
            a,b=burst_sources(cfg,N,H)
            for f in a:np.testing.assert_array_equal(a[f],actual[f]);np.testing.assert_array_equal(b[f],forcing[f])
            with (out/'source-signals.npz').open('ab') as f:f.write(b'bad')
            with self.assertRaises(ValueError):archived_sources(state,out)

if __name__=='__main__':unittest.main()
