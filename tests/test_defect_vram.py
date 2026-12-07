import unittest
import numpy as np


class VRAMTests(unittest.TestCase):
    def test_physical_configuration_is_unchanged(self):
        import json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        old=json.loads((root/'configs/research/defect-h100-throughput-two-mesh.json').read_bytes())
        new=json.loads((root/'configs/research/defect-h100-vram-two-mesh.json').read_bytes())
        flags=new.pop('vram_profile');self.assertEqual(new,old)
        self.assertTrue(flags['resident_dielectric']);self.assertTrue(flags['gpu_reconstruction'])
    def test_extra_memory_preflight_is_idempotent(self):
        import json,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from examples.defect_vram_study import prepare
        root=Path(__file__).resolve().parents[1]
        cfg=json.loads((root/'configs/research/defect-h100-vram-two-mesh.json').read_bytes())
        state=dict(cases=[dict(mesh=m['id'],memory=dict(device_forecast_bytes=100)) for m in cfg['meshes']])
        with tempfile.TemporaryDirectory() as d,patch('examples.defect_vram_study.regional.prepare',return_value=state):
            one=prepare(cfg,Path(d),builder=None)
            values=[r['memory']['device_forecast_bytes'] for r in one['cases']]
            self.assertGreater(values[1],values[0]);self.assertGreater(values[1],126_000_000)
            two=prepare(cfg,Path(d),builder=None)
            self.assertEqual(values,[r['memory']['device_forecast_bytes'] for r in two['cases']])
    def test_inverse_with_nonidentity_LU_permutations(self):
        from scipy import sparse
        from scipy.sparse.linalg import splu
        from traxis.gpu_resident_dielectric import inverse_block,storage_forecast
        A=sparse.random(35,35,density=.08,random_state=4);A=(A.T@A+sparse.eye(35)).tocsc();f=splu(A,permc_spec='MMD_AT_PLUS_A')
        self.assertFalse(np.array_equal(f.perm_r,np.arange(35)))
        inv,r=inverse_block(f,block=9)
        np.testing.assert_allclose(A@inv,np.eye(35),rtol=1e-12,atol=1e-12)
        self.assertLess(r['residual_one_norm_upper'],1e-11)
        self.assertGreater(storage_forecast(1777,5,2),126_000_000)
        with self.assertRaises(ValueError):storage_forecast(0,2,1)
    def test_physical_time_update_not_overridden(self):
        from traxis.defect_vram_gpu import ResidentPolynomial
        from traxis.defect_throughput_gpu import ThroughputPolynomial
        for method in ('apply','advance','_forces'):
            self.assertIs(getattr(ResidentPolynomial,method),getattr(ThroughputPolynomial,method))
    def test_axis_memory_index_bijection(self):
        for shape in ((5,7,3),(9,5,5)):
            total=int(np.prod(shape));count=2
            for j,n in enumerate(shape):
                stride=int(np.prod(shape[j+1:]));outer=total//(n*stride);at=[]
                for l in range(total*count//n):
                    base=((l//stride)%outer)*n*stride+l%stride+(l//(stride*outer))*total
                    at.extend(base+row*stride for row in range(n))
                np.testing.assert_array_equal(np.sort(at),np.arange(total*count))

if __name__=='__main__':unittest.main()
