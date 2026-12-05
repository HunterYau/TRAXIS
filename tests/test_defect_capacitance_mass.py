import unittest
import numpy as np
from scipy import sparse
from traxis.defect_capacitance_mass import TensorReference
from traxis.gpu_defect_capacitance_mass import line_reduction
from traxis.defect_reflection_mass import reflection_blocks

class ExactMassTests(unittest.TestCase):
    def test_integration_methods_are_inherited_unchanged(self):
        from traxis.defect_structured_mass_gpu import StructuredPolynomial,StructuredPlate
        from traxis.defect_accelerated_time import PolynomialUniform
        from traxis.defect_accelerated_gpu import AcceleratedPlate
        for name in ('apply','advance','_forces'):
            self.assertIs(getattr(StructuredPolynomial,name),getattr(PolynomialUniform,name))
        self.assertIs(StructuredPlate.apply,AcceleratedPlate.apply)

    def test_manual_schedule_preserves_all_physical_parameters(self):
        import json
        from pathlib import Path
        from examples.defect_structured_study import plan
        old=json.loads(Path('configs/research/defect-h100-targeted-two-mesh.json').read_bytes());new=json.loads(Path('configs/research/defect-h100-structured-two-mesh.json').read_bytes())
        plain=dict(new);plain.pop('structured_mass');self.assertEqual(old,plain)
        p=plan(new);self.assertTrue(p['launch_inactive']);self.assertEqual([r['steps'] for r in p['schedule']],[58800,58800]);self.assertFalse(p['automatic_additional_runs']);self.assertEqual(p['RunPod_operations'],0)

    def test_mass_only_assembly_matches_full_electromechanical_reference(self):
        from examples.defect_acceleration_check import component
        from traxis.defect_mass_only_component import assemble
        p,cfg,_=component(1)
        try:
            q,_,_=assemble(p.host_mesh,p.body_mesh,cfg);cols=p.columns[0];A=p.m[cols][:,cols];D=(A-q.scalar_mass).tocsr()
            self.assertLess(np.linalg.norm(D.data)/np.linalg.norm(A.data),2e-14)
        finally:p.close()

    def test_nonuniform_Q2_PCR_against_independent_solve(self):
        for count in (2,4,9,17):
            endpoints=np.cumsum(np.r_[0.,np.random.default_rng(count).uniform(.5,1.5,count)]);x=np.r_[np.concatenate([[a,(a+b)/2] for a,b in zip(endpoints[:-1],endpoints[1:])]),endpoints[-1]];ref=TensorReference([x,np.array([0.,.5,1.]),np.array([0.,.5,1.])]);M=ref.mass[0];r=line_reduction(M);b=np.random.default_rng(4).normal(size=(len(M),3));nv=(len(M)+1)//2;v=b[::2].copy();v[:-1]-=r['left'][:,None]/r['odd'][:,None]*b[1::2];v[1:]-=r['right'][:,None]/r['odd'][:,None]*b[1::2]
            for jump,a,c in r['stages']:
                out=v.copy();out[jump:]+=a[jump:,None]*v[:-jump];out[:-jump]+=c[:-jump,None]*v[jump:];v=out
            v/=r['diagonal'][:,None];got=np.empty_like(b);got[::2]=v;got[1::2]=(b[1::2]-r['left'][:,None]*v[:-1]-r['right'][:,None]*v[1:])/r['odd'][:,None];np.testing.assert_allclose(got,np.linalg.solve(M,b),rtol=2e-13,atol=2e-13)
    def test_all_reflection_sectors_reconstruct_arbitrary_rhs(self):
        x=np.linspace(-1,1,5);xyz=np.c_[np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2),np.zeros(25)];T=TensorReference([x,x,np.array([0.,.5,1.])]);A=sparse.kron(T.mass[0],T.mass[1],format='csr');Q,inverse,r=reflection_blocks(A,xyz,[0.,0.]);b=np.random.default_rng(12).normal(size=(25,3));got=sum((q@(a@(q.T@b)) for q,a in zip(Q,inverse)),np.zeros_like(b));np.testing.assert_allclose(got,np.linalg.solve(A.toarray(),b),rtol=1e-12,atol=1e-12);self.assertTrue(r['all_four_sectors_retained'])
        altered=A.copy().tolil();altered[0,0]*=1.01
        with self.assertRaises(ArithmeticError):reflection_blocks(altered.tocsr(),xyz,[0.,0.])

if __name__=='__main__':unittest.main()
