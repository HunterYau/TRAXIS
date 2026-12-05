import unittest,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.config import Material
from traxis.defect_regular_stencil import RectangularElastic,line_stencils,patch_corrections,verify_cpu_split

class RegionalTests(unittest.TestCase):
    def test_tensor_stiffness_against_independent_element_assembly(self):
        from traxis.spectral_piezoelectric import element_matrices
        from traxis.defect_component_optimized import isotropic_tensor
        axes=[np.array([0.,.2,.4,.7,1.]),np.array([0.,.3,.6]),np.array([0.,.001,.002])];rect=RectangularElastic(axes,Material());xyz=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3);n=len(xyz);K=np.zeros((3*n,3*n));C=isotropic_tensor(Material());pm=SimpleNamespace(stress_charge=(C,np.zeros((3,6)),np.zeros((3,3))),density_kg_m3=2700.)
        for ix in (0,2):
            cell=np.ravel_multi_index(np.indices((3,3,3)).reshape(3,-1)+np.array([ix,0,0])[:,None],rect.shape);k,*_=element_matrices(xyz[cell],pm,2,6);ids=np.concatenate([cell+j*n for j in range(3)]);K[np.ix_(ids,ids)]+=k
        np.testing.assert_allclose(rect.entries(np.arange(n),np.arange(n)).toarray(),K,rtol=2e-12,atol=1e-4)
        b=np.random.default_rng(1).normal(size=(n,3));got=rect.action(b);want=(K@b.ravel(order='F')).reshape(n,3,order='F');self.assertLess(np.linalg.norm(got-want)/np.linalg.norm(want),2e-13)
        rigid=np.ones((n,3));self.assertLess(np.linalg.norm(rect.action(rigid))/np.linalg.norm(K),2e-14)
        # Free-boundary traction is retained: uniform strain is not a null mode.
        self.assertGreater(np.linalg.norm(rect.action(xyz)),1.)
    def test_actual_component_patch_split(self):
        from examples.defect_acceleration_check import component
        from traxis.defect_capacitance_mass import from_plate
        p,cfg,_=component(1)
        try:
            ref=from_plate(p,cfg,cfg['meshes'][0]);rect=RectangularElastic(ref.background.axes,p.host_material);parts,_=patch_corrections(p,ref,rect);r=verify_cpu_split(p,ref,rect,parts);self.assertLess(r['global_mechanical_relative_error'],2e-12)
        finally:p.close()
    def test_line_support_and_boundary_entries(self):
        r=RectangularElastic([np.linspace(0,1,7)]*3,Material());ids,a=line_stencils(r.forms[0]);out=np.zeros((4,7,7))
        for j in range(7):
            keep=ids[j]>=0;out[:,j,ids[j,keep]]=a[:,j,keep]
        np.testing.assert_array_equal(out,np.array(r.forms[0]))
    def test_bulk_implicit_separation_is_exact(self):
        from traxis.defect_thickness_imex_research import regular_implicit_tensor
        from traxis.defect_extruded_optimization import _line_forms
        axes=[np.linspace(0,.01,5),np.linspace(0,.01,3),np.linspace(0,.003175,5)];material=Material();H=1e-8
        for c in (0,1,2):
            ref=regular_implicit_tensor(axes,material,H,c);f=[_line_forms(x,6) for x in axes];M=material.density_kg_m3*np.kron(np.kron(f[0][0],f[1][0]),f[2][0]);lam,mu=material.lame;a=lam+2*mu if c==2 else mu;M+=H*H/4*a*np.kron(np.kron(f[0][0],f[1][0]),f[2][3]);b=np.random.default_rng(c).normal(size=(ref.n,2));np.testing.assert_allclose(ref.solve(b),np.linalg.solve(M,b),rtol=2e-12,atol=2e-8)
    def test_implicit_stability_energy_and_rejection(self):
        from traxis.defect_thickness_imex_research import ThicknessPZTImplicit
        M=np.eye(4);K=np.diag([1.,2.,3.,4.]);op=ThicknessPZTImplicit(M,K,K,.2);old=np.arange(4.)+.5;u=old.copy();e=op.energy(old,u)
        for _ in range(40):old,u=u,op.step(old,u,np.zeros(4))
        self.assertLess(abs(op.energy(old,u)/e-1),1e-12)
        with self.assertRaises(ArithmeticError):ThicknessPZTImplicit(M,K,np.zeros_like(K),2.)
    def test_reference_time_methods_are_inherited(self):
        from traxis.defect_regional_gpu import RegionalPolynomial
        from traxis.defect_structured_mass_gpu import StructuredPolynomial
        from traxis.defect_tensor_lts_research import TensorSpatialLF2
        from traxis.gpu_defect_complete import DeviceSpatialLF2
        for name in ('apply','advance','_forces'):self.assertIs(getattr(RegionalPolynomial,name),getattr(StructuredPolynomial,name))
        self.assertIs(TensorSpatialLF2.apply,DeviceSpatialLF2.apply)
    def test_two_mesh_physical_configuration_unchanged(self):
        from examples.defect_regional_study import validate,plan
        old=json.loads(Path('configs/research/defect-h100-structured-two-mesh.json').read_bytes());new=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes());plain=dict(new);plain.pop('regional_operator');self.assertEqual(old,plain);validate(new);p=plan(new);self.assertEqual([s['steps'] for s in p['schedule']],[58800,58800]);self.assertTrue(p['launch_inactive']);self.assertFalse(new['automatic_pod_actions']);self.assertFalse(new['regional_operator']['experimental_time_methods_enabled'])

if __name__=='__main__':unittest.main()
