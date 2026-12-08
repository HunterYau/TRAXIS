import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.config import Material
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.defect_high_order_reference import elevate_q2,HighOrderExtrudedOperators,HighOrderComponentPlate,shared_contact_qp
from traxis.defect_extruded_optimization import ExtrudedOperators
from traxis.defect_component_optimized import isotropic_tensor
from traxis.defect_accuracy import elastic_element
from traxis.spectral_piezoelectric import element_matrices


def block(z=(0.,.003175),size=.007,curved=False):
    a=np.linspace(-size/2,size/2,3);zz=np.r_[np.concatenate([[lo,(lo+hi)/2] for lo,hi in zip(z[:-1],z[1:])]),z[-1]]
    xyz=np.stack(np.meshgrid(a,a,zz,indexing='ij'),axis=-1).reshape(-1,3)
    if curved:xyz[:,0]+=.05*size*(1-(2*xyz[:,0]/size)**2)*(2*xyz[:,1]/size)**2
    ids=np.arange(len(xyz)).reshape(3,3,len(zz));cells=np.array([ids[:,:,2*j:2*j+3].ravel() for j in range(len(z)-1)])
    corners=cells.reshape(-1,3,3,3)[:,(0,-1,-1,0,0,-1,-1,0),(0,0,-1,-1,0,0,-1,-1),(0,0,0,0,-1,-1,-1,-1)]
    unique,inverse=np.unique(corners,return_inverse=True)
    return SimpleNamespace(points_m=xyz,hexahedra=cells,element_nodes=cells,order=2,geometry_order=2,
        geometry_points_m=xyz,geometry_elements=cells,corner_points_m=xyz[unique],corner_elements=inverse.reshape(-1,8))


def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


class HighOrderReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.pm=PiezoMaterial.from_profile(read_profile(Path(__file__).resolve().parents[1]/'configs/pzt/nce51-noliac-ver1404.json'))

    def test_q2_retained_adapter_same_forms_by_coordinate_permutation(self):
        mesh=block((0.,.0015,.003175),curved=True);p=elevate_q2(mesh,2);new=HighOrderExtrudedOperators(p,quadrature=6);old=ExtrudedOperators(mesh)
        from scipy.spatial import cKDTree
        d,ids=cKDTree(mesh.points_m).query(p.points_m);self.assertLess(max(d),1e-14)
        a=new.assemble(*self.pm.stress_charge,self.pm.density_kg_m3);b=old.assemble(*self.pm.stress_charge,self.pm.density_kg_m3)
        v=np.concatenate([ids+j*len(ids) for j in range(3)])
        for name,r,c in [('stiffness',v,v),('mass',v,v),('coupling',v,ids),('dielectric',ids,ids)]:
            self.assertLess(sparse.linalg.norm(getattr(a,name)-getattr(b,name)[r][:,c])/sparse.linalg.norm(getattr(a,name)),3e-12)

    def test_high_order_all_blocks_against_independent_3d_quadrature(self):
        for order in (4,5):
            mesh=elevate_q2(block((0.,.0002),curved=True),order);op=HighOrderExtrudedOperators(mesh,quadrature=order+3)
            a=op.assemble(*self.pm.stress_charge,self.pm.density_kg_m3);ids=mesh.hexahedra[0];v=np.concatenate([ids+j*len(ids) for j in range(3)])
            k,m,b,d,volume=element_matrices(mesh.points_m[ids],self.pm,order,order+3)
            for name,expected,r,c in [('stiffness',k,v,v),('mass',np.kron(np.eye(3),m),v,v),('coupling',b,v,ids),('dielectric',d,ids,ids)]:
                self.assertLess(rel(getattr(a,name)[r][:,c].toarray(),expected),3e-12,name)
            forms=op.forms(*self.pm.stress_charge);rng=np.random.default_rng(order)
            for name in ('stiffness','coupling','dielectric'):
                A=getattr(a,name);x=rng.normal(size=(A.shape[1],2))+1j*rng.normal(size=(A.shape[1],2))
                self.assertLess(rel(op.action(forms,x,name),A@x),3e-12)
            self.assertLess(abs(a.volume_m3/volume-1),3e-12)

    def test_curved_elastic_geometry_kept_and_rigid_modes(self):
        for order in (4,5):
            mesh=elevate_q2(block(curved=True),order);op=HighOrderExtrudedOperators(mesh,quadrature=order+3)
            a=op.assemble(isotropic_tensor(Material()),np.zeros((3,6)),np.zeros((3,3)),2700.)
            k,m,_=elastic_element(mesh,0,quadrature=order+3);ids=mesh.hexahedra[0];v=np.concatenate([ids+j*len(ids) for j in range(3)])
            self.assertLess(rel(a.stiffness[v][:,v].toarray(),k),3e-12)
            self.assertLess(rel(a.mass[v][:,v].toarray(),np.kron(np.eye(3),m)),3e-12)
            u=(np.array([1.,2.,3.])+np.cross(np.array([.1,.2,-.3]),mesh.points_m)).T.ravel()
            self.assertLess(np.linalg.norm(a.stiffness@u)/(np.linalg.norm(a.stiffness.data)*np.linalg.norm(u)),3e-13)

    def test_contact_full_faces_and_work_for_top_and_bottom(self):
        for order in (4,5):
            h=elevate_q2(block(),order);b=elevate_q2(block((0.,.0002)),order)
            for surface in ('top','bottom'):
                C,sign,check=shared_contact_qp(h,b,[0.,0.],surface)
                self.assertEqual(check['trace_nodes'],(order+1)**2);self.assertLess(check['relative_work_residual'],1e-14)
                self.assertEqual(C.nnz,(order+1)**2)
            with self.assertRaises(ValueError):shared_contact_qp(h,b,[.0001,0.],'top')

    def test_coupled_mass_electrical_charge_and_reciprocity(self):
        for order in (4,5):
            h=elevate_q2(block(),order);b=elevate_q2(block((0.,.0002)),order)
            plate=HighOrderComponentPlate(h,b,Material(),self.pm,[dict(center_xy_m=[0.,0.],surface='top',driven=True)],quadrature=order+3)
            rng=np.random.default_rng(7);rhs=rng.normal(size=(plate.n,2));actual=plate.grouped_mass.solve(rhs);expected=splu(plate.m.tocsc()).solve(rhs)
            self.assertLess(rel(actual,expected),2e-10)
            electric=rng.normal(size=(plate.bi.shape[1],2));self.assertLess(rel(plate.electric_solve(electric),splu(plate.di).solve(electric)),2e-10)
            self.assertGreater(plate.cap[0],0)
            K=plate.k.toarray()+plate.bi@plate.electric_solve(plate.bi.T.toarray())
            for f in (50000,100000,150000,200000,250000,300000):
                # Full electrostatic Schur, exact consistent mass; small phasor diagnostic.
                A=K-(2*np.pi*f)**2*plate.m.toarray();force=plate.g.toarray()[:,0]
                u=np.linalg.solve(A,force);charge=(plate.g[:,0].T@u-plate.cap[0]).item()
                self.assertTrue(np.isfinite(charge));self.assertLess(rel(A,A.T),1e-12)

if __name__=='__main__':unittest.main()
