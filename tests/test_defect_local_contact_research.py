"""Constrained contact enrichment must preserve the original variational space."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from scipy import sparse
from traxis.defect_local_refinement_research import LocalContactHost,couple_local,_coarse_weights
from traxis.defect_contact_research import bounded_coupled_reference
from traxis.defect_accuracy import tensor_basis,elastic_element
from traxis.tensor_hex import element_matrices
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.defect_bond_research import curved_component
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.recess_hex import evaluate_geometry
from examples.defect_physics_phase2 import host,cell_for,MAT,CENTERS
from examples.defect_physics_audit import ROOT


class LocalContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=host();cls.local=LocalContactHost(cls.base,MAT,[0,0,.006,.004],[CENTERS[0]],cells_per_width=2)
        cls.component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),
            PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json')),sectors=8)

    def test_coarse_stiffness_mass_and_volume_are_recovered(self):
        self.assertLess(self.local.report['embedded_coarse_stiffness_relative'],1e-12)
        self.assertLess(self.local.report['embedded_coarse_mass_relative'],1e-12)
        self.assertLess(abs(self.local.report['volume_m3']/self.base.report['volume_m3']-1),1e-12)

    def test_pointwise_hanging_trace_between_nodes(self):
        local=self.local;mesh=local.expanded_mesh;rng=np.random.default_rng(72);u=rng.normal(size=local.n)
        expanded=local.prolongation@u;old=np.zeros(len(local.base.mesh.points_m));old[local.old_keep]=u[:len(local.old_keep)]
        first=len(mesh.element_nodes)-local.report['fine_elements'];tested=0
        for e in range(first,len(mesh.element_nodes)):
            xyz=mesh.points_m[mesh.element_nodes[e]]
            for axis,boundary in ((0,0.),(0,.006),(1,0.),(1,.004)):
                if min(abs(xyz[:,axis]-boundary))>1e-12:continue
                for side in (-1.,1.):
                    ref=np.array([[.173,-.219,.317]]);ref[0,axis]=side
                    point=evaluate_geometry(mesh,int(e),ref)[0][0]
                    if abs(point[axis]-boundary)>1e-12:continue
                    n=tensor_basis(mesh.order,ref)[0][0]
                    value=n@expanded[mesh.element_nodes[e]]
                    ids,w=_coarse_weights(local.base.mesh,local.selected_parents,local.parent_boxes,point)
                    self.assertLess(abs(value-w@old[ids]),1e-11);tested+=1
        self.assertGreater(tested,10)

    def test_full_electromechanical_coarse_space_is_recovered(self):
        centers=[CENTERS[0],CENTERS[1]];coarse=bounded_coupled_reference(self.base,self.component,centers)
        fine=couple_local(self.local,self.component,centers)
        r=sparse.block_diag([sparse.block_diag([self.local.coarse_embedding]*3),sparse.eye(fine.ndof-3*self.local.n)],format='csr')
        for key in ('k','m'):
            error=sparse.linalg.norm(r.T@getattr(fine,key)@r-getattr(coarse,key))/sparse.linalg.norm(getattr(coarse,key))
            self.assertLess(error,1e-12)
        self.assertLess(np.linalg.norm(r.T@fine.g-coarse.g)/np.linalg.norm(coarse.g),1e-12)

    def test_rigid_motion_and_consistent_mass(self):
        xyz=self.local.mesh.points_m;n=self.local.n
        for axis in np.eye(3):
            u=np.cross(axis,xyz).T.ravel()
            self.assertLess(np.linalg.norm(self.local.stiffness@u)/(sparse.linalg.norm(self.local.stiffness)*np.linalg.norm(u)),1e-12)
        x=np.ones(3*n);mass=x@self.local.mass@x
        self.assertLess(abs(mass/(3*MAT.density_kg_m3*self.local.report['volume_m3'])-1),1e-12)

    def test_open_coupled_power_and_charge(self):
        model=couple_local(self.local,self.component,[CENTERS[0],CENTERS[1]])
        patch=OpenCoupledPatch(model,cell_for(self.base.mesh));r=patch.solve(150000,driven={0:1.})
        self.assertLess(r['power_balance_relative'],1e-8)
        self.assertLess(r['residual'],1e-10)
        self.assertLess(abs(r['free_electrode_charge_c'][1]),1e-22)

    def test_fine_exact_integrals_against_independent_gauss(self):
        mesh=self.local.expanded_mesh;e=len(mesh.element_nodes)-self.local.report['fine_elements']
        jac=evaluate_geometry(mesh,int(e),np.zeros((1,3)))[1][0]
        k,m,_=element_matrices(mesh.order,jac,MAT,'exact')
        gk,gm,_=elastic_element(mesh,int(e),MAT,10)
        self.assertLess(np.linalg.norm(k-gk)/np.linalg.norm(gk),1e-12)
        self.assertLess(np.linalg.norm(m-gm)/np.linalg.norm(gm),1e-12)


if __name__=='__main__':unittest.main()
