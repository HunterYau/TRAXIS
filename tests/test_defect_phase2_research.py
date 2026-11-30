"""Small analytical/component tests; no full plate, production or RunPod."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from scipy import sparse
from traxis.config import Material
from traxis.defect_bond_research import curved_component,resolved_bond
from traxis.defect_electrical_fields import fields
from traxis.defect_ports_research import WaveguideCell,OpenCoupledPatch
from traxis.defect_scattering_diagnostics import mechanical_reference,uniform_host,nested_mesh
from traxis.defect_contact_research import contact_integrals,displacement_gap,bounded_coupled_reference,affine_surface_batch
from traxis.defect_accuracy import surface_interpolation
from traxis.defect_accuracy import assemble_reference
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_audit import ROOT
from examples.defect_physics_phase2 import host,MAT


class DefectPhase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        cls.component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),material,sectors=8)
        cls.host=host()
        cls.cell=WaveguideCell([0,.004,.008,.012],[0,.0012,.003175],.001,MAT)

    def test_discrete_uniform_waveguide_is_reflectionless(self):
        patch=OpenCoupledPatch(mechanical_reference(uniform_host(self.cell,3)),self.cell)
        for side in ('left','right'):
            for mode in ('S0','A0','SH0'):
                r=patch.solve(150000,incident=mode,incident_side=side)
                self.assertLess(r['reflected_fraction'],1e-12)
                self.assertLess(abs(r['transmitted_fraction']-1),1e-10)
                self.assertLess(r['power_balance_relative'],1e-10)

    def test_port_polynomial_reciprocity_and_passivity(self):
        for port in self.cell.ports(300000):
            self.assertLess(port.recurrence_relative,1e-11)
            self.assertLess(port.symmetry_relative,1e-10)
            self.assertGreater(port.minimum_flux_eigenvalue,-1e-8)

    def test_exact_SH0_speed_is_approached_under_axial_refinement(self):
        fine=WaveguideCell([0,.004,.008,.012],[0,.0012,.003175],.0005,MAT)
        coarse_error=self.cell.ports(300000)[0].fundamental('SH0')['wavenumber_relative_percent']
        fine_error=fine.ports(300000)[0].fundamental('SH0')['wavenumber_relative_percent']
        self.assertGreater(coarse_error/fine_error,12.)

    def test_mortar_affine_reproduction_work_and_orthogonality(self):
        contact=contact_integrals(self.host.mesh,self.component,np.array([.0058,.0038]),quadrature=5)
        t=contact['projection'];xyz=self.host.mesh.points_m;target=self.component.mesh.points_m[self.component.lower,:2]+[.0058,.0038]
        self.assertLess(np.max(abs(t@xyz[:,:2]-target)),1e-12)
        self.assertLess(contact['weak_residual_relative'],1e-12)
        rng=np.random.default_rng(731);u=rng.normal(size=len(xyz));f=rng.normal(size=t.shape[0])
        self.assertLess(abs((t@u)@f-u@(t.T@f)),1e-12)
        diagnostic=displacement_gap(contact,xyz,t)
        self.assertLess(diagnostic['weak_gap_relative'],1e-10)

    def test_resolved_bond_mass_and_normal_energy(self):
        bondmat=Material(3e9,.35,1200);c=self.component;b=resolved_bond(c,20e-6,bondmat)
        n=len(c.mesh.points_m);nb=len(b.mesh.points_m);ones=np.ones(nb)
        mass=float(ones@b.scalar_mass@ones);old=float(np.ones(n)@c.scalar_mass@np.ones(n))
        self.assertLess(abs((mass-old)/b.report['bond_mass_kg']-1),1e-11)
        u=np.zeros((3,nb));u[2]=b.mesh.points_m[:,2]*1e-4
        old_u=u[:,:n].ravel();new=u.ravel()
        energy=.5*(new@b.stiffness@new-old_u@c.stiffness@old_u)
        lam,mu=bondmat.lame;expected=.5*(lam+2*mu)*1e-8*b.report['bond_volume_m3']
        self.assertLess(abs(energy/expected-1),1e-10)

    def test_electrical_potential_charge_and_internal_energy(self):
        rng=np.random.default_rng(83);n=len(self.component.mesh.points_m)
        u=(rng.normal(size=3*n)+1j*rng.normal(size=3*n))*1e-9
        r=fields(self.component,u,1+.2j)
        self.assertLess(r['energy_identity_relative'],1e-12)
        self.assertLess(r['strain_charge_reconstruction_relative'],1e-12)
        self.assertLess(r['electrode_charge_reconstruction_relative'],1e-12)

    def test_h_refinement_preserves_geometry_volume_and_affine_energy(self):
        fine=assemble_reference(nested_mesh(self.host.mesh,(2,2,1)),MAT,10)
        self.assertLess(abs(fine.report['volume_m3']/self.host.report['volume_m3']-1),1e-12)
        for h in (self.host,fine):
            gradient=np.array([[.1,-.03,.02],[.01,.2,.04],[.05,-.01,.15]])
            u=(h.mesh.points_m@gradient.T).T.ravel();strain=(gradient+gradient.T)/2
            lam,mu=MAT.lame;expected=h.report['volume_m3']*(mu*np.sum(strain**2)+lam*np.trace(strain)**2/2)
            self.assertLess(abs((.5*u@h.stiffness@u)/expected-1),1e-10)

    def test_separate_assembly_matches_original_reference(self):
        centers=[(.003,.003),(.013,.009)]
        old=bounded_coupled_reference(self.host,self.component,centers)
        new=bounded_coupled_reference(self.host,self.component,centers,force_direct=True)
        for key in ('k','m'):
            self.assertLess(sparse.linalg.norm(getattr(old,key)-getattr(new,key))/sparse.linalg.norm(getattr(old,key)),1e-14)
        self.assertLess(np.linalg.norm(old.g-new.g)/np.linalg.norm(old.g),1e-14)

    def test_affine_batch_matches_generic_trace_with_curved_fallback(self):
        points=np.array([[.003,.003],[.008,.006],[.007,.005],[.013,.009],[.006,.004]])
        old=surface_interpolation(self.host.mesh,points);new=affine_surface_batch(self.host.mesh,points)
        self.assertLess(sparse.linalg.norm(old-new),1e-11)


if __name__=='__main__':unittest.main()
