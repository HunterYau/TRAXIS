"""Bounded regression tests for the separate defect research references."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from traxis.defect_accuracy import (elastic_fields,integration_rule,assemble_reference,
    surface_interpolation,research_lamb_profile,difference_metrics)
from traxis.defect_piezo_research import make_component,CoupledDefectReference,charge_diagnostics
from traxis.recess_hex import evaluate_geometry
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_audit import ROOT,host,MAT,PLATE,element_checks


class DefectAccuracyResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host=host()
        cls.material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
        cls.component=make_component(DiskGeometry((0.,0.),.0012,.0002,'top',1),cls.material,sectors=4)
        cls.model=CoupledDefectReference(cls.host,cls.component,[(.0035,.0035),(.0205,.0165)])

    def test_strain_stress_energy_agrees_with_assembled_energy(self):
        rng=np.random.default_rng(381);n=self.host.stiffness.shape[0]
        u=(rng.normal(size=n)+1j*rng.normal(size=n))*1e-9
        fields=elastic_fields(self.host.mesh,u,MAT,6);reference,weights=integration_rule(2,6)
        energy=0.
        for e in range(len(self.host.mesh.element_nodes)):
            jac=evaluate_geometry(self.host.mesh,e,reference)[1]
            energy+=np.sum(fields['mean_elastic_energy_density_j_m3'][e]*weights*np.linalg.det(jac))
        expected=.25*np.vdot(u,self.host.stiffness@u).real
        self.assertLess(abs(energy/expected-1),1e-12)

    def test_exposed_bottom_void_is_rejected(self):
        with self.assertRaises(ValueError):surface_interpolation(self.host.mesh,[[.012,.010]],'bottom')

    def test_all_original_gll_element_columns_match(self):
        self.assertLess(max(r['gll_stiffness_action_relative_error'] for r in element_checks(self.host)),1e-12)

    def test_small_reference_cannot_assemble_production_size(self):
        with self.assertRaises(MemoryError):assemble_reference(self.host.mesh,MAT,max_dofs=10)

    def test_voltage_open_short_loading_limits(self):
        opened=self.model.solve(150000,driven={0:1.})
        shorted=self.model.solve(150000,driven={0:1.,1:0.})
        loaded=self.model.solve(150000,driven={0:1.},loads={1:(1e-3,0.)})
        self.assertLess(abs(opened['free_electrode_charge_c'][1]),1e-21)
        self.assertEqual(shorted['voltage_v'][1],0.)
        self.assertLess(abs(loaded['voltage_v'][1]),abs(opened['voltage_v'][1])*1e-4)
        self.assertLess(opened['residual'],1e-10)

    def test_charge_reconstruction(self):
        result=self.model.solve(250000,driven={0:1.})
        for transform in self.model.maps:
            value=charge_diagnostics(self.component,transform@result['displacement'])
            self.assertLess(value['charge_reconstruction_relative_error'],1e-12)

    def test_300khz_lamb_reference_satisfies_exact_equations(self):
        for mode in ('S0','A0'):
            profile=research_lamb_profile(300000,PLATE.thickness_m,mode,MAT)
            self.assertLess(profile.navier_relative_residual(np.linspace(-PLATE.thickness_m/2,PLATE.thickness_m/2,41)),1e-10)
            self.assertLess(profile.potential_null_relative_residual,1e-10)

    def test_unimplemented_pzt_orientation_is_not_silently_ignored(self):
        with self.assertRaises(ValueError):make_component(DiskGeometry((0.,0.),.0012,.0002,'bottom',-1),self.material,sectors=4)

    def test_near_zero_references_do_not_produce_meaningless_percentages(self):
        self.assertIsNone(difference_metrics([1e-15],[0.],absolute_floor=1e-12)['relative_percent'])

    def test_invalid_load_port_rejected(self):
        with self.assertRaises(ValueError):self.model.solve(150000,driven={0:1.},loads={99:(1e6,0.)})


if __name__=='__main__':unittest.main()
