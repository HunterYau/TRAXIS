import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest,json,time,copy,struct,base64,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from traxis.defect_launch_geometry import topology_counts,make_mesh
from traxis.defect_launch_stability import accept
from traxis.defect_scientific_recording import BufferedH5,JournalH5,validate_journal
from traxis.defect_scientific_post import host_fields,vtu,VTK_ORDER
from examples.defect_h100_study import validate,grid
ROOT=Path(__file__).resolve().parents[1]


class LaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((ROOT/'configs/research/defect-h100-two-mesh.json').read_bytes());cls.out=ROOT/'outputs/defect-launch-preparation'/f'tests-{time.time_ns()}';cls.out.mkdir(parents=True)
    def test_exact_two_mesh_inactive_schedule(self):
        validate(self.cfg);c=copy.deepcopy(self.cfg);c['meshes'].append(c['meshes'][0].copy())
        with self.assertRaises(ValueError):validate(c)
        for key in ('auto_start','automatic_pod_actions','automatic_additional_runs'):
            c=copy.deepcopy(self.cfg);c[key]=True
            with self.assertRaises(ValueError):validate(c)
    def test_grid_aligns_all_six_burst_endpoints(self):
        N,H=grid(self.cfg)
        self.assertAlmostEqual(N*H,350e-6)
        for f in self.cfg['frequencies_hz']:self.assertLess(abs(5/f/H-round(5/f/H)),1e-7)
    def test_theoretical_cutoff_no_artificial_safety_margin_or_halving(self):
        cert=dict(lambda_upper_s2=1.)
        H=np.nextafter(2.,0.);a=accept(H,cert,dict(qualified=True,H_s=H));self.assertEqual(a['H_s'],H);self.assertFalse(a['step_changed'])
        for H in (2.,2.00001):
            with self.assertRaises(ArithmeticError):accept(H,cert,dict(qualified=True,H_s=H))
        with self.assertRaises(ArithmeticError):accept(1.,cert,dict(qualified=True,H_s=.5))
    def test_topological_counts_against_actual_multicircle_component(self):
        c=copy.deepcopy(self.cfg);c['geometry'].update(dimensions_m=[.006,.006],pzt_radius_m=.0001,patch_halfwidth_m=.0005,bulk_parent_spacing_m=.006,defect_diameter_m=.0004,defect_center_xy_m=[.003,.003])
        c['ports'][0]['center_xy_m']=[.0015,.003];c['ports'][1]['center_xy_m']=[.0045,.003]
        m=dict(subdivisions=1,host_z_m=[0.,.0015,.003175],pzt_z_m=[0.,.0002])
        h,b=make_mesh(c,m);counts=topology_counts(c,m)
        self.assertEqual(len(h.points_m),counts['host_nodes']);self.assertEqual(len(h.hexahedra),counts['host_elements']);self.assertEqual(len(b.points_m),counts['pzt_nodes_each'])
        self.assertAlmostEqual(h.points_m[:,2].max(),.003175)
    def test_buffered_hdf5_bitwise_and_recovery(self):
        import h5py
        path=self.out/'record.h5';a=np.random.default_rng(10).normal(size=(12,5));w=BufferedH5(path,5);w.put(1,a);w.close()
        with h5py.File(path) as f:np.testing.assert_array_equal(f['linear_kernels'][1:],a)
        w=BufferedH5(path,5,completed=7);w.put(8,a[7:]);w.close()
        with h5py.File(path) as f:np.testing.assert_array_equal(f['linear_kernels'][1:],a)
        with self.assertRaises(ValueError):BufferedH5(path,5,completed=100)
        w=BufferedH5(self.out/'nonfinite.h5',2)
        try:
            with self.assertRaises(ArithmeticError):w.put(1,np.array([[1.,np.nan]]))
        finally:w.close()
    def test_q2_strain_stress_units_against_affine_solution(self):
        xyz=np.array([(x,y,z) for x in (0.,.001,.002) for y in (0.,.002,.004) for z in (0.,.0005,.001)])
        u=xyz*np.array([.001,.002,.003]);old=u.copy();material=self.cfg['host_material']
        d=host_fields(xyz,np.arange(27)[None],u,old,1e-9,material)
        np.testing.assert_allclose(d['strain'],[[.001,.002,.003,0.,0.,0.]],atol=1e-17)
        self.assertGreater(d['elastic_energy_density_j_m3'][0],0.);self.assertEqual(d['half_step_kinetic_density_j_m3'][0],0.)
        self.assertAlmostEqual(d['center_scaled_jacobian'][0],1.)
    def test_vtk_connectivity_fp64_binary_and_units(self):
        xyz=np.array([(x,y,z) for x in (0.,1.,2.) for y in (0.,1.,2.) for z in (0.,1.,2.)]);path=self.out/'unit.vtu'
        vtu(path,xyz,np.arange(27)[None],dict(displacement_m=xyz*.001));root=ET.parse(path).getroot()
        connectivity=root.find('.//Cells/DataArray');raw=base64.b64decode(connectivity.text);length=struct.unpack('<Q',raw[:8])[0]
        self.assertEqual(length,27*8);np.testing.assert_array_equal(np.frombuffer(raw[8:],dtype='<i8'),VTK_ORDER)
        self.assertEqual(root.find('.//PointData/DataArray').attrib['type'],'Float64')
        self.assertEqual(connectivity.attrib['NumberOfComponents'],'1')
    def test_atomic_journal_survives_missing_read_view_and_preserves_blocks(self):
        import h5py
        path=self.out/'journal.h5';a=np.random.default_rng(17).normal(size=(12,7));w=JournalH5(path,7);w.put(1,a[:8]);w.put(9,a[8:]);w.close()
        blocks=set(path.parent.glob('linear-kernel-blocks/*.h5'));path.unlink()  # This test's own reconstructible view only.
        w=JournalH5(path,7,completed=7);w.put(8,a[7:]);w.close()
        self.assertTrue(blocks.issubset(set(path.parent.glob('linear-kernel-blocks/*.h5'))))
        with h5py.File(path) as f:np.testing.assert_array_equal(f['linear_kernels'][1:],a)
    def test_missing_virtual_source_is_rejected_instead_of_becoming_zero_data(self):
        path=self.out/'missing-source'/'record.h5';w=JournalH5(path,3);w.put(1,np.ones((4,3)));w.close()
        self.assertEqual(validate_journal(path),(5,3))
        block=next((path.parent/'linear-kernel-blocks').glob('*.h5'));block.rename(block.with_suffix('.preserved'))
        with self.assertRaises(ValueError):validate_journal(path)
    def test_full_mesh_static_checks_are_not_propagation_results(self):
        d=json.loads((ROOT/'docs/evidence/defect-launch-preparation/actual-mesh-checks.json').read_bytes())
        self.assertEqual(len(d['rows']),2)
        for row in d['rows']:
            self.assertEqual(row['propagation_steps'],0);self.assertFalse(row['assembly_of_global_solver'])
            self.assertLess(row['certificate']['maximum_reuse_inflation'],1e-8)
            for contact in row['contacts']:self.assertLess(contact['relative_work_residual'],1e-12)
    def test_new_shape_cache_bound_matches_reference_and_exceeds_assembled_pencil(self):
        from examples.defect_launch_local_check import component
        from traxis.defect_launch_stability import bound
        from traxis.defect_mass_orthogonal_lts import element_stability
        from scipy.linalg import eigh
        p=component();original=element_stability(p);b=bound(p,self.out/'bound-cache')
        self.assertGreaterEqual(b['lambda_upper_s2'],original['lambda_upper_s2']*(1-1e-9))
        K=p.stiffness(np.eye(p.n));actual=eigh((K+K.T)/2,p.m.toarray(),subset_by_index=(p.n-1,p.n-1),eigvals_only=True)[0]
        self.assertGreater(b['lambda_upper_s2'],actual)
        self.assertTrue(bound(p,self.out/'bound-cache')['cache_reused'])


if __name__=='__main__':unittest.main()
