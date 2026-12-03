import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from traxis.defect_complete_solver import CompleteDefectSolver
from traxis.defect_complete_layout import CompleteDefectivePlate,shared_contact
from traxis.defect_layout_mesh import tiled_layout
from traxis.defect_rectangular_atlas import rectangular_atlas
from traxis.defect_atlas_extrusion import extrude_atlas
from traxis.defect_scalable_assembly import ScalableExtrudedOperators
from traxis.defect_extruded_optimization import ExtrudedOperators
from traxis.defect_mass_orthogonal_lts import MassOrthogonalPartition,element_stability
from traxis.defect_fullplate_runtime import ExactPlateExecution
from traxis.local_time import lf2_step
from traxis.config import Material
from examples.defect_complete_integration_check import material,component


class CompleteSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm=material();cls.plate=component();cls.solver=CompleteDefectSolver.from_plate(cls.plate);cls.part=cls.solver.spatial_partition()

    def test_scalable_exact_forms_match_reference(self):
        p=self.plate;new=ScalableExtrudedOperators(p.host_mesh);old=ExtrudedOperators(p.host_mesh)
        c,e,eps=self.pm.stress_charge
        for mesh in (p.host_mesh,p.body_mesh):
            a=ScalableExtrudedOperators(mesh).assemble(c,e,eps,7800.);b=ExtrudedOperators(mesh).assemble(c,e,eps,7800.)
            for name in ('stiffness','mass','coupling','dielectric'):
                aa=getattr(a,name);bb=getattr(b,name);self.assertLess(sparse.linalg.norm(aa-bb)/sparse.linalg.norm(bb),2e-12)
        with self.assertRaises(MemoryError):ScalableExtrudedOperators(p.host_mesh,host_budget_bytes=1)

    def test_mass_projector_and_force_contract(self):
        p=self.plate;part=self.part;rng=np.random.default_rng(2);x=rng.normal(size=(p.n,2));y=part.project(x)
        np.testing.assert_allclose(part.project(y),y,rtol=2e-12,atol=1e-12)
        a=x[:,0]@(p.m@part.project(x[:,1]));b=part.project(x[:,0])@(p.m@x[:,1]);self.assertLess(abs(a-b),1e-18)
        np.testing.assert_allclose(part.unlift(part.lift(x)),x,rtol=2e-12,atol=1e-12)
        force=p.drive_force(np.ones(1));_,res=part.check_force(force);self.assertLess(res,1e-12)
        force[part.coarse[0]]=1.
        with self.assertRaises(ValueError):part.check_force(force)
        with self.assertRaises(ValueError):part.step(x[:,0],x[:,1],1e-10,np.zeros(p.n),lambda t:0.,0.,ratio=4)

    def test_top_bottom_contacts_have_complete_parametric_faces(self):
        h,b,c=tiled_layout(self.pm,tiles=(1,1))
        for side in ('top','bottom'):
            t,R,receipt=shared_contact(h,b,c[0],side)
            self.assertTrue(receipt['parametric_face_orientation_verified']);self.assertLess(receipt['relative_work_residual'],1e-14)
        shifted=c[0]+[1e-5,0.]
        with self.assertRaises(ValueError):shared_contact(h,b,shifted,'top')

    def test_no_fictitious_bottom_tie_to_recess_floor(self):
        p=self.plate
        with self.assertRaises(ValueError):shared_contact(p.host_mesh,p.body_mesh,[.003,.003],'bottom')

    def test_constrained_complete_model_has_column_aligned_partition(self):
        h,b,c=tiled_layout(self.pm,tiles=(1,1),zknots=(0.,.003175));nh=len(h.points_m)
        fixed=np.concatenate([np.flatnonzero(abs(h.points_m[:,0])<1e-13)+axis*nh for axis in range(3)])
        p=CompleteDefectivePlate(h,b,Material(),self.pm,[dict(center_xy_m=c[0].tolist(),surface='top',driven=True),dict(center_xy_m=c[0].tolist(),surface='bottom')],fixed=fixed)
        part=MassOrthogonalPartition(p,p.fine_columns());x=np.random.default_rng(4).normal(size=len(part.coarse))
        np.testing.assert_allclose(part.solve_coarse(part.mcc@x),x,rtol=2e-11,atol=2e-11)
        acceleration,res=part.check_force(p.drive_force(np.array([1.,0.])));self.assertLess(res,1e-12)

    def test_rotated_complete_layout_retains_rigid_body_motion(self):
        h,b,c=tiled_layout(self.pm,tiles=(1,1));ports=[dict(center_xy_m=c[0].tolist(),surface='top'),dict(center_xy_m=c[0].tolist(),surface='bottom')]
        p=CompleteDefectivePlate(h,b,Material(),self.pm,ports);nh=len(h.points_m);nb=len(b.points_m);inside=np.flatnonzero(b.points_m[:,2]>1e-14)
        axis=np.array([.2,-.4,.3]);translation=np.array([1.,2.,3.]);physical=[(translation+np.cross(axis,h.points_m)).T.ravel()]
        for port in ports:
            R=np.diag([1.,1.,1.]) if port['surface']=='top' else np.diag([1.,-1.,-1.]);origin=np.r_[c[0],h.points_m[:,2].max() if port['surface']=='top' else h.points_m[:,2].min()]
            world=b.points_m@R.T+origin;local=(translation+np.cross(axis,world))@R;physical.append(local[inside].T.ravel())
        u=np.concatenate(physical);res=np.linalg.norm(p.stiffness(u))/max(np.linalg.norm(p.k.data)*np.linalg.norm(u),1e-300)
        self.assertLess(res,1e-13)
        self.assertLess(np.linalg.norm(p.g.T@u)/(np.linalg.norm(p.g.data)*np.linalg.norm(u)),1e-13)

    def test_unified_frontend_and_stability_cache(self):
        self.assertIs(self.solver.spatial_partition(),self.part)
        a=self.solver.stability_bounds();b=self.solver.stability_bounds();self.assertEqual(a,b)
        self.assertTrue(self.solver.report['exact_formulation']);self.assertFalse(self.solver.report['full_system_accuracy_validated'])

    def test_rectangular_conforming_external_patch_faces(self):
        h,b=rectangular_atlas(self.pm,[.018,.012],[[.006,.006],[.012,.006]],defect_centers=[[.006,.006]])
        for c in ([.006,.006],[.012,.006]):shared_contact(h,b,c,'top')
        self.assertAlmostEqual(np.ptp(h.points_m[:,0]),.018);self.assertAlmostEqual(np.ptp(h.points_m[:,1]),.012)
        edges={}
        # In the planar top mesh each interior edge must have TWO incidences.
        for ids in h.hexahedra:
            face=ids.reshape(3,3,3)[:,:,-1]
            if not np.all(abs(h.points_m[face,2]-.003175)<1e-13):continue
            for edge in (face[0,:],face[-1,:],face[:,0],face[:,-1]):edges[tuple(sorted(map(int,edge)))]=edges.get(tuple(sorted(map(int,edge))),0)+1
        for nodes,count in edges.items():
            xy=h.points_m[list(nodes),:2];boundary=any(np.max(abs(xy[:,a]-value))<1e-13 for a in range(2) for value in (0.,[.018,.012][a]))
            self.assertEqual(count,1 if boundary else 2)

    def test_execution_is_not_implicitly_authorized(self):
        fake=ExactPlateExecution.__new__(ExactPlateExecution);fake.plate=SimpleNamespace(n=10000)
        with self.assertRaises(PermissionError):fake.run(Path('outputs/never-written'))
        with self.assertRaises(ValueError):fake.run(Path('outputs/never-written'),component_only=True)

    def test_analytic_discrete_transient_matches_original_recurrence(self):
        from examples.defect_complete_temporal_check import discrete_coefficients
        rng=np.random.default_rng(33);a=rng.normal(size=(4,4));m=a.T@a+np.eye(4);a=rng.normal(size=(4,4));k=a.T@a+np.eye(4);A=np.linalg.solve(m,k)
        plate=SimpleNamespace(n=4,m=sparse.csc_matrix(m));part=MassOrthogonalPartition(plate,np.array([False,True,True,True]),structured=False)
        force=np.array([0.,1.,-.5,.2]);load=np.linalg.solve(m,force);obs=rng.normal(size=4);H=.01;f=2.5;T=5/f
        B=H*H*A-H**4/16*A@part.project(A);coeff=discrete_coefficients(B,m,load,obs,H,f,APload=A@part.project(load))
        src=lambda t:.5*(1-np.cos(2*np.pi*t/T))*np.sin(2*np.pi*f*t) if 0<=t<=T else 0.
        u=np.zeros(4);old=u.copy();samples=[0.]
        for j in range(300):new=lf2_step(old,u,H,2,lambda x:A@x,lambda x:A@part.project(x),np.ones(4,bool),load,src,j*H);old,u=u,new;samples.append(obs@u)
        times=np.arange(301)*H;expected=[]
        for t in times:
            if t<=T:expected.append(coeff.sine@np.sin(coeff.omega*t))
            else:expected.append((coeff.natural_sine*(np.cos(coeff.natural_omega*T)-1))@np.sin(coeff.natural_omega*(t-T))+(coeff.natural_sine*np.sin(coeff.natural_omega*T))@np.cos(coeff.natural_omega*(t-T)))
        self.assertLess(np.linalg.norm(np.asarray(samples)-expected)/np.linalg.norm(expected),1e-10)

    def test_result_collection_keeps_defect_temporal_gate_and_all_metrics(self):
        import json,time,io,contextlib
        from unittest.mock import patch
        from examples.defect_complete_study import collect_results
        root=Path(__file__).resolve().parents[1];cfg=json.loads((root/'configs/research/defect-complete-convergence.json').read_bytes())
        cfg['frequencies_hz']=[50000];cfg['meshes']=[dict(id='post-a'),dict(id='post-b')]
        out=root/'outputs/defect-unified-completion'/('postprocessing-fixture-'+str(time.time_ns()));out.mkdir(parents=True)
        results={}
        for mesh in cfg['meshes']:
            for geom in ('intact','defective'):
                for level in (0,1):
                    n=128*2**level;t=np.arange(n+1)*350e-6/n;source=np.where(t<100e-6,np.sin(2*np.pi*50000*t)*np.sin(np.pi*t/100e-6)**2,0.)
                    scale=(1. if mesh['id']=='post-a' else 1.0005)*(1. if geom=='intact' else 1.05)
                    voltage=np.c_[source,source*1e-3*scale,-source*.7e-3*scale]
                    path=out/(mesh['id']+'-'+geom+'-'+str(level)+'.npz');np.savez(path,voltage_v=voltage,synthetic_postprocessing_fixture=True)
                    results[(mesh['id'],geom,level,50000)]=(path,350e-6/n)
        with patch('examples.pzt_mesh_metrics.plots'),contextlib.redirect_stdout(io.StringIO()):record=collect_results(results,cfg,out)
        self.assertTrue(record['temporal_qualified']);self.assertTrue((out/'all-results.txt').exists())
        self.assertEqual(len(record['comparisons']),9)
        for row in record['comparisons']:
            self.assertEqual(len(row['ports']),3)
            self.assertIn('envelope_pearson',row['ports']['receiver-top'])
            self.assertIn('A0',row['ports']['receiver-top']['arrivals'])
            self.assertIn('1.0',row['ports']['receiver-top']['thresholds'])


if __name__=='__main__':unittest.main()
