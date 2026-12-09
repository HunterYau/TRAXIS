import unittest
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.modal_recording import append_modal_observations
from traxis.modal_arrival import symmetry_decompose
from traxis.config import Material


class ModalRecordingTests(unittest.TestCase):
    def plate(self,curved=False):
        g=np.linspace(-1,1,3);points=np.stack(np.meshgrid(g,g,g,indexing='ij'),axis=-1).reshape(-1,3)*[.002,.002,.0015875]
        points[:,2]+=.0015875
        if curved:points[:,0]+=.0001*(1-(points[:,0]/.002)**2)*(points[:,1]/.002)**2
        cells=np.arange(27)[None];mesh=SimpleNamespace(points_m=points,hexahedra=cells,element_nodes=cells,order=2,geometry_order=2,geometry_points_m=points,geometry_elements=cells)
        return SimpleNamespace(host_mesh=mesh,host_material=Material(),hmap=sparse.eye(81,format='csr'),n=81)

    def test_disabled_and_primary_columns_unchanged(self):
        p=self.plate();base=sparse.eye(3,81,format='csr');meta=dict(units=['m']*3,charge_coupling_columns=[2,3]);r,m=append_modal_observations(p,base,meta,{})
        self.assertIs(r,base);self.assertIs(m,meta)
        r,m=append_modal_observations(p,base,meta,dict(enabled=True,surface_xy_m=[[0.,0.],[0.,0.]],through_xy_m=[[0.,0.]],maximum_xy_error_m=0.))
        np.testing.assert_array_equal(r[:3].toarray(),base.toarray());self.assertEqual(m['charge_coupling_columns'],[2,3]);self.assertEqual(m['modal_histories']['matched_surfaces'][1]['duplicate_pair_of'],0)
        self.assertEqual(m['modal_histories']['matched_surfaces'][0]['top_columns'],m['modal_histories']['matched_surfaces'][1]['top_columns'])
        self.assertEqual(m['modal_histories']['through_thickness'][0]['actual_z_m'],[0.,.0015875,.003175])

    def test_actual_FEM_stress_for_affine_displacement_on_curved_geometry(self):
        p=self.plate(True);base=sparse.csr_matrix((1,81));meta=dict(units=['C'],charge_coupling_columns=[0,1]);R,m=append_modal_observations(p,base,meta,dict(enabled=True,stress_samples=[dict(element=0,reference=[.13,-.27,.31])]))
        A=np.array([[.01,.02,.03],[-.02,.007,.004],[.003,.009,-.002]]);u=(p.host_mesh.points_m@A.T).T.ravel();values=R@u
        strain=np.array([A[0,0],A[1,1],A[2,2],A[1,2]+A[2,1],A[0,2]+A[2,0],A[0,1]+A[1,0]])
        lam,mu=p.host_material.lame;C=np.diag([2*mu]*3+[mu]*3);C[:3,:3]+=lam
        record=m['modal_histories']['stress_samples'][0]
        np.testing.assert_allclose(values[record['columns']],C@strain,rtol=1e-12,atol=1e-6)
        np.testing.assert_allclose(values[record['displacement_columns']],A@np.array(record['coordinate_m']),rtol=1e-12,atol=1e-15)

    def test_automatic_thickness_Gauss_columns_are_collocated_and_weighted(self):
        p=self.plate();R,m=append_modal_observations(p,sparse.csr_matrix((1,81)),dict(units=['C']),dict(enabled=True,through_xy_m=[[0.,0.]],through_stress=True))
        samples=m['modal_histories']['stress_samples'];self.assertEqual(len(samples),4)
        self.assertAlmostEqual(sum(s['through_line_quadrature_weight_m'] for s in samples),.003175,places=14)
        for s in samples:self.assertEqual(len(s['columns']),6);self.assertEqual(len(s['displacement_columns']),3)

    def test_missing_pair_and_column_budget_fail_explicitly(self):
        p=self.plate();base=sparse.csr_matrix((1,81));meta=dict(units=['C'])
        with self.assertRaises(ValueError):append_modal_observations(p,base,meta,dict(enabled=True,surface_xy_m=[[.5,0.]],maximum_xy_error_m=0.))
        with self.assertRaises(MemoryError):append_modal_observations(p,base,meta,dict(enabled=True,surface_xy_m=[[0.,0.]],maximum_extra_columns=3))

if __name__=='__main__':unittest.main()
