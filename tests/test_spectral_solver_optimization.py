import unittest
import numpy as np
from scipy import sparse
from traxis.config import Plate,Material
from traxis.gpu_tensor import make_layout,mass_diagonal
from traxis.pzt_receiver import DiskGeometry
from traxis.spectral_partial import component
from traxis.quadratic_pzt_sparse import SparseAttachment,ConsistentMass
from traxis.spectral_mass_research import CondensedMass,gll_diagonal,constrained_gll_mass,extruded_factors,gll_mass_bound
from tests.test_quadratic_piezoelectric import material

class MassResearchTests(unittest.TestCase):
    def test_exact_condensation_both_faces_and_thickness_counts(self):
        rng=np.random.default_rng(785)
        layout=make_layout(Plate(.04,.04,.001),(4,4,1),2);host=mass_diagonal(layout,Material())
        for layers in (1,2):
            geo=DiskGeometry((.02,.02),.003,.0005,'top',1)
            d=component(geo,material(),rings=1,sectors=8,layers=layers)
            for surface in ('top','bottom'):
                geo=DiskGeometry((.02,.02),.003,.0005,surface,1)
                a=SparseAttachment(d,layout,geo,first_dof=len(host))
                ref=ConsistentMass(a,host);exact=CondensedMass(a,host)
                x=rng.normal(size=len(a.indices));answer=exact.solve(x)
                self.assertLess(np.linalg.norm(answer-ref.solve(x))/np.linalg.norm(ref.solve(x)),2e-12)
                self.assertLess(np.linalg.norm(ref.action(answer)-x)/np.linalg.norm(x),2e-12)
    def test_gll_mass_total_and_retained_interface_coupling(self):
        geo=DiskGeometry((.02,.02),.003,.0005,'top',1);mat=material()
        d=component(geo,mat,rings=1,sectors=8,layers=1)
        layout=make_layout(Plate(.04,.04,.001),(4,4,1),2);host=mass_diagonal(layout,Material())
        a=SparseAttachment(d,layout,geo,first_dof=len(host))
        diagonal=gll_diagonal(d.mesh,mat.density_kg_m3)
        self.assertAlmostEqual(diagonal.sum()/float(d.scalar_mass.sum()),1.,places=12)
        lumped=constrained_gll_mass(a,host,mat.density_kg_m3)
        H=lumped.matrix[:a.nh,:a.nh];off=H-sparse.diags(H.diagonal())
        self.assertGreater(sparse.linalg.norm(off),0.)
        # Body-level diagonalization does not justify diagonalizing the constraint.
        self.assertEqual(lumped.matrix[:a.nh,a.nh:].nnz,0)
        self.assertTrue(np.all(np.linalg.eigvalsh(lumped.matrix.toarray())>0))
    def test_nonseparable_mass_rejected(self):
        geo=DiskGeometry((.02,.02),.003,.0005,'top',1)
        d=component(geo,material(),rings=1,sectors=8,layers=1)
        d.scalar_mass=d.scalar_mass.copy();d.scalar_mass.data[0]*=1.01
        with self.assertRaises(ValueError):extruded_factors(d)
    def test_element_mass_bound_survives_interface_projection(self):
        geo=DiskGeometry((.02,.02),.003,.0005,'bottom',1);mat=material()
        d=component(geo,mat,rings=1,sectors=8,layers=1)
        layout=make_layout(Plate(.04,.04,.001),(4,4,1),2);host=mass_diagonal(layout,Material())
        a=SparseAttachment(d,layout,geo,first_dof=len(host))
        gl=constrained_gll_mass(a,host,mat.density_kg_m3);ref=ConsistentMass(a,host)
        alpha=gll_mass_bound(d);delta=(alpha*gl.matrix-ref.matrix).toarray()
        self.assertGreaterEqual(np.linalg.eigvalsh(delta).min(),-np.linalg.norm(delta)*1e-12)

if __name__=='__main__':unittest.main()
