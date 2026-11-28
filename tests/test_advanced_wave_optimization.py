import unittest
from pathlib import Path
import numpy as np
from traxis.pzt_component_research import body
from traxis.spectral_partial import TensorReference
from traxis.spectral_extruded_quadrature import ExtrudedTensorReference,thickness_basis
from traxis.wave_activation_research import AlgebraicSupport
from traxis.directional_spectral_research import response


class AdvancedComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c=body(Path(__file__).resolve().parents[1]);cls.reference=TensorReference(c.mesh,c.material)
    def test_all_exact_tensor_forms(self):
        a=self.reference;b=ExtrudedTensorReference(a);rng=np.random.default_rng(131)
        u=rng.normal(size=3*a.n);phi=rng.normal(size=a.n)
        for x,y in [*zip(a.mechanical(u),b.mechanical(u)),*zip(a.electrical(phi),b.electrical(phi)),(a.mass(phi),b.mass(phi))]:
            self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(x),1e-12)
    def test_reject_invalid_extrusion(self):
        from copy import copy
        ref=copy(self.reference);ref.inverse=ref.inverse.copy();ref.inverse[0,0,0,0,0,2]+=1.
        with self.assertRaises(ValueError):ExtrudedTensorReference(ref)
    def test_thickness_rule_exact_polynomial_products(self):
        N,G,w=thickness_basis();x,ww=np.polynomial.legendre.leggauss(6)
        from numpy.polynomial import Polynomial
        nodes=np.array([-1.,0.,1.]);ps=[Polynomial.fromroots(np.delete(nodes,i))/np.prod(nodes[i]-np.delete(nodes,i)) for i in range(3)]
        NN=np.array([p(x) for p in ps]).T;GG=np.array([p.deriv()(x) for p in ps]).T
        for a,b,aa,bb in [(N,N,NN,NN),(G,G,GG,GG),(N,G,NN,GG)]:
            np.testing.assert_allclose(a.T@(w[:,None]*b),aa.T@(ww[:,None]*bb),atol=2e-14,rtol=2e-14)
    def test_consistent_mass_closure_in_activation(self):
        graph=AlgebraicSupport(np.eye(8),[np.array([1,2,3]),np.array([3,4,5])],[np.array([0,1])])
        s=np.zeros(8,bool);s[0]=True
        np.testing.assert_array_equal(graph.action(s),[1,1,1,1,1,1,0,0])
    def test_directional_reference_resolves_lamb_modes(self):
        for mode in ('S0','A0'):
            r=response(8,300000,mode)
            self.assertLess(abs(r['frequency_error_percent']),1e-5)
            self.assertGreater(r['profile_overlap'],.99999)
    def test_multiple_layers_keep_consistent_forms(self):
        from traxis.spectral_piezoelectric import disk_mesh
        from traxis.pzt_receiver import DiskGeometry
        mesh=disk_mesh(DiskGeometry((.012,.012),.005,.0005,'top',1),radial_cells=1,side_cells=2,layers=2)
        a=TensorReference(mesh,self.reference.material);b=ExtrudedTensorReference(a)
        rng=np.random.default_rng(171);u=rng.normal(size=3*a.n);phi=rng.normal(size=a.n)
        for x,y in [*zip(a.mechanical(u),b.mechanical(u)),*zip(a.electrical(phi),b.electrical(phi)),(a.mass(phi),b.mass(phi))]:
            self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(x),1e-12)


if __name__=='__main__':unittest.main()
