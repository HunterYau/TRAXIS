import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from types import SimpleNamespace
from examples.defect_unified_multi_pzt_audit import fixture
from examples.defect_fine_reduction_audit import fixture as frozen_fixture
from traxis.defect_plate_unified import UnifiedDefectivePlate
from traxis.defect_unified_solver import UnifiedDefectSolver
from traxis.pzt_contact_coupon_research import host_assembly
from traxis.defect_piezo_research import CoupledDefectReference
from traxis.config import Material


class UnifiedPlateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh,cls.body,cls.centers,cls.pm=fixture(.00049375)
        cls.plate=UnifiedDefectivePlate(cls.mesh,cls.body.mesh,Material(),cls.pm,cls.centers,driven_ports=(0,),allow_unqualified_contact=True)
        ha=host_assembly(cls.mesh,Material())
        cls.reference=CoupledDefectReference(SimpleNamespace(mesh=cls.mesh,stiffness=ha.k,mass=ha.m),cls.body,cls.centers)

    def test_all_physical_transducers_and_receiver_voltage(self):
        p=self.plate;r=self.reference
        self.assertEqual(len(p.maps),2)
        x=np.random.default_rng(2).normal(size=(p.n,3));exact_m=r.m@x
        np.testing.assert_allclose(p.m@x,exact_m,rtol=2e-11,atol=2e-18)
        np.testing.assert_allclose(p.m@p.action(x),p.stiffness(x),rtol=2e-10,atol=1e-7)
        b=np.random.default_rng(3).normal(size=(p.di.shape[0],3))
        np.testing.assert_allclose(p.electric_solve(b),splu(p.di).solve(b),rtol=2e-11,atol=2e-5)
        for f in (50000,300000):
            a=p.harmonic(f,driven={0:1.});expected=r.solve(f,driven={0:1.})
            self.assertLess(abs(a['voltage_v'][1]-expected['voltage_v'][1])/abs(expected['voltage_v'][1]),2e-9)
        with self.assertRaises(ValueError):p.drive_force(np.ones(2))

    def test_non_nested_contact_cannot_be_silently_selected(self):
        with self.assertRaises(ValueError):UnifiedDefectivePlate(self.mesh,self.body.mesh,Material(),self.pm,self.centers)

    def test_complete_electrode_transient_against_independent_assembly(self):
        p=self.plate;r=self.reference;h=1e-10;steps=16
        source=lambda t:np.array([np.sin(2*np.pi*200000*t),0.])
        actual=UnifiedDefectSolver.from_plate(p).component_electrode_trace(source,h,steps)
        k=r.k+sparse.csr_matrix(np.outer(r.g[:,1],r.g[:,1])/r.cap[1]);mass=splu(r.m.tocsc())
        u=np.zeros(p.n);old=u.copy();expected=np.zeros_like(actual)
        for j in range(steps):
            new=2*u-old+h*h*mass.solve(-k@u-r.g[:,0]*source(j*h)[0]);old,u=u,new
            expected[j+1]=r.g.T@u/r.cap;expected[j+1,0]=source((j+1)*h)[0]
        self.assertLess(np.linalg.norm(actual[:,1]-expected[:,1])/np.linalg.norm(expected[:,1]),2e-8)

    def test_frozen_component_maps_and_mass_are_unchanged(self):
        m=frozen_fixture('recessed',True);p=UnifiedDefectivePlate.from_component(m);free=p.free
        np.testing.assert_allclose(p.m.toarray(),m.m[free][:,free].toarray(),rtol=2e-12,atol=1e-20)
        np.testing.assert_allclose(p.g.toarray()[:,0],m.g[free],rtol=2e-12,atol=1e-20)


if __name__=='__main__':unittest.main()
