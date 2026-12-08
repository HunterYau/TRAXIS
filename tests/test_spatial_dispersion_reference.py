import unittest
import numpy as np
from traxis.config import Material
from traxis.spatial_dispersion_reference import basis,line_forms,bloch_line,pencil,modal_value,fixed_frequency
from traxis.tensor_hex import line_rule,element_matrices


class SpatialDispersionTests(unittest.TestCase):
    def test_basis_and_consistent_line_moments(self):
        for p in (2,4,5,8):
            M,K,C,z=line_forms(p,(0.,.0015,.003175));ones=np.ones(len(z))
            self.assertAlmostEqual(float(ones@M@ones),.003175,places=14)
            self.assertLess(np.linalg.norm(K@ones)/np.linalg.norm(K),1e-13)
            self.assertLess(np.linalg.norm(C.T@ones)/np.linalg.norm(C),1e-13)
            N,G=basis(line_rule(p)[0],np.linspace(-1,1,31)) if p<=5 else (None,None)
            if N is not None:
                np.testing.assert_allclose(N.sum(axis=1),1,atol=2e-14);np.testing.assert_allclose(G.sum(axis=1),0,atol=2e-13)

    def test_bloch_pencil_matches_independent_3d_tensor(self):
        for p in (2,4):
            sizes=(.004,.0035,.003175);kx,ky=271.,193.
            lines=[bloch_line(p,sizes[0],kx),bloch_line(p,sizes[1],ky),line_forms(p,(0.,sizes[2]))]
            actual,M,_,_=pencil(lines,Material())
            K0,m0,_=element_matrices(p,np.diag(sizes)/2,Material(),'exact')
            def phase(k,width):
                a=np.eye(p+1,p,dtype=complex);a[-1,0]=np.exp(1j*k*width);return a
            scalar=np.kron(np.kron(phase(kx,sizes[0]),phase(ky,sizes[1])),np.eye(p+1));P=np.kron(np.eye(3),scalar)
            expected=P.conj().T@K0@P;expected_mass=P.conj().T@np.kron(np.eye(3),m0)@P
            self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),2e-12)
            self.assertLess(np.linalg.norm(M-expected_mass)/np.linalg.norm(expected_mass),2e-12)

    def test_independent_consistent_SAFE_matches_analytical_modes(self):
        for thickness in (.003175,.001675):
            knots=tuple(np.linspace(0,thickness,5))
            for f in (30000,150000,300000,420000):
                for mode in ('S0','A0','SH0'):
                    row=modal_value(f,mode,fourier=True,order_z=5,z_knots=knots,angle_deg=37)
                    self.assertLess(abs(row['relative_frequency_error']),5e-8)
                    self.assertGreater(row['profile_overlap'],1-1e-8)

    def test_long_distance_phase_rejects_underresolved_Q2(self):
        coarse=fixed_frequency(300000,'A0',order_xy=2,widths=(.002708333333,.002708333333),order_z=4)
        high=fixed_frequency(300000,'A0',order_xy=5,widths=(.003,.003),order_z=4)
        self.assertGreater(coarse['phase_error_bound_percent'],100)
        self.assertLess(high['phase_error_bound_percent'],.1)

    def test_sh_invariant_thickness_and_large_pencil_guard(self):
        a=modal_value(300000,'SH0',fourier=True,order_z=2,z_knots=(0.,.0015,.003175))
        self.assertLess(abs(a['relative_frequency_error']),1e-11)
        with self.assertRaises(MemoryError):modal_value(420000,'A0',order_xy=5,widths=(.002,.002),order_z=8,z_knots=tuple(np.linspace(0,.003175,5)),angle_deg=45)

if __name__=='__main__':unittest.main()
