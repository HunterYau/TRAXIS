import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import unittest
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.fine_pzt_qualification import streamed_ldlt,BoundedFineTransient
from traxis.defect_fine_transient_reference import FineTransientReference
from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
from examples.defect_fine_reduction_audit import fixture
from pathlib import Path


class FinePZTQualificationTests(unittest.TestCase):
    def test_streamed_inertia_matches_retained_full_expression(self):
        rng=np.random.default_rng(44);a=rng.normal(size=(91,91));a=a.T@a+np.eye(91)
        f=splu(sparse.csc_matrix(a),diag_pivot_thresh=0.,options={'SymmetricMode':True,'Equil':False})
        actual,d=streamed_ldlt(f,13)
        old=sparse.linalg.norm(f.U-sparse.diags(f.U.diagonal())@f.L.T)/sparse.linalg.norm(f.U)
        self.assertAlmostEqual(actual,old,places=15)
        np.testing.assert_array_equal(d,f.U.diagonal())

    def test_bounded_verifier_preserves_original_spectrum_and_bounds(self):
        model=fixture('recessed',True);p=DiagonalVoltageSubspace(model).homogeneous()[0]
        old=FineTransientReference(model,p,modes=32);new=BoundedFineTransient(model,p,modes=32)
        np.testing.assert_allclose(new.lam,old.lam,rtol=2e-10)
        self.assertEqual(new.report['numerical_inertia'],old.report['numerical_inertia'])
        for f in (50000,300000):
            for mode in ('S0','A0'):
                a,ra=old.coefficients(f,mode);b,rb=new.coefficients(f,mode)
                np.testing.assert_allclose(b.sine,a.sine,rtol=2e-6,atol=1e-13)
                self.assertAlmostEqual(ra['absolute_voltage_l2_tail_bound']/rb['absolute_voltage_l2_tail_bound'],1.,places=5)

    def test_spectral_windows_are_gap_free_and_match_independent_initial_solve(self):
        from traxis.fine_pzt_spectral_extension import extend_spectrum
        model=fixture('recessed',True);p=DiagonalVoltageSubspace(model).homogeneous()[0]
        new=BoundedFineTransient(model,p,modes=32);old=FineTransientReference(model,p,modes=96)
        folder=Path(__file__).resolve().parents[1]/'outputs/fine-pzt-degree6-qualification/spectrum-test'
        folder.mkdir(parents=True,exist_ok=True)
        extend_spectrum(new,64,folder/'checked',block=32,capacity=160)
        self.assertGreaterEqual(len(new.lam),64)
        np.testing.assert_allclose(new.lam,old.lam[:len(new.lam)],rtol=2e-8)
        self.assertEqual(new.report['numerical_inertia'],len(new.lam))

    def test_untrusted_verification_modes_are_bounded_without_changing_checkpoint(self):
        from traxis.fine_pzt_spectral_extension import extend_spectrum,trusted_verification_prefix
        import hashlib
        model=fixture('recessed',True);p=DiagonalVoltageSubspace(model).homogeneous()[0]
        new=BoundedFineTransient(model,p,modes=32)
        folder=Path(__file__).resolve().parents[1]/'outputs/fine-pzt-degree6-qualification/spectrum-test'
        path=folder/'checked';extend_spectrum(new,64,path,block=32,capacity=160)
        before=hashlib.sha256(path.with_suffix('.vectors.npy').read_bytes()).hexdigest()
        count=len(new.lam);new.report['spectral_windows'][-1]['eigen_residual']=1e-7
        trusted_verification_prefix(new)
        self.assertLess(len(new.lam),count)
        self.assertEqual(new.report['numerical_inertia'],len(new.lam))
        self.assertEqual(new.report['imprecise_verification_modes_bounded_in_tail'],count-len(new.lam))
        self.assertEqual(hashlib.sha256(path.with_suffix('.vectors.npy').read_bytes()).hexdigest(),before)

    def test_extension_retries_additional_shifts_without_relaxing_quality(self):
        from unittest.mock import patch
        import time
        from traxis import fine_pzt_spectral_extension as extension
        model=fixture('recessed',True);p=DiagonalVoltageSubspace(model).homogeneous()[0]
        verifier=BoundedFineTransient(model,p,modes=32)
        folder=Path(__file__).resolve().parents[1]/'outputs/fine-pzt-degree6-qualification/spectrum-test'
        original=extension.eigsh;ldlt=extension.streamed_ldlt;calls=[]
        def imprecise_first_three(*args,**kwargs):
            values,vectors=original(*args,**kwargs);calls.append(kwargs['sigma'])
            if len(calls)<=3:vectors*=1+1e-8
            return values,vectors
        def bad_fourth_inertia(factor):
            error,diagonal=ldlt(factor)
            return (3e-9 if len(calls)==4 else error),diagonal
        with patch.object(extension,'eigsh',side_effect=imprecise_first_three),patch.object(extension,'streamed_ldlt',side_effect=bad_fourth_inertia):
            extension.extend_spectrum(verifier,64,folder/f'retry-{time.time_ns()}',block=32,capacity=160)
        self.assertGreaterEqual(len(calls),5)
        for step in verifier.report['spectral_windows']:
            self.assertLess(max(step[k] for k in ('eigen_residual','mass_orthogonality','ldlt_error')),1e-9)
        self.assertEqual(verifier.report['numerical_inertia'],len(verifier.lam))

    def test_pzt_only_adapter_retains_degree6_reference_matrices(self):
        from traxis.fine_pzt_reduction_research import FineCoupledCMS
        from traxis.fine_pzt_basis_variants import FinePZTVariant
        model=fixture('recessed',True)
        folder=Path(__file__).resolve().parents[1]/'outputs/fine-pzt-degree6-qualification/spectrum-test'
        cache=folder/'basis-default';a=FineCoupledCMS(model,degree=6,full_static=True,cache=cache)
        b=FinePZTVariant(model,cache=cache)
        self.assertEqual(sparse.linalg.norm(a.r-b.r),0.)
        x=np.random.default_rng(41).normal(size=(a.n,2))
        np.testing.assert_allclose(a.action(x),b.action(x),rtol=2e-12,atol=1e-2)
        for first,second in zip(a.matrices(),b.matrices()):self.assertEqual(sparse.linalg.norm(first-second),0.)

    def test_geometry_energy_bound_dominates_complete_element_pencil(self):
        from types import SimpleNamespace
        from scipy.linalg import eigvalsh
        from traxis.spectral_piezoelectric import element_matrices
        from traxis.fine_pzt_stability import geometry_energy_bound
        from traxis.config import Material
        from traxis.defect_component_optimized import isotropic_tensor
        grid=np.array([(x,y,z) for x in (-1.,0.,1.) for y in (-1.,0.,1.) for z in (-1.,0.,1.)])
        xyz=grid*np.array([.001,.0013,.0002]);xyz[:,0]+=.00005*grid[:,1]*grid[:,2]
        xyz[:,2]+=.00001*grid[:,0]**2
        C=isotropic_tensor(Material());rho=2700.;pm=SimpleNamespace(stress_charge=(C,np.zeros((3,6)),np.zeros((3,3))),density_kg_m3=rho)
        k,ms,*_=element_matrices(xyz,pm,2,6);m=sparse.block_diag([ms]*3).toarray()
        actual=eigvalsh((k+k.T)/2,m)[-1]
        bound=geometry_energy_bound(xyz,np.arange(27)[None,:],C,rho)['lambda_upper_s2']
        self.assertGreaterEqual(bound,actual)

    def test_driven_charge_matches_all_mode_oracle_within_tail_bound(self):
        from traxis.fine_pzt_driven_qualification import FineDrivenCharge
        from traxis.defect_modal_validation import hann_coefficients
        from traxis.stable_modal_norm_research import stable_compare
        from examples.defect_cms_port_drive_check import eigensystem
        model=fixture('recessed',True);p=DiagonalVoltageSubspace(model).homogeneous()[0]
        exact=eigensystem(model,p);new=FineDrivenCharge(model,p,modes=32)
        for f in (50000,300000):
            a=hann_coefficients(exact.w,exact.observe,exact.force,np.zeros_like(exact.force),0.,f)
            records,report=new.charge_coefficients(f);metric=stable_compare(a,records['mechanical_charge'],target=1e-6)
            self.assertLessEqual(metric['error_norm']-metric['error_norm_uncertainty'],report['absolute_charge_l2_tail_bound']*1.01)
            mechanical=records['mechanical_charge'];full=records['full_electrode_charge']
            np.testing.assert_allclose(mechanical.sine[:-3]+full.sine[:-3],0.,atol=1e-30)


if __name__=='__main__':unittest.main()
