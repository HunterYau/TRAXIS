import unittest
import numpy as np
from traxis.local_time import split_lf2_step
from traxis.lts_configuration_research import stabilized_split_step,polynomial,assemble_rayleigh_bound,ComponentSpectrum


class ConfigurationTests(unittest.TestCase):
    def test_equivalent_delta_recurrence_and_operation_counts(self):
        rng=np.random.default_rng(627);X=rng.normal(size=(7,7));A=X.T@X;fine=np.array([0,0,0,1,1,1,1],bool)
        old=rng.normal(size=7);u=rng.normal(size=7);f=rng.normal(size=7);H=.01
        for p in (1,2,3,4,8):
            count=[0,0]
            def full(x):count[0]+=1;return A@x
            def local(x):count[1]+=1;return A@(x*fine)
            actual=stabilized_split_step(old,u,H,p,full,local,f)
            expected=split_lf2_step(old,u,H,p,lambda x:A@x,lambda x:A@(x*fine),fine,f,lambda _:1.,0.)
            np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=1e-13)
            self.assertEqual(count,[1,p-1])
    def test_polynomial_and_stabilized_recurrence_match(self):
        A=np.array([[4.,-2.],[-2.,100.]])
        P=np.diag([0.,1.]);fine=np.array([False,True]);H=.1
        for p in (2,3,4,8):
            for nu in (0.,.05):
                spectrum=ComponentSpectrum(A,np.eye(2),fine,max_ratio=8);B=spectrum.matrix(H,p,nu)
                actual=np.column_stack([2*np.eye(2)[:,j]-stabilized_split_step(np.zeros(2),np.eye(2)[:,j],H,p,
                    lambda x:A@x,lambda x:A@P@x,np.zeros(2),nu=nu) for j in range(2)])
                np.testing.assert_allclose(actual,B,rtol=1e-11,atol=1e-12)
                self.assertAlmostEqual(polynomial(p,nu).deriv()(0),1.,places=11)
    def test_max_bound_survives_nonmatching_constraints(self):
        rng=np.random.default_rng(261);K=np.zeros((5,5));M=K.copy();bounds=[]
        for n in (4,7):
            T=rng.normal(size=(n,5));X=rng.normal(size=(n,n));m=X.T@X+np.eye(n);Y=rng.normal(size=(n,n));k=Y.T@Y
            from scipy.linalg import eigvalsh
            bounds.append(float(eigvalsh(k,m)[-1]));K+=T.T@k@T;M+=T.T@m@T
        self.assertLessEqual(float(eigvalsh(K,M)[-1]),assemble_rayleigh_bound(bounds)['eigenvalue_upper_s2'])
    def test_unstabilized_hole_has_growing_transition_roots(self):
        A=np.array([[4.,-12.],[-12.,400.]]);s=ComponentSpectrum(A,np.eye(2),np.array([False,True]))
        for nu,unstable in [(0.,True),(.05,False)]:
            B=s.matrix(.1414,2,nu);G=np.block([[2*np.eye(2)-B,-np.eye(2)],[np.eye(2),np.zeros((2,2))]])
            radius=max(abs(np.linalg.eigvals(G)))
            self.assertEqual(radius>1+1e-8,unstable)
    def test_spectral_convolution_matches_direct_discrete_steps(self):
        from scipy.linalg import eigh
        from scipy.signal import fftconvolve
        A=np.array([[4.,-2.],[-2.,100.]]);fine=np.array([False,True]);load=np.array([0.,1.]);H=.02;steps=200
        for nu in (0.,.05):
            s=ComponentSpectrum(A,np.eye(2),fine,max_ratio=4);B=s.matrix(H,4,nu);lam,V=eigh(B);theta=np.arccos(1-lam/2)
            drive=stabilized_split_step(np.zeros(2),np.zeros(2),H,4,lambda x:A@x,lambda x:A@(x*fine),load,nu=nu)
            n=np.arange(steps+1);weights=(V.T@drive)*V[0]/np.sin(theta)
            kernel=np.sin(n[:,None]*theta)@weights;source=np.sin(n*H)**3;expected=fftconvolve(kernel,source)[:steps+1]
            old=np.zeros(2);u=old.copy();values=[0.]
            for j in range(steps):
                next=stabilized_split_step(old,u,H,4,lambda x:A@x,lambda x:A@(x*fine),load*source[j],nu=nu)
                old,u=u,next;values.append(u[0])
            np.testing.assert_allclose(values,expected,atol=1e-12,rtol=1e-10)
    def test_craig_bampton_static_port_and_full_basis_limit(self):
        from pathlib import Path
        from scipy.linalg import solve,cholesky
        from traxis.pzt_component_research import body,CraigBampton
        c=body(Path(__file__).resolve().parents[1]);b,i=c.boundary,c.interior
        ub=np.random.default_rng(924).normal(size=len(b))+1j*np.random.default_rng(541).normal(size=len(b))
        for count,f in [(0,0.),(len(i),250000.)]:
            model=CraigBampton(c,count,electrical_attachment=True);q,v,reaction=model.harmonic(f,ub)
            D=c.Kopen-(2*np.pi*f)**2*c.M;u=np.empty(len(D),dtype=complex);u[b]=ub;u[i]=solve(D[np.ix_(i,i)],-D[np.ix_(i,b)]@ub)
            self.assertLess(abs(v-c.g@u/c.C)/abs(c.g@u/c.C),1e-10)
            self.assertLess(np.linalg.norm(reaction-D[b]@u)/np.linalg.norm(D[b]@u),1e-10)
            cholesky(model.M,lower=True)
            self.assertLess(np.linalg.norm(model.Kopen-model.Kopen.T)/np.linalg.norm(model.Kopen),1e-12)
    def test_compact_geometry_rejects_nonextruded_metrics(self):
        from pathlib import Path
        from traxis.pzt_component_research import body
        from traxis.spectral_partial import TensorReference
        from traxis.gpu_compact_pzt_geometry import compress_geometry
        c=body(Path(__file__).resolve().parents[1]);t=TensorReference(c.mesh,c.material)
        _,_,_,report=compress_geometry(t);self.assertLess(report['inverse_relative_reconstruction'],2e-12)
        t.inverse=t.inverse.copy();t.inverse[0,0,0,0,0,2]+=1.
        with self.assertRaises(ValueError):compress_geometry(t)
    def test_mass_attachment_preserves_initial_port_acceleration(self):
        from pathlib import Path
        from scipy.linalg import solve
        from traxis.pzt_component_research import body,CraigBampton
        c=body(Path(__file__).resolve().parents[1])
        reduced=CraigBampton(c,8,inertia_degree=4,mass_attachment=True)
        exact=c.g@solve(c.M,c.g,assume_a='pos')
        projected=reduced.g@solve(reduced.M,reduced.g,assume_a='pos')
        self.assertLess(abs(exact-projected)/abs(exact),1e-11)
    def test_stable_recurrence_preserves_modified_discrete_energy(self):
        A=np.array([[4.,-2.],[-2.,100.]])
        fine=np.array([False,True]);H=.1
        for p in (2,4):
            for nu in (0.,.05):
                s=ComponentSpectrum(A,np.eye(2),fine,max_ratio=4)
                B=s.matrix(H,p,nu);old=np.array([.1,-.3]);u=np.array([.11,-.29])
                def energy(a,b):return .5*np.dot(b-a,b-a)+.5*b@B@a
                start=energy(old,u)
                for _ in range(1000):
                    new=stabilized_split_step(old,u,H,p,lambda x:A@x,lambda x:A@(x*fine),np.zeros(2),nu=nu)
                    old,u=u,new
                self.assertLess(abs(energy(old,u)/start-1),1e-11)

if __name__=='__main__':unittest.main()
