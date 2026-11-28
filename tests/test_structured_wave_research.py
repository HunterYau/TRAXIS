import unittest
from pathlib import Path
import numpy as np
from scipy.linalg import solve,eigh
from traxis.config import Plate,Material
from traxis.gpu_tensor import make_layout,streamed_action
from traxis.structured_elastic_research import StructuredElasticity
from traxis.time_workload_research import fourth_order_step,auxiliary_adjoint_probes,reconstruct_fourth_order,thickness_parts,DirectionalRegularization


class StructuredResearchTests(unittest.TestCase):
    def test_original_natural_boundary_operator_and_random_interfaces(self):
        for p,cells in [(2,(2,3,1)),(3,(2,2,1)),(5,(1,2,1))]:
            layout=make_layout(Plate(.04,.03,.001),cells,p);op=StructuredElasticity(layout,Material())
            x=np.random.default_rng(p).normal(size=3*op.n);ref=streamed_action(layout,Material(),x)
            self.assertLess(np.linalg.norm(op.apply(x)-ref)/np.linalg.norm(ref),1e-12)
            # Uniform strain has nonzero natural-boundary forces. A naive
            # strong Navier stencil would incorrectly remove these forces.
            xyz=layout.points();u=np.zeros((3,op.n));u[0]=xyz[:,0]
            ref=streamed_action(layout,Material(),u.ravel());self.assertGreater(np.linalg.norm(ref),1.)
            self.assertLess(np.linalg.norm(op.apply(u.ravel())-ref)/np.linalg.norm(ref),1e-11)
    def test_rigid_rotation_and_translation(self):
        layout=make_layout(Plate(.04,.03,.001),(2,2,1),3);op=StructuredElasticity(layout,Material());xyz=layout.points()
        u=np.array([-xyz[:,1],xyz[:,0],np.zeros(op.n)])
        scale=np.linalg.norm(streamed_action(layout,Material(),np.random.default_rng(6).normal(size=3*op.n)))
        self.assertLess(np.linalg.norm(op.apply(u.ravel()))/scale,1e-12)
    def test_interface_covariance_is_positive_and_exact(self):
        op=StructuredElasticity(make_layout(Plate(.04,.03,.001),(3,2,1),5),Material())
        for line in op.lines:
            J=(line['P']@line['F']).toarray();mass=line['mass'];J=mass[:,None]*J
            self.assertLess(np.linalg.norm(J-J.T)/max(np.linalg.norm(J),1),1e-12)
            self.assertGreaterEqual(eigh((J+J.T)/2,eigvals_only=True)[0],-1e-10*max(np.linalg.norm(J),1))
            self.assertLess(line['jump_relative_error'],1e-11)
    def test_unaligned_geometry_rejected(self):
        T=np.array([[1.,.1,0.],[0.,1.,0.],[0.,0.,1.]])
        with self.assertRaises(ValueError):StructuredElasticity(make_layout(Plate(.04,.03,.001),(2,2,1),3,transform=T),Material())
    def test_fourth_order_convergence_for_smooth_exact_solution(self):
        A=np.array([[4.,-1.],[-1.,9.]]);v=np.array([.7,-.2]);frequency=1.3;errors=[]
        for H in (.04,.02,.01):
            old=v*np.sin(-frequency*H);u=np.zeros(2)
            for n in range(round(1.2/H)):
                t=n*H;force=(A-frequency**2*np.eye(2))@v*np.sin(frequency*t)
                nxt=fourth_order_step(old,u,H,lambda x:A@x,force,-frequency**2*force);old,u=u,nxt
            errors.append(np.linalg.norm(u-v*np.sin(frequency*1.2)))
        self.assertGreater(errors[0]/errors[1],14);self.assertGreater(errors[1]/errors[2],14)
    def test_modified_energy_conservation(self):
        A=np.array([[4.,-1.],[-1.,9.]]);H=.1;B=H*H*A-H**4*(A@A)/12
        old=np.array([.1,.2]);u=np.array([.11,.19])
        energy=lambda a,b:.5*np.dot(b-a,b-a)+.5*b@B@a
        initial=energy(old,u)
        for _ in range(1000):old,u=u,fourth_order_step(old,u,H,lambda x:A@x,np.zeros(2),np.zeros(2))
        self.assertLess(abs(energy(old,u)/initial-1),1e-11)
    def test_auxiliary_probes_and_one_kernel_reconstruction(self):
        rng=np.random.default_rng(119);X=rng.normal(size=(7,7));M=X.T@X+np.eye(7);Y=rng.normal(size=(7,7));K=Y.T@Y+np.eye(7)
        A=solve(M,K,assume_a='pos');P=rng.normal(size=(7,2));load=rng.normal(size=7);H=.02;steps=400
        adj=auxiliary_adjoint_probes(K,M,P)
        np.testing.assert_allclose(adj,A.T@P,rtol=1e-11,atol=1e-11)
        t=np.arange(steps+1)*H;s=np.sin(t)**4;s2=4*np.sin(t)**2*(3*np.cos(t)**2-np.sin(t)**2)
        old=np.zeros(7);u=old.copy();kernels=[P.T@u];extra=[adj.T@u]
        for n in range(steps):
            nxt=2*u-old-H*H*(A@u)+H**4/12*(A@(A@u))
            if n==0:nxt+=load
            old,u=u,nxt;kernels.append(P.T@u);extra.append(adj.T@u)
        reconstructed=reconstruct_fourth_order(np.asarray(kernels),np.asarray(extra),s,s2,H)
        old=np.zeros(7);u=old.copy();direct=[P.T@u]
        for n in range(steps):
            nxt=fourth_order_step(old,u,H,lambda x:A@x,load*s[n],load*s2[n]);old,u=u,nxt;direct.append(P.T@u)
        np.testing.assert_allclose(reconstructed,direct,rtol=1e-9,atol=1e-11)
    def test_directional_cauchy_bound_and_stability(self):
        for k in (50.,500.,1500.):
            K,M,Kz,Kh,z=thickness_parts(5,k)
            gap=2*(Kh+Kz)-K;self.assertGreater(eigh(gap,eigvals_only=True)[0]/np.linalg.norm(K),-1e-12)
            H=.9*np.sqrt(2/eigh(Kh,M,eigvals_only=True)[-1])
            proto=DirectionalRegularization(K,M,Kz,H);scaled=H*H*eigh(K,proto.mass,eigvals_only=True)
            self.assertLess(scaled.max(),4.)
    def test_fourth_order_rejects_reduced_precision(self):
        x=np.zeros(2,dtype=np.float32)
        with self.assertRaises(TypeError):fourth_order_step(x,x,.01,lambda v:v,x,x)


if __name__=='__main__':unittest.main()
