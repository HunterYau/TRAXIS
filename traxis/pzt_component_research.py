"""Small exact electromechanical components and separate Craig–Bampton bases."""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve,cholesky,eigh,solve_triangular,svd
from scipy.sparse.linalg import splu
from traxis.spectral_piezoelectric import disk_mesh,assemble
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry


def body(root,*,rings=1,sides=8):
    material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    mesh=disk_mesh(DiskGeometry((.012,.012),.005,.0005,'top',1),radial_cells=rings,side_cells=sides//4,layers=1)
    n=len(mesh.points_m)
    if 3*n>2200:raise MemoryError('Dense component research size limit')
    a=assemble(mesh,material,quadrature_order=6,max_workspace_mib=512)
    z=mesh.points_m[:,2];lower=np.flatnonzero(abs(z-z.min())<1e-14);upper=np.flatnonzero(abs(z-z.max())<1e-14)
    inside=np.setdiff1d(np.arange(n),np.r_[lower,upper]);D=a.dielectric[inside][:,inside].tocsc();lu=splu(D)
    bi=a.coupling[:,inside];psi=np.zeros(n);psi[upper]=1.;psi[inside]=-lu.solve(a.dielectric[inside]@psi)
    g=np.asarray(a.coupling@psi);C=float(psi@a.dielectric@psi)
    short=a.stiffness.toarray()+bi@lu.solve(bi.T.toarray());M=a.mass.toarray();openK=short+np.outer(g,g)/C
    boundary=np.concatenate([lower+c*n for c in range(3)]);interior=np.setdiff1d(np.arange(3*n),boundary)
    return SimpleNamespace(mesh=mesh,assembly=a,material=material,n=n,Kshort=(short+short.T)/2,Kopen=(openK+openK.T)/2,
        M=M,g=g,C=C,boundary=boundary,interior=interior,lower=lower,inside=inside,psi=psi)


class CraigBampton:
    """Keep all physical interface DOFs; exact electric condensation precedes CMS."""
    def __init__(self,component,modes,*,electrical_attachment=True,inertia_degree=None,mass_attachment=False):
        tick=time.perf_counter();c=component;b=c.boundary;i=c.interior;K=c.Kshort;M=c.M
        Kii=K[np.ix_(i,i)];Mii=M[np.ix_(i,i)];Kib=K[np.ix_(i,b)]
        factor=cho_factor(Kii,lower=True);constraint=-cho_solve(factor,Kib)
        if not 0<=modes<=len(i):raise ValueError('Invalid internal mode count')
        if modes:
            vals,Phi=eigh(Kii,Mii,subset_by_index=[0,modes-1]);basis=Phi
        else:vals=np.empty(0);basis=np.empty((len(i),0))
        if electrical_attachment:
            v=cho_solve(factor,c.g[i]);v-=basis@(basis.T@Mii@v)
            norm=float(np.sqrt(max(v@Mii@v,0.)))
            if norm>1e-12*np.sqrt(max(cho_solve(factor,c.g[i])@Mii@cho_solve(factor,c.g[i]),1e-300)):
                basis=np.column_stack([basis,v/norm])
        attachment_rank=0
        if inertia_degree is not None:
            if type(inertia_degree) is not int or not 0<=inertia_degree<=8:raise ValueError('Bounded interface polynomial degree required')
            xy=c.mesh.points_m[c.lower,:2];radius=np.linalg.norm(xy,axis=1).max()
            px=np.polynomial.legendre.legvander(xy[:,0]/radius,inertia_degree)
            py=np.polynomial.legendre.legvander(xy[:,1]/radius,inertia_degree)
            patterns=np.column_stack([px[:,j]*py[:,k] for j in range(inertia_degree+1) for k in range(inertia_degree+1-j)])
            boundary_patterns=sparse.block_diag([patterns]*3).toarray()
            R=cho_solve(factor,(M[np.ix_(i,b)]+Mii@constraint)@boundary_patterns)
            if basis.shape[1]:R-=basis@(basis.T@Mii@R)
            L=cholesky(Mii,lower=True);Y=L.T@R;Q,singular,_=svd(Y,full_matrices=False)
            attachment_rank=int(np.sum(singular>singular[0]*1e-10)) if singular[0]>0 else 0
            basis=np.column_stack([basis,solve_triangular(L.T,Q[:,:attachment_rank],lower=False)])
        mass_rank=0
        if mass_attachment:
            # Match the high-frequency/initial-acceleration moment of this
            # component's port force while retaining its physical interface.
            acc=cho_solve(cho_factor(M,lower=True),c.g)
            v=acc[i]-constraint@acc[b]
            if basis.shape[1]:v-=basis@(basis.T@Mii@v)
            norm=float(np.sqrt(max(v@Mii@v,0.)))
            if norm>1e-12*np.sqrt(max(acc[i]@Mii@acc[i],1e-300)):
                basis=np.column_stack([basis,v/norm]);mass_rank=1
        T=np.zeros((len(M),len(b)+basis.shape[1]));T[b,:len(b)]=np.eye(len(b));T[i,:len(b)]=constraint;T[i,len(b):]=basis
        self.T=T;self.Kshort=T.T@K@T;self.M=T.T@M@T;self.g=T.T@c.g;self.C=c.C
        self.Kopen=self.Kshort+np.outer(self.g,self.g)/self.C;self.nb=len(b);self.nr=basis.shape[1]
        self.report=dict(full_mechanical_dofs=len(M),retained_boundary_dofs=self.nb,internal_modes=modes,
            electrical_attachment=electrical_attachment,reduced_internal_dofs=self.nr,reduced_dofs=T.shape[1],
            inertia_polynomial_degree=inertia_degree,inertia_attachment_rank=attachment_rank,
            mass_attachment=mass_attachment,mass_attachment_rank=mass_rank,
            setup_seconds=time.perf_counter()-tick,dense_matrix_bytes=self.Kshort.nbytes+self.M.nbytes+self.Kopen.nbytes,
            basis_bytes=T.nbytes,precision='float64',interface_identity_error=float(np.linalg.norm(T[b,:self.nb]-np.eye(self.nb))))
    def harmonic(self,frequency,interface_displacement):
        A=self.Kopen-(2*np.pi*frequency)**2*self.M;nb=self.nb
        q=np.empty(len(A),dtype=complex);q[:nb]=interface_displacement
        if self.nr:q[nb:]=np.linalg.solve(A[nb:,nb:],-A[nb:,:nb]@interface_displacement)
        return q,float(1.)*(self.g@q)/self.C,A[:nb]@q


class LinearThickness:
    """Mechanical Q2-XY/Q1-Z subspace; full Q2 electrical condensation retained.

    This is an approximation experiment, not a change to production elements.
    Both contact and upper-surface mechanical coordinates stay physical.
    """
    harmonic=CraigBampton.harmonic
    def __init__(self,c):
        nxy=len(c.lower);z=c.mesh.points_m[:,2];height=z.max()-z.min()
        lookup={tuple(np.round(c.mesh.points_m[node,:2],12)):j for j,node in enumerate(c.lower)}
        R=np.zeros((c.n,2*nxy))
        for node,xyz in enumerate(c.mesh.points_m):
            j=lookup[tuple(np.round(xyz[:2],12))];t=(xyz[2]-z.min())/height
            R[node,j]=1-t;R[node,nxy+j]=t
        T=sparse.block_diag([R]*3).toarray()
        b=np.r_[np.arange(nxy),2*nxy+np.arange(nxy),4*nxy+np.arange(nxy)]
        perm=np.r_[b,np.setdiff1d(np.arange(6*nxy),b)];T=T[:,perm]
        self.T=T;self.Kshort=T.T@c.Kshort@T;self.M=T.T@c.M@T;self.g=T.T@c.g;self.C=c.C
        self.Kopen=self.Kshort+np.outer(self.g,self.g)/self.C;self.nb=3*nxy;self.nr=3*nxy
        self.report=dict(full_mechanical_dofs=len(c.M),reduced_dofs=T.shape[1],retained_boundary_dofs=self.nb,
            reduced_internal_dofs=self.nr,mechanical_formulation='Q2 XY / Q1 Z Galerkin restriction',electrical_formulation='unchanged full Q2 exact condensation',
            dense_matrix_bytes=self.Kshort.nbytes+self.M.nbytes+self.Kopen.nbytes,basis_bytes=T.nbytes,
            interface_identity_error=float(np.linalg.norm(T[c.boundary,:self.nb]-np.eye(self.nb))))
