"""Separate consistent-mass condensation and explicitly approximate GLL mass.

Neither path changes the original element assembly or a time integrator.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.tensor_hex import line_rule

def sparse_relative(a,b):
    return float(sparse.linalg.norm(a-b)/max(sparse.linalg.norm(b),1e-300))

def extruded_factors(data):
    """Verify M = A_xy tensor Z_z in a canonical, coordinate-derived ordering."""
    mesh=data.mesh;p=mesh.order;xyz=mesh.points_m
    scale=max(np.ptp(xyz,axis=0));keys=np.round(xyz/scale,11)
    xy,plane=np.unique(keys[:,:2],axis=0,return_inverse=True)
    z,level=np.unique(keys[:,2],return_inverse=True);nz=len(z)
    grid=np.full((len(xy),nz),-1,int);grid[plane,level]=np.arange(data.n)
    if (grid<0).any() or grid.size!=data.n:raise ValueError('Complete extruded nodal grid required')
    z_real=np.array([xyz[grid[0,j],2] for j in range(nz)])
    if nz!=mesh.layers*p+1:raise ValueError('Unexpected thickness topology')
    Z=np.zeros((nz,nz));reference=line_rule(p)[3]
    for layer in range(mesh.layers):
        ids=np.arange(layer*p,layer*p+p+1);h=z_real[ids[-1]]-z_real[ids[0]]
        Z[np.ix_(ids,ids)]+=h/2*reference
    A=(data.scalar_mass[grid[:,0]][:,grid[:,0]]/Z[0,0]).tocsc()
    expected=sparse.kron(A,Z,format='csr');actual=data.scalar_mass[grid.ravel()][:,grid.ravel()]
    error=sparse_relative(expected,actual)
    if error>2e-12:raise ValueError('Mass is not separable within FP64 tolerance')
    return SimpleNamespace(grid=grid,xy_mass=A,z_mass=Z,relative_error=error)

class CondensedMass:
    """Exact mass Schur solve exploiting unchanged affine thickness geometry.

    Mhh = Dh + Zcc P^T A P; Mff = A tensor Zff.
    S = Dh + (Zcc-Zcf inv(Zff) Zfc) P^T A P.
    No dense spatial inverse/Schur complement is formed.
    """
    def __init__(self,attachment,host_diagonal):
        a=attachment;d=a.data;self.a=a;self.parts=extruded_factors(d)
        grid=self.parts.grid;contact=0 if a.geometry.surface=='top' else grid.shape[1]-1
        other=np.delete(np.arange(grid.shape[1]),contact)
        if set(grid[:,contact])!=set(d.lower if contact==0 else d.upper):raise ValueError('Electrode/contact mismatch')
        P=a.t[grid[:,contact],:a.nh].tocsc();Z=self.parts.z_mass
        Zff=Z[np.ix_(other,other)];self.Zinv=np.linalg.inv(Zff)
        self.k=self.Zinv@Z[other,contact]
        beta=Z[contact,contact]-Z[contact,other]@self.k
        if beta<=0:raise ArithmeticError('Nonpositive condensed thickness mass')
        self.P=P;self.A=self.parts.xy_mass;self.A_lu=splu(self.A,permc_spec='MMD_AT_PLUS_A')
        ns=len(host_diagonal)//3
        host=np.asarray(host_diagonal)[:ns][a.host_scalar_ids]
        self.S=(sparse.diags(host)+beta*(P.T@self.A@P)).tocsc()
        self.S_lu=splu(self.S,permc_spec='MMD_AT_PLUS_A')
        # Canonical free-plane -> existing retained free-node scalar column.
        lookup=np.full(d.n,-1,int);lookup[a.free_nodes]=np.arange(a.nf)
        self.free=lookup[grid[:,other]]
        self.report=dict(spatial_rows=self.A.shape[0],host_rows=a.nh,free_planes=len(other),
            separability_relative_error=self.parts.relative_error,dense_spatial_inverse=False)
    def solve_scalar(self,rhs):
        rhs=np.asarray(rhs);one=rhs.ndim==1
        if one:rhs=rhs[:,None]
        nh=self.a.nh;free=rhs[nh:][self.free]
        host=rhs[:nh]-self.P.T@np.einsum('ijk,j->ik',free,self.k)
        h=self.S_lu.solve(host)
        nxy,nz,nrhs=free.shape
        transformed=self.A_lu.solve(free.reshape(nxy,nz*nrhs)).reshape(nxy,nz,nrhs)
        u=np.einsum('ab,ibc->iac',self.Zinv,transformed)-(self.P@h)[:,None,:]*self.k[None,:,None]
        out=np.empty_like(rhs);out[:nh]=h;out[nh:][self.free]=u
        return out[:,0] if one else out
    def solve(self,x):
        out=np.empty_like(x);out[self.a.positions]=self.solve_scalar(x[self.a.positions]);return out

def gll_element_diagonal(mesh,density):
    """Positive nodal GLL quadrature per element on the SAME mapped geometry."""
    p=mesh.order;nodes,weights,G,*_=line_rule(p);q=p+1
    I=np.eye(q)
    def product(a,b,c):return np.einsum('ai,bj,ck->abcijk',a,b,c).reshape(q**3,q**3)
    ref=np.stack([product(G,I,I),product(I,G,I),product(I,I,G)],axis=1)
    J=ref[None]@mesh.points_m[mesh.hexahedra][:,None]
    determinant=np.linalg.det(J)
    if np.any(determinant<=0):raise ValueError('Invalid GLL element geometry')
    w=np.einsum('a,b,c->abc',weights,weights,weights).ravel()
    return density*determinant*w


def gll_diagonal(mesh,density):
    """Nodal Qp GLL quadrature on the SAME mapped geometry; an approximation."""
    local=gll_element_diagonal(mesh,density)
    diagonal=np.zeros(len(mesh.points_m));np.add.at(diagonal,mesh.hexahedra.ravel(),local.ravel())
    if np.any(diagonal<=0):raise ArithmeticError('Nonpositive nodal mass')
    return diagonal


def gll_mass_bound(data):
    """Element row-sum bound: M_cons <= alpha M_GLL, retained under P^T M P.

    Each symmetric scaled element mass has lambda_max <= ||.||_infinity.
    A small roundoff cushion is used; no assertion M_GLL >= M_cons is made.
    This transfers an existing ordinary CFL bound, NOT an LTS certificate.
    """
    from traxis.spectral_piezoelectric import basis
    rho=data.tensor.material.density_kg_m3
    diag=gll_element_diagonal(data.mesh,rho);N=basis(data.mesh.order,6)[0]
    weight=data.tensor.weight.reshape(len(diag),-1)*rho;alpha=1.
    for start in range(0,len(diag),256):
        m=np.einsum('qi,eq,qj->eij',N,weight[start:start+256],N,optimize=True)
        r=1/np.sqrt(diag[start:start+256]);scaled=m*r[:,:,None]*r[:,None,:]
        alpha=max(alpha,float(np.max(np.sum(abs(scaled),axis=2))))
    return alpha*(1+1e-10)

def constrained_gll_mass(attachment,host_diagonal,density):
    """Retain off-diagonal interface terms P^T diag(m) P, without re-lumping."""
    a=attachment;ns=len(host_diagonal)//3;body=gll_diagonal(a.data.mesh,density)
    host=np.asarray(host_diagonal)[:ns][a.host_scalar_ids]
    matrix=(a.t.T@sparse.diags(body)@a.t+sparse.diags(np.r_[host,np.zeros(a.nf)])).tocsc()
    return SimpleNamespace(matrix=matrix,factor=splu(matrix,permc_spec='MMD_AT_PLUS_A'),body_diagonal=body)
