"""Separate directional mass research. Existing assemblies/adapters unchanged."""
from copy import copy
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from traxis.tensor_hex import line_rule
from traxis.spectral_mass_research import extruded_factors,gll_diagonal,sparse_relative


def family(data):
    """Keep geometry/density; change only explicitly identified mass quadrature."""
    part=extruded_factors(data);grid=part.grid;p=data.mesh.order
    Z=part.z_mass;A=part.xy_mass;nz=Z.shape[0];zg=np.zeros(nz)
    for layer in range(data.mesh.layers):
        ids=np.arange(layer*p,layer*p+p+1);xyz=data.mesh.points_m[grid[0,ids],2]
        zg[ids]+=(xyz[-1]-xyz[0])/2*line_rule(p)[1]
    dg=gll_diagonal(data.mesh,data.tensor.material.density_kg_m3)
    ag=dg[grid[:,0]]/zg[0];AG=sparse.diags(ag,format='csc');ZG=np.diag(zg)
    choices={}
    variants=[('consistent',A,Z),('gll',AG,ZG),('xy_gll_z_consistent',AG,Z),
        ('xy_consistent_z_gll',A,ZG),('xy_gll_z_half',AG,.5*(Z+ZG)),
        ('xy_quarter_consistent_z_consistent',.25*A+.75*AG,Z),
        ('xy_half_consistent_z_consistent',.5*A+.5*AG,Z)]
    permutation=np.argsort(grid.ravel())
    for name,aa,zz in variants:
        canonical=sparse.kron(aa,zz,format='csr')
        matrix=canonical[permutation][:,permutation].tocsr()
        choices[name]=SimpleNamespace(name=name,xy_mass=aa.tocsc(),z_mass=zz,matrix=matrix,
            grid=grid,approximate=name!='consistent',xy_diagonal=(aa-sparse.diags(aa.diagonal())).nnz==0,
            gll_xy_diagonal=ag,consistent_fraction={'consistent':1.,'xy_consistent_z_gll':1.,
                'xy_quarter_consistent_z_consistent':.25,'xy_half_consistent_z_consistent':.5}.get(name,0.))
    if sparse_relative(choices['consistent'].matrix,data.scalar_mass)>2e-12:raise ArithmeticError('Reference reconstruction failed')
    if sparse_relative(choices['gll'].matrix,sparse.diags(dg))>2e-12:raise ArithmeticError('GLL reconstruction failed')
    diagnostics=dict(row_sum_vs_gll_relative=float(np.linalg.norm(np.asarray(data.scalar_mass.sum(axis=1)).ravel()-dg)/np.linalg.norm(dg)),
        consistent_mass_kg=float(data.scalar_mass.sum()),gll_mass_kg=float(dg.sum()),
        reference_reconstruction_relative=sparse_relative(choices['consistent'].matrix,data.scalar_mass))
    return choices,diagnostics


def proxy_attachment(attachment,choice):
    """Shallow independent proxies; never assign into the original component."""
    out=copy(attachment);out.data=copy(attachment.data);out.data.scalar_mass=choice.matrix
    out.data.report=dict(attachment.data.report,mass='research '+choice.name)
    return out


def constrained_matrix(attachment,host_diagonal,choice):
    a=attachment;ns=len(host_diagonal)//3
    h=np.asarray(host_diagonal)[:ns][a.host_scalar_ids]
    return (a.t.T@choice.matrix@a.t+sparse.diags(np.r_[h,np.zeros(a.nf)])).tocsc()


def xy_spectral_bounds(data,consistent_fraction=1.):
    """Element bounds survive assembly: l D_xy <= A_xy <= u D_xy.

    Tiny symmetric eigensolves are guarded by reconstruction/orthogonality
    bounds and a 1e-10 roundoff cushion. Not a full-system LTS certificate.
    """
    from traxis.spectral_piezoelectric import basis
    from traxis.spectral_mass_research import gll_element_diagonal
    if not 0<=consistent_fraction<=1:raise ValueError('Convex mass fraction required')
    if data.mesh.order!=2:raise ValueError('This component bound is for Q2')
    mesh=data.mesh;rho=data.tensor.material.density_kg_m3;N=basis(2,6)[0]
    local_gll=gll_element_diagonal(mesh,rho);lo=1.;hi=1.
    for start in range(0,len(mesh.hexahedra),128):
        ids=mesh.hexahedra[start:start+128];weight=data.tensor.weight[start:start+128].reshape(len(ids),-1)*rho
        mass=np.einsum('qi,eq,qj->eij',N,weight,N,optimize=True)[:,::3,::3]
        z=mesh.points_m[ids[:,2],2]-mesh.points_m[ids[:,0],2]
        zc=z/2*line_rule(2)[3][0,0];zg=z/2*line_rule(2)[1][0]
        A=mass/zc[:,None,None];D=local_gll[start:start+128,::3]/zg[:,None]
        H=A/np.sqrt(D[:,:,None]*D[:,None,:]);eye=np.eye(9)
        H=consistent_fraction*H+(1-consistent_fraction)*eye
        eig,Q=np.linalg.eigh(H)
        residual=H-(Q*eig[:,None,:])@Q.transpose(0,2,1)
        error=np.max(np.sum(abs(residual),axis=2),axis=1)
        orth=np.max(np.sum(abs(Q.transpose(0,2,1)@Q-eye),axis=2),axis=1)
        norm=np.max(abs(eig),axis=1)
        cushion=error+orth*norm+1e-10*np.maximum(norm,1.)
        lo=min(lo,float(np.min(eig[:,0]-cushion)));hi=max(hi,float(np.max(eig[:,-1]+cushion)))
    if lo<=0:raise ArithmeticError('Positive polynomial mass bound required')
    return lo,hi


def chebyshev_plan(lower,upper,tolerance=1e-13):
    """Uniform inverse residual bound for a fixed Chebyshev polynomial.

    1/(c+d*t)=1/sqrt(l*u)*(1+2 sum_{k>=1}(-r)^k T_k(t)).
    u times the absolute geometric tail bounds ||I-H p(H)||_2.
    """
    if not (0<lower<upper and 0<tolerance<1):raise ValueError('Ordered positive interval and tolerance required')
    c=(lower+upper)/2;d=(upper-lower)/2;s=np.sqrt(lower*upper);r=d/(c+s)
    degree=0
    while 2*upper/s*r**(degree+1)/(1-r)>tolerance:
        degree+=1
        if degree>256:raise ArithmeticError('Polynomial cost exceeds component budget')
    coefficients=np.r_[1.,2*(-r)**np.arange(1,degree+1)]/s
    return SimpleNamespace(lower=lower,upper=upper,center=c,halfwidth=d,degree=degree,coefficients=coefficients,
        inverse_residual_bound=float(2*upper/s*r**(degree+1)/(1-r)),tolerance=tolerance)
