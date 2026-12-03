"""Exact Riesz partition for consistent-mass aluminum/PZT LF2(2).

P=I-Ec Mcc^-1 Ec.T M is the M-orthogonal complement of coarse coordinates.
It includes every consistent-mass tail. No change to local_time.lf2_step.
The p=2 closed recurrence is coordinate invariant; higher p stays disabled.
"""
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .local_time import lf2_step
from .defect_scalable_assembly import restricted_leaf_mass


class MassOrthogonalPartition:
    def __init__(self,plate,fine,*,structured=True):
        tick=time.perf_counter();fine=np.asarray(fine)
        if fine.dtype!=np.dtype(bool) or fine.shape!=(plate.n,) or not fine.any():raise ValueError('Explicit nonempty fine mask required')
        self.plate=plate;self.n=plate.n;self.fine=fine.copy();self.coarse=np.flatnonzero(~fine);self.ids=np.flatnonzero(fine)
        self.mcf=plate.m[self.coarse][:,self.ids].tocsr();self.mcc=plate.m[self.coarse][:,self.coarse].tocsc()
        self.inverse=None if not len(self.coarse) else (restricted_leaf_mass(plate,self.coarse) if structured else splu(self.mcc))
        self.structured=structured;self.report=dict(coarse_dofs=len(self.coarse),fine_dofs=len(self.ids),
            preprocessing_s=time.perf_counter()-tick,full_consistent_mass=True,projection='I-Ec Mcc^-1 Ec.T M',
            dropped_mass_terms=0,explicit_dense_lift=False,ratios=[1,2],coarse_mass_backend='region/leaf Cartesian batch' if structured else 'full sparse reference')

    def solve_coarse(self,x):return x if self.inverse is None else self.inverse.solve(x)

    def project(self,x):
        x=np.asarray(x);y=np.zeros_like(x);y[self.ids]=x[self.ids]
        if len(self.coarse):y[self.coarse]=-self.solve_coarse(self.mcf@x[self.ids])
        return y

    def lift(self,q):
        """Physical u=Tq, T=[I,-Mcc^-1 Mcf;0,I], applied without storing D."""
        y=np.asarray(q).copy()
        if len(self.coarse):y[self.coarse]-=self.solve_coarse(self.mcf@q[self.ids])
        return y

    def unlift(self,u):
        y=np.asarray(u).copy()
        if len(self.coarse):y[self.coarse]+=self.solve_coarse(self.mcf@u[self.ids])
        return y

    def check_force(self,force):
        force=np.asarray(force)
        if force.shape!=(self.n,) or not np.isfinite(force).all():raise ValueError('Finite physical nodal force required')
        if np.linalg.norm(force[self.coarse])>2e-12*max(np.linalg.norm(force),1e-300):
            raise ValueError('LF2 fine-source contract: force support must be inside selected fine coordinates')
        a=self.plate.grouped_mass.solve(force)
        error=float(np.linalg.norm(self.project(a)-a)/max(np.linalg.norm(a),1e-300))
        if error>2e-9:raise ArithmeticError('Mass-orthogonal source closure failed')
        return a,error

    def step(self,old,current,H,force,source,time_s,ratio=2):
        if ratio not in (1,2):raise ValueError('Only original LF2(1/2) is qualified with this physical projector')
        a,_=self.check_force(force) if ratio==2 else (self.plate.grouped_mass.solve(force),0.)
        local=(lambda x:self.plate.action(self.project(x))) if ratio==2 else self.plate.action
        return lf2_step(old,current,H,ratio,self.plate.action,local,np.ones(self.n,bool),a,source,time_s)

    def numerical_certificate(self,H,ratio=2,*,max_dense=1800):
        """Complete small-system pencil, not a sparse Ritz value called a bound."""
        from scipy.linalg import eigvalsh
        if self.n>max_dense:raise MemoryError('Use the conservative assembled bound for large layouts')
        if ratio not in (1,2) or not np.isfinite(H) or H<=0:raise ValueError('Positive H and ratio 1/2')
        eye=np.eye(self.n);a=self.plate.action(eye)
        b=H*H*a-(H**4/16*a@self.project(a) if ratio==2 else 0.)
        m=self.plate.m.toarray();weighted=m@b
        asym=np.linalg.norm(weighted-weighted.T)/max(np.linalg.norm(weighted),1e-300)
        if asym>2e-9:raise ArithmeticError('Effective LF2 operator is not M-self-adjoint')
        values=eigvalsh((weighted+weighted.T)/2,m)
        tol=1e-10*max(abs(values).max(),1e-300)
        passed=bool(values[0]>=-tol and values[-1]<4.)
        if not passed:raise ArithmeticError(f'Effective LF2 stability failed: [{values[0]}, {values[-1]}], cutoff 4')
        return dict(effective_min=float(values[0]),effective_max=float(values[-1]),symmetry_relative=float(asym),
            theoretical_cutoff=4.,passed=True,scope='All eigenvalues of small assembled pencil',H_s=H,ratio=ratio)


def conservative_stability(plate,*,batch=128):
    """Guaranteed algebraic upper bound with unchanged consistent mass.

    Q2 reference mass >= .4^3 times GLL reference diagonal. Positive Gauss-6
    integration with minimum sampled detJ preserves that inequality (all mass
    polynomials are integrated exactly by Gauss-3). Shared maps have one signed
    unit entry per physical row. cD=cE+e.T eps^-1 e bounds every admissible
    quasi-static electric Schur energy. No Ritz estimate is treated as an upper.
    """
    from .recess_hex import lagrange_values
    from .defect_component_optimized import isotropic_tensor
    x,w=np.polynomial.legendre.leggauss(plate.host_tensor.quadrature);n,d=lagrange_values(2,x)
    ref=np.stack([np.einsum('ai,bj,ck->abcijk',d,n,n),np.einsum('ai,bj,ck->abcijk',n,d,n),np.einsum('ai,bj,ck->abcijk',n,n,d)],axis=3).reshape(-1,3,27)
    gll=np.einsum('i,j,k->ijk',[1/3,4/3,1/3],[1/3,4/3,1/3],[1/3,4/3,1/3]).ravel()
    diagonal=np.zeros(plate.n)
    for op,rho,mapping in [(plate.host_tensor,plate.host_material.density_kg_m3,plate.hmap),
        *((plate.body_tensor,plate.pzt_material.density_kg_m3,t) for t in plate.maps)]:
        scalar=np.zeros(op.n)
        for first in range(0,len(op.mesh.hexahedra),batch):
            ids=op.mesh.hexahedra[first:first+batch];jac=np.einsum('qai,eij->eqaj',ref,op.mesh.points_m[ids]);det=np.linalg.det(jac)
            if det.min()<=0:raise ValueError('Nonpositive element determinant')
            np.add.at(scalar,ids.ravel(),(rho*.4**3*det.min(axis=1)[:,None]*gll).ravel())
        row=sparse.diags(np.tile(scalar,3));diagonal+=np.asarray(mapping.power(2).T@row.diagonal()).ravel()
        counts=np.diff(mapping.indptr)
        if np.any(counts>1) or np.any(abs(abs(mapping.data)-1)>2e-12):raise ValueError('Bound requires shared signed unit maps, no interpolated tie')
    if np.any(diagonal<=0):raise ArithmeticError('Mass lower bound is singular')
    c,e,eps=plate.pzt_material.stress_charge;delta=e.T@np.linalg.solve(eps,e)
    extra=plate.body_tensor.assemble(delta,np.zeros((3,6)),np.zeros((3,3)),plate.pzt_material.density_kg_m3).stiffness
    upper=plate.k.copy()
    for t in plate.maps:upper+=t.T@extra@t
    s=1/np.sqrt(diagonal);maximum=0.
    for first in range(0,plate.n,4096):
        a=upper[first:first+4096];row=np.asarray(abs(a)@s).ravel()*s[first:first+a.shape[0]];maximum=max(maximum,float(row.max()))
    return dict(lambda_upper_s2=maximum,uniform_dt_cutoff_s=2/np.sqrt(maximum),
        safe_lts2_coarse_cutoff_s=2/np.sqrt(maximum),fine_positivity_cutoff_s=4/np.sqrt(maximum),
        note='Sufficient uniform bound also guarantees LF2(2); conservative, not the actual maximal LTS step',
        mass_lower_min_kg=float(diagonal.min()),electrical_bound='cD=cE+e.T eps^-1 e',mass='unchanged full consistent')


def element_stability(plate):
    """Sharper assembled energy bound from COMPLETE 81x81 element pencils.

    Ke(cD)<=lambda_e Me implies sum T_e.T Ke T_e <=max(lambda_e) M.
    No iterative full-system Ritz value, modal cutoff or dropped mass term.
    This sufficient bound applies to uniform LF2 and mass-orthogonal LF2(2).
    The 1e-10 padding covers numerical local eigensolve error, not a CFL factor.
    """
    from scipy.linalg import eigh
    from types import SimpleNamespace
    from .defect_component_optimized import isotropic_tensor
    from .spectral_piezoelectric import element_matrices
    tick=time.perf_counter();c,e,eps=plate.pzt_material.stress_charge
    materials=[(plate.host_tensor,isotropic_tensor(plate.host_material),plate.host_material.density_kg_m3),
               (plate.body_tensor,c+e.T@np.linalg.solve(eps,e),plate.pzt_material.density_kg_m3)]
    maximum=0.;residual=0.;count=0;cache={}
    for op,C,rho in materials:
        material=SimpleNamespace(stress_charge=(C,np.zeros((3,6)),np.zeros((3,3))),density_kg_m3=rho)
        for ids in op.mesh.hexahedra:
            xyz=op.mesh.points_m[ids];relative=xyz-xyz[0];key=(rho,C.tobytes(),relative.tobytes())
            if key not in cache:
                k,ms,*_=element_matrices(relative,material,2,op.quadrature);m=sparse.block_diag([ms]*3).toarray()
                values,v=eigh((k+k.T)/2,m,subset_by_index=(80,80));lam=float(values[0]);r=np.linalg.norm(k@v-m@v*lam)/np.linalg.norm(k@v)
                if not np.isfinite(lam) or lam<=0 or r>1e-10:raise ArithmeticError('Local complete eigenvalue bound failed')
                cache[key]=lam*(1+1e-10);residual=max(residual,float(r));count+=1
            maximum=max(maximum,cache[key])
    return dict(lambda_upper_s2=maximum,uniform_dt_cutoff_s=2/np.sqrt(maximum),safe_lts2_coarse_cutoff_s=2/np.sqrt(maximum),
        method='maximum complete element cD/consistent-M eigenvalue, assembled-energy inequality',
        numerical_padding_relative=1e-10,maximum_local_eigen_residual=residual,unique_element_pencils=count,
        preprocessing_s=time.perf_counter()-tick,scope='Sufficient stability bound; not maximal coupled LTS step; no temporal accuracy guarantee')
