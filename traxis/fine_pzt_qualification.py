"""Memory-bounded fine-component verification; retained verifier is unchanged.

Streaming inertia checks avoid full-size sparse difference temporaries. This
does not change an eigenvalue, the physical formulation, or an acceptance gate.
"""
import gc,hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu,eigsh,LinearOperator
from .defect_fine_transient_reference import FineTransientReference
from .defect_extruded_optimization import solve_real_factor


def streamed_ldlt(factor,block=192):
    """||U-D L.T||F / ||U||F, with bounded column-block temporaries."""
    if not np.array_equal(factor.perm_r,factor.perm_c):
        raise ArithmeticError('Inertia requires symmetric permutations')
    U=factor.U;Lt=factor.L.T;d=U.diagonal();numerator=[];denominator=[]
    for first in range(0,U.shape[1],block):
        a=U[:,first:first+block]
        b=Lt[:,first:first+block].tocsc();b.data*=d[b.indices]
        delta=a-b
        numerator.append(float(np.dot(delta.data,delta.data)))
        denominator.append(float(np.dot(a.data,a.data)))
    return float(np.sqrt(math.fsum(numerator)/math.fsum(denominator))),d


class BoundedFineTransient(FineTransientReference):
    def __init__(self,model,projection,*,modes=512,moments=8,checkpoint=None):
        tick=time.perf_counter();self.model=model;self.p=projection.tocsc();self.n=self.p.shape[1]
        if np.ptp(model.host.points_m[:,:2],axis=0).max()>.0060000001 or self.n>50000:
            raise ValueError('Frozen 6-mm component verifier only')
        if not 16<=modes<=512 or not 3<=moments<=12:raise ValueError('Bounded initial spectrum required')
        self.m=(self.p.T@model.m@self.p).tocsc();self.ke=(self.p.T@model.k@self.p).tocsc()
        self.bi=(self.p.T@model.bi).tocsc();self.g=np.asarray(self.p.T@model.g);self.c=self.g/model.cap
        self.di=splu(model.di);self.mass=splu(self.m,permc_spec='MMD_AT_PLUS_A');self.moments=moments
        self.scale=np.sqrt(np.maximum(abs(self.ke.diagonal()),1e-100));self.esi=1/np.sqrt(model.di.diagonal());self.vsi=1/np.sqrt(model.cap)
        self.b=sparse.diags(1/self.scale)@self.bi@sparse.diags(self.esi)
        self.dg=sparse.csc_matrix((self.g/self.scale*self.vsi)[:,None]);self.ed=sparse.diags(self.esi)@model.di@sparse.diags(self.esi)
        self.factor=self.factor_at(0.)
        kop=LinearOperator((self.n,self.n),matvec=self.stiffness,matmat=self.stiffness,dtype=float)
        inv=LinearOperator((self.n,self.n),matvec=self.solve,matmat=self.solve,dtype=float)
        self.checkpoint=None if checkpoint is None else Path(checkpoint)
        fingerprint=hashlib.sha256()
        for a in (self.m.data,self.m.indices,self.m.indptr,self.ke.data,self.ke.indices,self.ke.indptr,
                  self.bi.data,self.g,np.array([modes,moments,model.cap])):fingerprint.update(np.ascontiguousarray(a).tobytes())
        self.fingerprint=fingerprint.hexdigest()
        family=getattr(self,'operator_family','open_circuit')
        meta=None if self.checkpoint is None else self.checkpoint.with_suffix('.json')
        if meta is not None and meta.exists():
            old=json.loads(meta.read_bytes())
            if old['fingerprint']!=self.fingerprint:raise ValueError('Existing eigencheckpoint has different matrices')
            if old.get('operator_family','open_circuit')!=family:raise ValueError('Eigencheckpoint has different electrode loading')
            val=np.load(self.checkpoint.with_suffix('.values.npy'));v=np.load(self.checkpoint.with_suffix('.vectors.npy'))
            print('Reused fine eigencheckpoint',meta,flush=True)
        else:
            val,v=eigsh(kop,M=self.m,k=modes,sigma=0.,OPinv=inv,tol=2e-11,ncv=min(self.n,2*modes+16))
            order=np.argsort(val);val=val[order];v=v[:,order]
            if meta is not None:
                np.save(self.checkpoint.with_suffix('.values.npy'),val)
                np.save(self.checkpoint.with_suffix('.vectors.npy'),v)
                meta.write_text(json.dumps(dict(fingerprint=self.fingerprint,operator_family=family))+'\n')
        # Residual and M-orthogonality are checked in blocks to avoid creating
        # several complete n-by-512 products concurrently.
        num=den=0.;orth=0.
        for start in range(0,len(val),32):
            x=v[:,start:start+32];mx=self.m@x;kx=self.stiffness(x)
            num+=np.linalg.norm(kx-mx*val[None,start:start+32])**2;den+=np.linalg.norm(kx)**2
            gram=v.T@mx;gram[start:start+x.shape[1]]-=np.eye(x.shape[1]);orth+=np.linalg.norm(gram)**2
        residual=np.sqrt(num/den);ortho=np.sqrt(orth/len(val))
        if val.min()<=0 or max(residual,ortho)>2e-7:raise ArithmeticError(('Fine eigenpairs failed',residual,ortho))
        gaps=np.diff(val)/val[:-1];choices=np.flatnonzero(gaps>1e-6)
        if not len(choices):raise ArithmeticError('Separated tail eigenvalue required')
        index=int(choices[-1]);self.floor=float((val[index]+val[index+1])/2)
        inertia=self.factor_at(self.floor);ldlt_error,diagonal=streamed_ldlt(inertia)
        negative=int(np.sum(diagonal<0))-len(model.inside)-1
        if ldlt_error>2e-9 or negative!=index+1:raise ArithmeticError(('Fine numerical inertia failed',negative,index+1,ldlt_error))
        del inertia;gc.collect()
        self.lam=val[:index+1];self.v=v[:,:index+1];self.obs=self.v.T@self.c
        self.refresh_tail()
        self.report=dict(mechanical_dofs=self.n,modes_computed=modes,modes_retained=index+1,
            tail_floor_hz=np.sqrt(self.floor)/(2*np.pi),numerical_inertia=negative,ldlt_relative_error=ldlt_error,
            eigen_residual=float(residual),mass_orthogonality=float(ortho),static_moments=moments,
            preprocessing_s=time.perf_counter()-tick,input_spatial_discretization_preserved=True,time_marching=False,
            streamed_inertia=True,reference='Original full consistent mass/electrical equations',
            certificate_scope='Numerically checked inertia/eigenpairs/static solves, not interval arithmetic')

    def refresh_tail(self):
        self.obs=self.v.T@self.c
        self.compliance=float(self.c@self.solve(self.c));low=np.sum(self.obs**2/self.lam)
        self.ctail=np.sqrt(max(0.,self.compliance-low)+2e-11*(abs(self.compliance)+abs(low)))
        c0=solve_real_factor(self.mass,self.c)-self.v@self.obs
        self.c_tail_norms=self.inverse_tail_norms(c0)
