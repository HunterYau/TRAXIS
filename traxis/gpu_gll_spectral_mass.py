"""Optional GLL BODY mass; exact interface projection, original mass retained.

This is an explicitly approximate research option, never the default. It does
not change stiffness, dielectric quadrature, electrode constraints, or LTS.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.spectral_mass_research import gll_diagonal,gll_mass_bound
from traxis.gpu_local_aluminum_batched import combine_factors,PACK


class ProjectedBodyMass:
    """Mass action used by the UNCHANGED LTS energy diagnostic."""
    def __init__(self,attachment,host_matrix,body_diagonal):
        import cupy as cp
        self.cp=cp;self.host=host_matrix;self.nh=attachment.nh
        self.positions=cp.asarray(attachment.positions,dtype=cp.int32)
        self.diagonal=cp.asarray(body_diagonal)
    def action(self,x):
        v=x[self.positions];y=self.diagonal[:,None]*v
        y[:self.nh]=self.host@v[:self.nh]
        out=self.cp.empty_like(x);out[self.positions]=y;return out


class GLLBatchedMass:
    def __init__(self,system,mesh,attachments):
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix
        from traxis.gpu_cached_lu import CachedLU
        from traxis.gpu_native_cusparse import NativeCachedLU,NativeLibrary
        self.cp=cp;factors=[];ids=[];free=[];matrices=[];bound_cache={};body_diagonals=[]
        for b in mesh.mass_blocks:
            factors.append(b.factor)
            ids.append(np.column_stack([b.ids+c*mesh.n for c in range(3)]))
            matrices.append(b.matrix)
        for a in attachments:
            if id(a.data) not in bound_cache:bound_cache[id(a.data)]=gll_mass_bound(a.data)
            diagonal=gll_diagonal(a.data.mesh,a.data.tensor.material.density_kg_m3)
            contact=a.data.lower if a.geometry.surface=='top' else a.data.upper
            P=a.t[contact,:a.nh]
            S=(sparse.diags(mesh.diagonal[a.host_scalar_ids])+P.T@sparse.diags(diagonal[contact])@P).tocsc()
            factors.append(splu(S,permc_spec='MMD_AT_PLUS_A'))
            ids.append(a.indices[a.positions[:a.nh]])
            matrices.append(S)
            free.append((a.indices[a.positions[a.nh:]],diagonal[a.free_nodes]))
            body_diagonals.append(np.r_[S.diagonal(),diagonal[a.free_nodes]])
        packed=np.concatenate(ids,axis=0).T.ravel().astype(np.int64)
        all_support=np.r_[packed,*[i.ravel() for i,d in free]]
        if len(np.unique(all_support))!=len(all_support):raise ValueError('Mass supports overlap')
        reserve=4*sum(f.L.data.nbytes+f.U.data.nbytes for f in factors)+len(system.stiffness.storage.diagonal)*8+packed.nbytes*12+64*2**20
        if reserve>.4*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Insufficient GPU headroom for GLL plus consistent fallback')
        self.diagonal=system.stiffness.storage.diagonal.copy()
        for i,d in free:self.diagonal[cp.asarray(i.ravel())]=cp.asarray(np.repeat(d,3))
        for i,m in zip(ids,matrices):self.diagonal[cp.asarray(i.ravel())]=cp.asarray(np.repeat(m.diagonal(),3))
        self.ids=cp.asarray(packed);self.n=len(packed)
        self.diagnostic=[(cp.asarray(i),csr_matrix(m)) for i,m in zip(ids,matrices)]
        self.body_actions=[ProjectedBodyMass(a,self.diagnostic[len(mesh.mass_blocks)+i][1],diag)
            for i,(a,diag) in enumerate(zip(attachments,body_diagonals))]
        combined=combine_factors(factors)
        self.factor=NativeCachedLU(CachedLU(combined,3),NativeLibrary())
        module=cp.RawModule(code=PACK,options=('--std=c++11','--fmad=false'))
        self.gather=module.get_function('gather_mass');self.scatter=module.get_function('scatter_mass');self.divide=module.get_function('divide_mass')
        self.report=dict(approximation=True,mass='GLL body quadrature; exact projected interface',
            scalar_rows=combined.shape[0],rhs_columns=3,factor_bytes=self.factor.bytes(),
            extra_gpu_bytes=self.factor.bytes()+self.diagonal.nbytes+self.ids.nbytes+sum(i.nbytes+m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for i,m in self.diagnostic),
            consistent_fallback_retained=True)
        self.report['consistent_to_gll_mass_bound']=max(bound_cache.values(),default=1.)
        self.report['extra_gpu_bytes']+=sum(a.positions.nbytes+a.diagonal.nbytes for a in self.body_actions)
    def apply(self,x):
        self.gather(((self.n+255)//256,),(256,),(x,self.ids,self.factor.rhs,np.int32(self.n)))
        self.divide(((len(x)+255)//256,),(256,),(x,self.diagonal,np.int64(len(x))))
        answer=self.factor.solve()
        self.scatter(((self.n+255)//256,),(256,),(x,self.ids,answer,np.int32(self.n)))
    def mass_quadratic(self,x,*,inverse=False):
        cp=self.cp
        if inverse:
            y=x.copy();self.apply(y);return cp.sum(x*y,dtype=cp.float64)
        total=cp.sum(self.diagonal*x*x,dtype=cp.float64)
        for ids,matrix in self.diagnostic:
            v=x[ids];total+=cp.sum(v*(matrix@v)-self.diagonal[ids]*v*v,dtype=cp.float64)
        return total
