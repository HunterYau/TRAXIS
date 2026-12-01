"""Exact second-stage elimination of leaf endpoint planes from region mass.

Preserves da2a85c as reference. No mass entry is dropped or lumped. A leaf
plane contributes only beta_ll A to its diagonal and beta_lc A R to one
neighbor. Thus its elimination reuses the region's existing planar factor;
only the smaller core Schur matrix needs a new factor. All physical states
are reconstructed. This reduces the mathematical factor/solve workload.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .defect_extruded_optimization import ConsistentRegionMass,solve_real_factor,_rhs


class LeafCondensedMass:
    def __init__(self,reference):
        if not isinstance(reference,ConsistentRegionMass):raise TypeError('Verified exact region mass inverse required')
        tick=time.perf_counter();self.reference=reference;self.n=reference.n
        uses=np.zeros(len(reference.retained),int)
        for p in reference.parts:
            a=p.boundary.copy();a.eliminate_zeros();np.add.at(uses,a.indices,1)
        leaves=[]
        for j,p in enumerate(reference.parts):
            for end in range(2):
                e=p.boundary[end::2].tocsr()
                if np.all(np.diff(e.indptr)==1) and np.all(e.data==1.) and len(np.unique(e.indices))==e.shape[0] and np.all(uses[e.indices]==1):
                    leaves.append(SimpleNamespace(part=j,end=end,ids=e.indices.copy(),other=p.boundary[1-end::2].tocsr(),
                        diagonal=p.beta[end,end],cross=p.beta[end,1-end]));break
        removed=np.concatenate([p.ids for p in leaves]) if leaves else np.array([],int)
        self.core=np.setdiff1d(np.arange(len(reference.retained)),removed);self.leaves=leaves
        self.by_part={leaf.part:leaf for leaf in leaves};matrix=reference.schur[self.core][:,self.core].tocsc()
        for leaf in leaves:
            if leaf.other[:,removed].nnz:raise ArithmeticError('Leaf endpoint couples to another eliminated plane')
            leaf.other=leaf.other[:,self.core].tocsr();a=reference.parts[leaf.part].a
            matrix=matrix-(leaf.cross**2/leaf.diagonal)*(leaf.other.T@a@leaf.other)
        self.matrix=matrix.tocsc();self.factor=splu(self.matrix,permc_spec='MMD_AT_PLUS_A')
        self.report=dict(original_scalar_dofs=self.n,old_schur_dofs=len(reference.retained),core_schur_dofs=len(self.core),
            leaf_planes=len(leaves),eliminated_endpoint_dofs=len(removed),preprocessing_s=time.perf_counter()-tick,
            reference_schur_factor_nnz=reference.factor.nnz,new_schur_factor_nnz=self.factor.nnz,
            approximation=False,full_consistent_mass=True,reuses_existing_planar_factors=True)

    def solve(self,rhs):
        rhs=_rhs(rhs);one=rhs.ndim==1
        if one:rhs=rhs[:,None]
        ref=self.reference;nrhs=rhs.shape[1]
        if rhs.shape[0]!=self.n:raise ValueError('Incorrect mass RHS')
        b=rhs[ref.retained].copy()
        for p in ref.parts:
            b-=p.boundary.T@np.einsum('izk,zj->ijk',rhs[p.ids],p.w,optimize=True).reshape(-1,nrhs)
        core=b[self.core].copy()
        for leaf in self.leaves:core-=leaf.other.T@(b[leaf.ids]*(leaf.cross/leaf.diagonal))
        h=solve_real_factor(self.factor,core);out=np.empty_like(rhs);ret=np.empty_like(b);ret[self.core]=h;vfree=[]
        for j,p in enumerate(ref.parts):
            f=rhs[p.ids];nx,nz,nr=f.shape;leaf=self.by_part.get(j)
            packed=f.reshape(nx,nz*nr)
            if leaf is not None:packed=np.c_[packed,b[leaf.ids]]
            value=solve_real_factor(p.factor,packed);vfree.append(value[:,:nz*nr].reshape(nx,nz,nr))
            if leaf is not None:ret[leaf.ids]=value[:,nz*nr:]/leaf.diagonal-(leaf.cross/leaf.diagonal)*(leaf.other@h)
        out[ref.retained]=ret
        for p,v in zip(ref.parts,vfree):
            out[p.ids]=np.einsum('ab,ibj->iaj',p.zi,v,optimize=True)-np.einsum('ijk,zj->izk',(p.boundary@ret).reshape(p.ids.shape[0],2,nrhs),p.w,optimize=True)
        return out[:,0] if one else out
