"""Separate persistent CUDA-12 SpSV adapter for the existing exact LU factors.

Nine-argument solve signature verified against NVIDIA CUDA-12.9 docs.
DnVec descriptors, analysis, handles and workspaces persist before capture.
SpSM/CuPy reference implementations are not modified.
"""
import ctypes as ct
from .gpu_native_cusparse import NativeCachedLU,P,I
from .gpu_cached_lu import CachedLU
from .gpu_defect_complete import BudgetedLeafMass


class NativeSVTriangle:
    def __init__(self,library,handle,reference):
        self.library=library;self.reference=reference;self.handle=handle;self.closed=False;self.items=[];self.analysis_calls=0
        self.create=library.function('cusparseSpSV_createDescr',(ct.POINTER(P),));self.destroy=library.function('cusparseSpSV_destroyDescr',(P,))
        self.create_vec=library.function('cusparseCreateDnVec',(ct.POINTER(P),ct.c_int64,P,I));self.destroy_vec=library.function('cusparseDestroyDnVec',(P,))
        args=(P,I,P,P,P,P,I,I,P)
        self.buffer=library.function('cusparseSpSV_bufferSize',args+(ct.POINTER(ct.c_size_t),));self.analysis=library.function('cusparseSpSV_analysis',args+(P,));self.run=library.function('cusparseSpSV_solve',args)
        self.workspace_bytes=0
        try:
            n=reference.rhs.shape[0]
            for col in range(reference.rhs.shape[1]):
                desc=P();x=P();y=P();library.check(self.create(ct.byref(desc)))
                library.check(self.create_vec(ct.byref(x),n,reference.rhs.data.ptr+col*n*8,reference.dtype));library.check(self.create_vec(ct.byref(y),n,reference.out.data.ptr+col*n*8,reference.dtype))
                a=(handle,reference.op,reference.alpha.ctypes.data,reference.a.desc,x,y,reference.dtype,0,desc)
                size=ct.c_size_t();library.check(self.buffer(*a,ct.byref(size)));workspace=library.cp.empty(size.value,dtype=library.cp.int8)
                self.items.append((desc,x,y,a,workspace));library.check(self.analysis(*a,workspace.data.ptr));self.analysis_calls+=1;self.workspace_bytes+=workspace.nbytes
            # Match NativeCachedLU.bytes() without inventing an allocation.
            self.workspace=type('WorkspaceAccounting',(),dict(nbytes=self.workspace_bytes))()
        except BaseException:self.close();raise
    def solve(self):
        if self.closed:raise RuntimeError('SpSV factor closed')
        for _,_,_,args,_ in self.items:self.library.check(self.run(*args))
    def close(self):
        if not self.closed:
            for desc,x,y,_,_ in self.items:
                self.library.check(self.destroy(desc));self.library.check(self.destroy_vec(x));self.library.check(self.destroy_vec(y))
            self.closed=True


class NativeSVLU(NativeCachedLU):
    def __init__(self,fallback,library=None):
        # Reuse exact permutation/factor plumbing. Only exchange plans.
        super().__init__(fallback,library)
        old_lower,old_upper=self.lower,self.upper
        try:
            self.lower=NativeSVTriangle(self.library,self.handle,fallback.lower);self.upper=NativeSVTriangle(self.library,self.handle,fallback.upper)
        except BaseException:self.close(close_fallback=False);raise
        finally:old_lower.close();old_upper.close()
        self.backend='native SpSV per RHS'


class VectorLeafMass(BudgetedLeafMass):
    def __init__(self,leaf,*,native=True,budget_bytes=None,all_rhs=False):
        self.all_rhs=all_rhs;super().__init__(leaf,native=native,budget_bytes=budget_bytes)
        self.report=dict(self.report,single_rhs_SpSV=True,all_rhs_SpSV=all_rhs,reference_SpSM_preserved=True)
    def _factor(self,reference,nrhs):
        fallback=CachedLU(reference,nrhs)
        try:f=(NativeSVLU(fallback,self.library) if nrhs==1 or self.all_rhs else NativeCachedLU(fallback,self.library)) if self.native else fallback
        except BaseException:fallback.close();raise
        self.factors.append(f);return f
