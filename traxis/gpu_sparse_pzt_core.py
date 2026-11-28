"""Separate low-order sparse PZT core; exact electrical Schur stays implicit.

No dense stiffness/Schur/inverse is formed. Sparse assembly uses the original
Gauss-6 matrices. Exact tensor operators remain the lower-memory fallback.
"""
import numpy as np
from traxis.spectral_piezoelectric import assemble


KERNEL=r'''
extern "C" __global__ void multiply(const int* ptr,const int* col,const double* val,
 const double* x,double* y,int rows,int columns){
 int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
 if(warp>=rows)return;double sums[BATCHES];
 for(int b=0;b<BATCHES;++b)sums[b]=0.;
 for(int j=ptr[warp]+lane;j<ptr[warp+1];j+=32){double v=val[j];int c=col[j];
  for(int b=0;b<BATCHES;++b)sums[b]+=v*x[b*columns+c];}
 for(int d=16;d;d/=2)for(int b=0;b<BATCHES;++b)sums[b]+=__shfl_down_sync(0xffffffff,sums[b],d);
 if(lane==0)for(int b=0;b<BATCHES;++b)y[b*rows+warp]=sums[b];
}
'''


def prepare(reference,max_workspace_mib=512):
    import psutil,time
    tick=time.perf_counter();mesh=reference.mesh;ne=len(mesh.hexahedra)
    forecast=ne*14*27**2*24*2
    if forecast>min(max_workspace_mib*2**20,.35*psutil.virtual_memory().available):raise MemoryError('Sparse assembly headroom; use retained tensor backend')
    matrices=assemble(mesh,reference.material,quadrature_order=6,max_workspace_mib=max_workspace_mib)
    matrices.sparse_core_setup_seconds=time.perf_counter()-tick
    matrices.sparse_core_mesh=reference.mesh;matrices.sparse_core_material=reference.material
    return matrices


class SparsePZTCore:
    def __init__(self,reference,batches=1,assembly=None,max_device_mib=256,include_diagnostics=True):
        import cupy as cp
        if type(batches) is not int or not 1<=batches<=8:raise ValueError('Sparse core batches 1..8 required')
        if not np.isfinite(max_device_mib) or max_device_mib<=0:raise ValueError('Positive finite device budget required')
        if reference.mesh.order!=2:raise ValueError('Only tested for Q2')
        a=prepare(reference) if assembly is None else assembly
        if getattr(a,'sparse_core_mesh',None) is not reference.mesh or getattr(a,'sparse_core_material',None) is not reference.material:
            raise ValueError('Sparse cache must belong to this exact mesh and material object')
        self.cp=cp;self.n=reference.n;self.batches=batches
        matrices=[a.stiffness,a.coupling.T,a.coupling]
        if include_diagnostics:matrices.extend([a.dielectric,a.mass[:self.n,:self.n]])
        matrices=[m.tocsr(copy=True) for m in matrices]
        if any(m.dtype!=np.dtype('float64') or not np.isfinite(m.data).all() for m in matrices):raise TypeError('Finite FP64 sparse matrices required')
        for m in matrices:m.sum_duplicates();m.sort_indices();m.eliminate_zeros()
        self.device_bytes=sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in matrices)
        if self.device_bytes>min(max_device_mib*2**20,.3*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Sparse core exceeds memory budget; use retained tensor backend')
        self.matrices=[]
        for m in matrices:
            if m.nnz>=np.iinfo(np.int32).max or max(m.shape)>=np.iinfo(np.int32).max:raise MemoryError('Sparse core index limit')
            self.matrices.append((cp.asarray(m.indptr,dtype=cp.int32),cp.asarray(m.indices,dtype=cp.int32),cp.asarray(m.data),*m.shape))
        self.kernel=cp.RawKernel(KERNEL,'multiply',options=('--std=c++11','--fmad=false',f'-DBATCHES={batches}'))
        self.report=dict(precision='float64',electrical_schur='unchanged implicit LU',stored_dense_inverse=False,
            stored_dense_schur=False,device_bytes=self.device_bytes,nnz=[m.nnz for m in matrices],
            assembly_seconds=getattr(a,'sparse_core_setup_seconds',None),quadrature=[6,6,6],
            includes_diagnostic_dielectric_and_mass=include_diagnostics)
        self.include_diagnostics=include_diagnostics
    def multiply(self,index,x,y):
        ptr,col,value,rows,columns=self.matrices[index]
        self.kernel(((rows+7)//8,),(256,),(ptr,col,value,x,y,np.int32(rows),np.int32(columns)))
    def apply(self,u,mechanical,scalar,mode=0):
        arrays=(u,mechanical,scalar)
        if mode not in (0,1,2,3):raise ValueError('Unknown tensor-compatible mode')
        if mode in (1,2) and not self.include_diagnostics:raise ValueError('Build with include_diagnostics for these unused production forms')
        if any(x.dtype!=np.dtype('float64') or not x.flags.c_contiguous for x in arrays):raise TypeError('Contiguous FP64 buffers required')
        if u.size!=(3 if mode==0 else 1)*self.n*self.batches or mechanical.size!=3*self.n*self.batches or scalar.size!=self.n*self.batches:raise ValueError('Wrong sparse core buffers')
        for i,x in enumerate(arrays):
            for y in arrays[i+1:]:
                if max(x.data.ptr,y.data.ptr)<min(x.data.ptr+x.nbytes,y.data.ptr+y.nbytes):raise ValueError('Overlapping buffers')
        mechanical.fill(0.);scalar.fill(0.)
        if mode==0:self.multiply(0,u,mechanical);self.multiply(1,u,scalar)
        elif mode==2:self.multiply(4,u,scalar)
        else:
            self.multiply(2,u,mechanical)
            if mode==1:self.multiply(3,u,scalar)
    def bytes(self):return self.device_bytes
