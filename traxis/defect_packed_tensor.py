"""Exact packed planar SpMM/thickness action, a separate tensor alternative.

One combined four-term planar matrix is shared by identical physical bodies.
Only small 1-D thickness matrices are dense. Consistent Gauss-6 Q2 physics
and original signed shared-node mapping are unchanged.
"""
import time
import numpy as np
from scipy import sparse


CODE=r'''
extern "C" __global__ void pack_tensor(const long long* ids,const double* signs,const double* x,double* y,int rows,int nz){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<rows*nz){int row=t%rows,z=t/rows;long long at=(long long)row*nz+z;y[t]=signs[at]*x[ids[at]];}}
extern "C" __global__ void finish_tensor(const long long* ids,const double* signs,const double* line,const double* x,double* y,int rows,int nz){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<rows*nz){int row=t%rows,z=t/rows;double sum=0.;
 for(int q=0;q<4;q++)for(int k=0;k<nz;k++)sum+=line[q*nz*nz+z*nz+k]*x[q*rows+row+(long long)k*4*rows];
 long long at=(long long)row*nz+z;y[ids[at]]+=signs[at]*sum;}}
'''


class PackedTensorMechanical:
    def __init__(self,plate):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL
        from .defect_component_optimized import isotropic_tensor
        tick=time.perf_counter();self.cp=cp;self.n=plate.n;self.closed=False;self.regions=[];cache={};stored=0
        C=plate.pzt_material.stress_charge[0];inputs=[(plate.host_tensor,plate.hmap,isotropic_tensor(plate.host_material))]+[(plate.body_tensor,t,C) for t in plate.maps]
        module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.pack=module.get_function('pack_tensor');self.finish=module.get_function('finish_tensor')
        for op,mapping,material in inputs:
            if np.any(np.diff(mapping.indptr)!=1) or np.any(abs(abs(mapping.data)-1)>2e-12):raise ValueError('Qualified signed shared maps required')
            for j,r in enumerate(op.regions):
                nz=r.grid.shape[1];rows=3*r.nx;key=(id(op),j,material.tobytes())
                if key not in cache:
                    blocks=r.constitutive_blocks(material,np.zeros((3,6)),np.zeros((3,3)))['stiffness'];a=sparse.vstack(blocks,format='csr');a.eliminate_zeros();a.sort_indices()
                    if a.nnz>np.iinfo(np.int32).max:raise MemoryError('Planar CSR limit')
                    arrays=tuple(cp.asarray(v,dtype=d) for v,d in ((a.indptr,cp.int32),(a.indices,cp.int32),(a.data,cp.float64)));cache[key]=arrays;stored+=sum(v.nbytes for v in arrays)
                local=np.concatenate([r.grid+k*op.n for k in range(3)]);ids=mapping.indices[local];signs=mapping.data[local]
                if len(np.unique(ids))!=ids.size:raise ValueError('No duplicate region outputs permitted')
                entry=dict(rows=rows,nz=nz,ids=cp.asarray(ids,dtype=cp.int64),signs=cp.asarray(signs),line=cp.asarray(np.asarray(r.line)),arrays=cache[key],
                    u=cp.empty((rows,nz),dtype=cp.float64,order='F'),v=cp.empty((4*rows,nz),dtype=cp.float64,order='F'),
                    csr=cp.RawModule(code=f'#define BATCHES {nz}\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply'))
                stored+=sum(entry[k].nbytes for k in ('ids','signs','line','u','v'));self.regions.append(entry)
        self.report=dict(exact_packed_tensor=True,stored_bytes=stored,regions=len(self.regions),full_3d_stiffness_stored=False,setup_s=time.perf_counter()-tick)
    def apply(self,x,y):
        y.fill(0.)
        for r in self.regions:
            rows,nz=map(np.int32,(r['rows'],r['nz']));grid=((r['rows']*r['nz']+255)//256,)
            self.pack(grid,(256,),(r['ids'],r['signs'],x,r['u'],rows,nz))
            r['csr'](((4*r['rows']+7)//8,),(256,),(*r['arrays'],r['u'],r['v'],np.int32(4*r['rows']),rows))
            self.finish(grid,(256,),(r['ids'],r['signs'],r['line'],r['v'],y,rows,nz))
    def bind_stream(self,s):pass
    def close(self):self.closed=True
