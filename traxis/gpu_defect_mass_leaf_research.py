"""Exact leaf-plane mass condensation with persistent native GPU factors.

Subclasses the existing device mass interface; untouched graph/component
executors dispatch to this optional adapter. Original factors remain a
fallback. All analysis and allocation is outside capture.
"""
import numpy as np
from .gpu_defect_extruded_optimization import DeviceConsistentRegionMass
from .defect_mass_leaf_research import LeafCondensedMass


KERNEL=r'''
extern "C" __global__ void core_pack(const long long* ids,const double* b,double* c,int nc,int nr,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nc*count)c[t]=b[ids[t%nc]+(t/nc)*nr];}
extern "C" __global__ void leaf_condense(const int* ptr,const int* col,const double* val,const long long* ids,
 const double* b,double* c,double alpha,int nc,int nr,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nc*count){int row=t%nc,k=t/nc;double q=0.;
 for(int j=ptr[row];j<ptr[row+1];++j)q+=val[j]*b[ids[col[j]]+k*nr];c[t]-=alpha*q;}}
extern "C" __global__ void leaf_pack(const long long* ids,const double* b,double* f,int nx,int nr,int nz,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nx*count)f[t+nx*nz*count]=b[ids[t%nx]+(t/nx)*nr];}
extern "C" __global__ void core_scatter(const long long* ids,const double* h,double* b,int nc,int nr,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nc*count)b[ids[t%nc]+(t/nc)*nr]=h[t];}
extern "C" __global__ void leaf_scatter(const int* ptr,const int* col,const double* val,const long long* ids,
 const double* h,const double* f,double* b,double alpha,double diagonal,int nx,int nc,int nr,int nz,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nx*count){int row=t%nx,k=t/nx;double q=0.;
 for(int j=ptr[row];j<ptr[row+1];++j)q+=val[j]*h[col[j]+k*nc];b[ids[row]+k*nr]=f[t+nx*nz*count]/diagonal-alpha*q;}}
'''


class DeviceLeafMass(DeviceConsistentRegionMass):
    def __init__(self,leaf,nrhs=3,*,native=True):
        if not isinstance(leaf,LeafCondensedMass):raise TypeError('Exact leaf-plane reference required')
        import cupy as cp
        reserve=64*(leaf.factor.nnz+sum(p.factor.nnz for p in leaf.reference.parts))+sum(p.a.shape[0]*(p.ids.shape[1]+1)*nrhs*8*6 for p in leaf.reference.parts)
        if reserve>min(1024*2**20,.35*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Leaf mass adapter exceeds GPU component headroom')
        self._initialize(nrhs,native);self.n=leaf.n;self.nr=len(leaf.reference.retained);self.nc=len(leaf.core)
        try:
            self.retained=cp.asarray(leaf.reference.retained,dtype=cp.int64);self.core=cp.asarray(leaf.core,dtype=cp.int64)
            self.boundary_rhs=cp.empty((self.nr,nrhs),dtype=cp.float64,order='F');self.boundary_solution=cp.empty_like(self.boundary_rhs)
            self.schur=self._factor(leaf.factor,nrhs);self.parts=[]
            for j,p in enumerate(leaf.reference.parts):
                endpoint=leaf.by_part.get(j);nx,nz=p.ids.shape
                extra=dict(ids=cp.asarray(endpoint.ids,dtype=cp.int64),other=self._csr(endpoint.other),
                    transpose=self._csr(endpoint.other.T),alpha=float(endpoint.cross/endpoint.diagonal),diagonal=float(endpoint.diagonal)) if endpoint is not None else None
                self.parts.append(dict(nx=nx,nz=nz,ids=cp.asarray(p.ids,dtype=cp.int64),zi=cp.asarray(p.zi,order='C'),w=cp.asarray(p.w,order='C'),
                    boundary=self._csr(p.boundary),transpose=self._csr(p.boundary.T),leaf=extra,
                    factor=self._factor(p.factor,(nz+int(extra is not None))*nrhs)))
            module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
            self.leaf_kernels={name:module.get_function(name) for name in ('core_pack','leaf_condense','leaf_pack','core_scatter','leaf_scatter')}
            self.report=dict(leaf.report,graph_supported=native,factor_bytes=sum(f.bytes() for f in self.factors),precision='FP64')
        except BaseException:self.close();raise

    def launch_leaf(self,name,n,args):self.leaf_kernels[name](((n+255)//256,),(256,),args)

    def apply(self,x,y):
        self._validate(x,y);n,nr,nc,count=map(np.int32,(self.n,self.nr,self.nc,self.nrhs));b=self.boundary_rhs
        self._launch('pack_retained',self.nr*self.nrhs,(self.retained,x,b,nr,n,count))
        for p in self.parts:
            self._launch('condense',self.nr*self.nrhs,(*p['transpose'],p['ids'],p['w'],x,b,nr,n,np.int32(p['nz']),count))
        self.launch_leaf('core_pack',self.nc*self.nrhs,(self.core,b,self.schur.rhs,nc,nr,count))
        for p in self.parts:
            nx,nz=map(np.int32,(p['nx'],p['nz']));leaf=p['leaf']
            self._launch('pack_free',p['nx']*p['nz']*self.nrhs,(p['ids'],x,p['factor'].rhs,nx,nz,n,count))
            if leaf is not None:
                self.launch_leaf('leaf_condense',self.nc*self.nrhs,(*leaf['transpose'],leaf['ids'],b,self.schur.rhs,np.float64(leaf['alpha']),nc,nr,count))
                self.launch_leaf('leaf_pack',p['nx']*self.nrhs,(leaf['ids'],b,p['factor'].rhs,nx,nr,nz,count))
            p['factor'].solve()
        h=self.schur.solve();ret=self.boundary_solution
        self.launch_leaf('core_scatter',self.nc*self.nrhs,(self.core,h,ret,nc,nr,count))
        for p in self.parts:
            leaf=p['leaf']
            if leaf is not None:
                self.launch_leaf('leaf_scatter',p['nx']*self.nrhs,(*leaf['other'],leaf['ids'],h,p['factor'].result,ret,
                    np.float64(leaf['alpha']),np.float64(leaf['diagonal']),np.int32(p['nx']),nc,nr,np.int32(p['nz']),count))
        self._launch('scatter_retained',self.nr*self.nrhs,(self.retained,ret,y,nr,n,count))
        for p in self.parts:
            self._launch('reconstruct',p['nx']*p['nz']*self.nrhs,(*p['boundary'],p['ids'],p['zi'],p['w'],ret,p['factor'].result,y,
                np.int32(p['nx']),np.int32(p['nz']),nr,n,count))


def attach_leaf_mass(system,reference):
    """Keep the current mass as fallback; only select a separate exact adapter."""
    new=DeviceLeafMass(LeafCondensedMass(reference),system.mass.nrhs,native=system.native)
    system.reference_mass_before_leaf=system.mass;system.children.append(new);system.mass=new
    system.report=dict(system.report,leaf_mass=new.report)
    return new
