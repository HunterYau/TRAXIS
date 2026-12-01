"""Persistent GPU adapters for exact, piecewise-extruded component inverses.

Reuses the existing FP64 cached/native cuSPARSE implementation without
modification. All analysis/allocation occurs before capture. No CPU transfers,
factorization, stream mutation, or synchronization occurs in apply(). These
are operator adapters, not a new time-stepping implementation.
Each adapter is single-stream and non-reentrant, like its cached factor.
Bind the stream before capture; keep the owner alive until graph work ends.
"""
import numpy as np
from .defect_extruded_optimization import ConsistentRegionMass,SeparatedDielectric


KERNEL=r'''
extern "C" __global__ void pack_retained(const long long* ids,const double* x,double* b,int nr,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nr*count){int r=t%nr,c=t/nr;b[t]=x[ids[r]+c*n];}}
extern "C" __global__ void condense(const int* ptr,const int* col,const double* value,const long long* ids,
 const double* w,const double* x,double* b,int nr,int n,int nz,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nr*count){int r=t%nr,c=t/nr;double sum=0.;
 for(int j=ptr[r];j<ptr[r+1];++j){int xy=col[j]/2,end=col[j]%2;double q=0.;
 for(int z=0;z<nz;++z)q+=w[2*z+end]*x[ids[xy*nz+z]+c*n];sum+=value[j]*q;}b[t]-=sum;}}
extern "C" __global__ void pack_free(const long long* ids,const double* x,double* b,int nx,int nz,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nx*nz*count){int i=t%nx,j=t/nx,c=j%count,z=j/count;b[t]=x[ids[i*nz+z]+c*n];}}
extern "C" __global__ void scatter_retained(const long long* ids,const double* b,double* y,int nr,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nr*count){int r=t%nr,c=t/nr;y[ids[r]+c*n]=b[t];}}
extern "C" __global__ void reconstruct(const int* ptr,const int* col,const double* value,const long long* ids,
 const double* zi,const double* w,const double* h,const double* f,double* y,int nx,int nz,int nr,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nx*nz*count){int i=t%nx,j=t/nx,c=j%count,z=j/count;double sum=0.;
 for(int q=0;q<nz;++q)sum+=zi[z*nz+q]*f[i+(q*count+c)*nx];
 for(int end=0;end<2;++end){int row=2*i+end;double b=0.;for(int q=ptr[row];q<ptr[row+1];++q)b+=value[q]*h[col[q]+c*nr];sum-=w[2*z+end]*b;}
 y[ids[i*nz+z]+c*n]=sum;}}
extern "C" __global__ void electric_pack(const int* ids,const double* v,const double* x,double* b,int nx,int nz,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nx*nz*count){int i=t%nx,j=(t/nx)%nz,c=t/(nx*nz);double sum=0.;
 for(int z=0;z<nz;++z)sum+=v[z*nz+j]*x[ids[i*nz+z]+c*n];b[t]=sum;}}
extern "C" __global__ void electric_scatter(const int* ids,const double* v,const double* b,double* y,int nx,int nz,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<nx*nz*count){int i=t%nx,z=(t/nx)%nz,c=t/(nx*nz);double sum=0.;
 for(int j=0;j<nz;++j)sum+=v[z*nz+j]*b[i+j*nx+c*nx*nz];y[ids[i*nz+z]+c*n]=sum;}}
extern "C" __global__ void open_port(const double* g,const double* voltage,double* y,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*count)y[t]+=g[t%n]*voltage[t/n];}
extern "C" __global__ void pack_cartesian(const int* ids,const double* x,double* b,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*n*count){int i=t%n,c=(t/n)%3,k=t/(3*n);b[t]=x[ids[c*n+i]+k*(3*n)];}}
extern "C" __global__ void scatter_cartesian(const int* ids,const double* b,double* y,int n,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*n*count){int i=t%n,c=(t/n)%3,k=t/(3*n);y[ids[c*n+i]+k*(3*n)]=b[t];}}
'''


class _Owner:
    def _initialize(self,nrhs,native):
        import cupy as cp
        from .gpu_native_cusparse import NativeLibrary
        if type(nrhs) is not int or not 1<=nrhs<=32:raise ValueError('Fixed RHS count 1..32 required')
        self.cp=cp;self.nrhs=nrhs;self.native=native;self.factors=[];self.closed=False
        self.library=NativeLibrary() if native else None
        module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
        self.kernels={s:module.get_function(s) for s in ('pack_retained','condense','pack_free','scatter_retained','reconstruct','electric_pack','electric_scatter','open_port','pack_cartesian','scatter_cartesian')}

    def _factor(self,reference,nrhs):
        from .gpu_cached_lu import CachedLU
        from .gpu_native_cusparse import NativeCachedLU
        fallback=CachedLU(reference,nrhs)
        try:f=NativeCachedLU(fallback,self.library) if self.native else fallback
        except BaseException:fallback.close();raise
        self.factors.append(f);return f

    def _csr(self,a):
        a=a.tocsr()
        if max(a.shape)>np.iinfo(np.int32).max or a.nnz>np.iinfo(np.int32).max:raise MemoryError('CSR index overflow')
        return tuple(self.cp.asarray(v,dtype=d) for v,d in ((a.indptr,np.int32),(a.indices,np.int32),(a.data,np.float64)))

    def bind_stream(self,stream):
        if not self.native:raise RuntimeError('Retained CuPy fallback is not CUDA Graph compatible')
        for f in self.factors:f.bind_stream(stream)

    def _validate(self,x,y):
        if self.closed:raise RuntimeError('Operator has been closed')
        if not all(isinstance(a,self.cp.ndarray) for a in (x,y)):raise TypeError('GPU buffers required; no implicit CPU transfer')
        if any(a.dtype!=np.dtype('float64') or a.shape!=(self.n,self.nrhs) or not a.flags.f_contiguous for a in (x,y)):
            raise ValueError('Independent fixed-size Fortran-contiguous FP64 input/output required')
        if max(x.data.ptr,y.data.ptr)<min(x.data.ptr+x.nbytes,y.data.ptr+y.nbytes):raise ValueError('Input/output overlap')

    def _launch(self,name,count,args):
        self.kernels[name](((count+255)//256,),(256,),args)

    def close(self):
        if not self.closed:
            for f in self.factors:f.close()
            self.closed=True

    @property
    def cuda_graph_capture_supported(self):return self.native and not self.closed


class DeviceConsistentRegionMass(_Owner):
    def __init__(self,reference,nrhs=3,*,native=True):
        if not isinstance(reference,ConsistentRegionMass):raise TypeError('Verified consistent-region inverse required')
        reserve=8*(reference.report['factor_nnz']*32+reference.n*nrhs*8)
        import cupy as cp
        if reserve>min(1024*2**20,.35*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Component mass GPU headroom')
        self._initialize(nrhs,native);self.n=reference.n;self.nr=len(reference.retained)
        try:
            self.retained=cp.asarray(reference.retained,dtype=cp.int64);self.schur=self._factor(reference.factor,nrhs);self.parts=[]
            for p in reference.parts:
                nx,nz=p.ids.shape
                self.parts.append(dict(nx=nx,nz=nz,ids=cp.asarray(p.ids,dtype=cp.int64),zi=cp.asarray(p.zi,order='C'),
                    w=cp.asarray(p.w,order='C'),boundary=self._csr(p.boundary),transpose=self._csr(p.boundary.T),factor=self._factor(p.factor,nz*nrhs)))
            self.report=dict(reference.report,backend='persistent GPU cuSPARSE',graph_supported=native,
                factor_bytes=sum(f.bytes() for f in self.factors),approximation=False)
        except BaseException:self.close();raise

    def apply(self,x,y):
        self._validate(x,y);n,nr,count=map(np.int32,(self.n,self.nr,self.nrhs))
        self._launch('pack_retained',self.nr*self.nrhs,(self.retained,x,self.schur.rhs,nr,n,count))
        for p in self.parts:
            nx,nz=map(np.int32,(p['nx'],p['nz']))
            self._launch('condense',self.nr*self.nrhs,(*p['transpose'],p['ids'],p['w'],x,self.schur.rhs,nr,n,nz,count))
            self._launch('pack_free',p['nx']*p['nz']*self.nrhs,(p['ids'],x,p['factor'].rhs,nx,nz,n,count))
        h=self.schur.solve()
        self._launch('scatter_retained',self.nr*self.nrhs,(self.retained,h,y,nr,n,count))
        for p in self.parts:
            f=p['factor'].solve();nx,nz=map(np.int32,(p['nx'],p['nz']))
            self._launch('reconstruct',p['nx']*p['nz']*self.nrhs,(*p['boundary'],p['ids'],p['zi'],p['w'],h,f,y,nx,nz,nr,n,count))


class DeviceSeparatedDielectric(_Owner):
    def __init__(self,reference,nrhs=3,*,native=True):
        if not isinstance(reference,SeparatedDielectric):raise TypeError('Verified separated electrical inverse required')
        from .gpu_local_aluminum_batched import combine_factors
        import cupy as cp
        if 16*sum(f.nnz for f in reference.factors)*16>min(1024*2**20,.35*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Component electrical GPU headroom')
        self._initialize(nrhs,native);self.n=len(reference.inside);self.nx,self.nz=reference.lookup.shape
        try:
            self.lookup=cp.asarray(reference.lookup,dtype=cp.int32);self.v=cp.asarray(reference.v,order='C')
            self.factor=self._factor(combine_factors(reference.factors),nrhs)
            self.report=dict(reference.report,backend='batched separated native cuSPARSE',graph_supported=native,
                factor_bytes=self.factor.bytes(),approximation=False)
        except BaseException:self.close();raise

    def apply(self,x,y):
        self._validate(x,y);args=tuple(map(np.int32,(self.nx,self.nz,self.n,self.nrhs)))
        self._launch('electric_pack',self.n*self.nrhs,(self.lookup,self.v,x,self.factor.rhs,*args))
        answer=self.factor.solve()
        self._launch('electric_scatter',self.n*self.nrhs,(self.lookup,self.v,answer,y,*args))


class DeviceDefectComponent(_Owner):
    """Graph-ready combined component action M^-1 (KE+Bi Di^-1 Bi'+gg'/C).

    Restores the earlier optimized warp-CSR, persistent electrical SpSM and
    graph facilities to these *fully consistent*, stepped component models.
    Uses exactly the new contact congruences, not the old diagonal-host mass
    assumption. Not wired into a production or LTS runner.
    """
    def __init__(self,model,nrhs=1,*,separated_electrical=True,mass_backend='structured',native=True):
        import cupy as cp
        from scipy.sparse.linalg import splu
        from .gpu_sparse_pzt_core import KERNEL as CSR_KERNEL
        if not 1<=nrhs<=8:raise ValueError('Component batches 1..8 required')
        if mass_backend not in ('structured','reference'):raise ValueError('Choose exact structured or retained full mass factor')
        reserve=4*sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes for a in (model.k,model.bi))+64*2**20
        if reserve>min(1536*2**20,.35*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Coupled component GPU workspace headroom')
        self._initialize(nrhs,native);self.n=model.nd;self.children=[]
        try:
            self.arrays=[self._csr(a) for a in (model.k,model.bi,model.bi.T)]
            self.shapes=[a.shape for a in (model.k,model.bi,model.bi.T)]
            self.csr=cp.RawKernel(CSR_KERNEL,'multiply',options=('--std=c++11','--fmad=false',f'-DBATCHES={nrhs}'))
            self.force=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force)
            self.g=cp.asarray(model.g);self.cap=model.cap;self.voltage=cp.empty((1,nrhs),dtype=cp.float64,order='F')
            self.electric_rhs=cp.empty((len(model.inside),nrhs),dtype=cp.float64,order='F');self.eta=cp.empty_like(self.electric_rhs)
            c,e,eps=model.pzt_material.stress_charge
            if separated_electrical:
                separated=SeparatedDielectric(model.body_tensor,eps)
                if not np.array_equal(separated.inside,model.inside):raise ValueError('Electrical ordering mismatch')
                self.electric=DeviceSeparatedDielectric(separated,nrhs,native=native)
                self.children.append(self.electric)
            else:self.electric=self._factor(splu(model.di.tocsc(),permc_spec='MMD_AT_PLUS_A'),nrhs)
            positions=np.stack([np.flatnonzero(model.components==c) for c in range(3)])
            self.ns=positions.shape[1];self.positions=cp.asarray(positions,dtype=cp.int32)
            hmap=model.hmap[:model.nh,:][:,positions[0]];t=model.t[:len(model.body.points_m),:][:,positions[0]]
            if mass_backend=='structured':
                cpu_mass=ConsistentRegionMass([(model.host_tensor,model.host_material.density_kg_m3,hmap),
                    (model.body_tensor,model.pzt_material.density_kg_m3,t)],self.ns)
                self.mass=DeviceConsistentRegionMass(cpu_mass,3*nrhs,native=native);self.children.append(self.mass)
            else:
                matrix=model.m[positions[0]][:,positions[0]].tocsc()
                cpu_mass=splu(matrix,permc_spec='MMD_AT_PLUS_A')
                if cpu_mass.nnz*64>min(1536*2**20,.35*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Retained full mass factor exceeds GPU component budget')
                self.mass=self._factor(cpu_mass,3*nrhs)
            self.mass_rhs=cp.empty((self.ns,3*nrhs),dtype=cp.float64,order='F');self.acceleration=cp.empty_like(self.mass_rhs)
            self.report=dict(backend='retained warp CSR + native electric + exact consistent-region mass',
                separated_electrical=separated_electrical,approximation=False,graph_supported=native,
                mass=getattr(self.mass,'report',dict(backend='retained full consistent mass LU')),
                electrical=getattr(self.electric,'report',dict(backend='retained full interior LU')),
                source_csr_kernel='unchanged traxis.gpu_sparse_pzt_core.KERNEL',time_integrator=None)
        except BaseException:self.close();raise

    def bind_stream(self,stream):
        super().bind_stream(stream)
        for c in self.children:c.bind_stream(stream)

    def multiply(self,index,x,y):
        rows,cols=self.shapes[index]
        self.csr(((rows+7)//8,),(256,),(*self.arrays[index],x,y,np.int32(rows),np.int32(cols)))

    def stiffness(self,x,y):
        self._validate(x,y)
        self.multiply(0,x,self.force);self.multiply(2,x,self.electric_rhs)
        if isinstance(self.electric,DeviceSeparatedDielectric):self.electric.apply(self.electric_rhs,self.eta)
        else:
            self.electric.rhs[:]=self.electric_rhs;self.eta[:]=self.electric.solve()
        self.multiply(1,self.eta,self.feedback)
        self.cp.add(self.force,self.feedback,out=y)
        self.cp.matmul(self.g[None,:],x,out=self.voltage);self.voltage/=self.cap
        self._launch('open_port',self.n*self.nrhs,(self.g,self.voltage,y,np.int32(self.n),np.int32(self.nrhs)))

    def apply(self,x,y):
        self._validate(x,y);self.stiffness(x,self.feedback)
        args=(np.int32(self.ns),np.int32(self.nrhs))
        self._launch('pack_cartesian',self.n*self.nrhs,(self.positions,self.feedback,self.mass_rhs,*args))
        if isinstance(self.mass,DeviceConsistentRegionMass):self.mass.apply(self.mass_rhs,self.acceleration)
        else:
            self.mass.rhs[:]=self.mass_rhs;self.acceleration[:]=self.mass.solve()
        self._launch('scatter_cartesian',self.n*self.nrhs,(self.positions,self.acceleration,y,*args))

    def close(self):
        for child in getattr(self,'children',[]):child.close()
        super().close()
