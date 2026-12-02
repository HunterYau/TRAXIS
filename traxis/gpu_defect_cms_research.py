"""Persistent graph-compatible GPU adapters for small coupled CMS research.

Reuses unchanged native FP64 sparse solves and CSR kernels. Factors, analysis,
electrode condensation, allocations and stream binding occur outside capture.
The local dense block is bounded; no dense full-domain inverse is formed.
"""
import numpy as np
from scipy import sparse
from .gpu_defect_extruded_optimization import _Owner,DeviceConsistentRegionMass,DeviceSeparatedDielectric,DeviceDefectComponent


DENSE_KERNEL=r'''
extern "C" __global__ void dense_local(const double* a,const double* x,double* y,int n){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
 if(row>=n)return;double sum=0.;for(int j=lane;j<n;j+=32)sum+=a[row*n+j]*x[j];
 for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
 if(lane==0)y[row]=sum;
}
'''


class DeviceCoupledMass(DeviceConsistentRegionMass):
    def __init__(self,reference,*,native=True):
        self._initialize(1,native);self.n=reference.n;self.nr=len(reference.retained)
        cp=self.cp
        try:
            self.retained=cp.asarray(reference.retained,dtype=cp.int64);self.schur=self._factor(reference.factor,1);self.parts=[]
            for p in reference.parts:
                nx,nz=p.ids.shape
                boundary=sparse.coo_matrix((np.ones(len(p.boundary)),(np.arange(len(p.boundary)),p.boundary)),shape=(2*nx,self.nr)).tocsr()
                self.parts.append(dict(nx=nx,nz=nz,ids=cp.asarray(p.ids,dtype=cp.int64,order='C'),zi=cp.asarray(p.zi,order='C'),
                    w=cp.asarray(p.w,order='C'),boundary=self._csr(boundary),transpose=self._csr(boundary.T),factor=self._factor(p.factor,nz)))
            self.report=dict(reference.report,backend='persistent native FP64 coupled modal core',factor_bytes=sum(f.bytes() for f in self.factors))
        except BaseException:self.close();raise


class _CouponDevice(_Owner):
    def setup(self,n,matrices,native):
        from .gpu_sparse_pzt_core import KERNEL
        self._initialize(1,native);self.n=n;self.children=[];cp=self.cp
        self.arrays=[self._csr(a) for a in matrices];self.shapes=[a.shape for a in matrices]
        self.csr=cp.RawModule(code='#define BATCHES 1\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')
        self.force=cp.empty((n,1),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force)

    multiply=DeviceDefectComponent.multiply

    def bind_stream(self,stream):
        super().bind_stream(stream)
        for child in self.children:child.bind_stream(stream)

    def close(self):
        for child in getattr(self,'children',[]):child.close()
        super().close()


class DeviceDecoupledMass(_CouponDevice):
    def __init__(self,reference,*,native=True):
        from .gpu_defect_mass_leaf_research import DeviceLeafMass
        self.setup(reference.n,[],native);self.nh=reference.nh;cp=self.cp;self.masses=[]
        try:
            for columns,mass in zip(reference.columns,reference.parts):
                m=DeviceLeafMass(mass,1,native=native);self.children.append(m)
                self.masses.append((cp.asarray(columns,dtype=cp.int64),m,cp.empty((len(columns),1),dtype=cp.float64,order='F'),cp.empty((len(columns),1),dtype=cp.float64,order='F')))
            self.report=dict(reference.report,precision='FP64',graph_supported=native)
        except BaseException:self.close();raise

    def apply(self,x,y):
        self._validate(x,y)
        for columns,mass,b,out in self.masses:
            count=np.int32(mass.n)
            self._launch('pack_retained',mass.n,(columns,x,b,count,np.int32(self.n),np.int32(1)))
            mass.apply(b,out)
            self._launch('scatter_retained',mass.n,(columns,out,y,count,np.int32(self.n),np.int32(1)))
        self.cp.copyto(y[self.nh:],x[self.nh:])


class DeviceCMS(_CouponDevice):
    def __init__(self,reference,*,native=True):
        tick=reference.report['preprocessing_s']
        if reference.basis.open_k.nbytes>128*2**20:raise MemoryError('Local modal block exceeds bounded GPU research limit')
        hk=sparse.block_diag([reference.hk,sparse.csr_matrix((reference.basis.nr,reference.basis.nr))],format='csr')
        self.setup(reference.n,[hk,reference.j,reference.j.T],native);cp=self.cp
        try:
            self.local_k=cp.asarray(reference.basis.open_k,order='C');size=reference.j.shape[0];self.local_size=size
            self.dense=cp.RawKernel(DENSE_KERNEL,'dense_local',options=('--std=c++11','--fmad=false'))
            self.local_u=cp.empty((size,1),dtype=cp.float64,order='F');self.local_f=cp.empty_like(self.local_u)
            from .defect_coupled_cms_research import DecoupledCMSMass
            self.mass=(DeviceDecoupledMass(reference.mass,native=native) if isinstance(reference.mass,DecoupledCMSMass)
                else DeviceCoupledMass(reference.mass,native=native));self.children.append(self.mass)
            self.report=dict(approximation=True,local_dense_bytes=self.local_k.nbytes,coupled_mass=True,graph_supported=native,
                cpu_preprocessing_s=tick,full_spatial_dense_inverse=False)
        except BaseException:self.close();raise

    def stiffness(self,x,y):
        self._validate(x,y);self.multiply(0,x,self.force);self.multiply(1,x,self.local_u)
        self.dense(((self.local_size+7)//8,),(256,),(self.local_k,self.local_u,self.local_f,np.int32(self.local_size)))
        self.multiply(2,self.local_f,self.feedback);self.cp.add(self.force,self.feedback,out=y)

    def apply(self,x,y):
        self._validate(x,y);self.stiffness(x,self.force);self.mass.apply(self.force,y)


class DeviceExactCoupon(_CouponDevice):
    """Preserved leaf mass + separated dielectric + sparse stiffness reference."""
    def __init__(self,reference,*,native=True):
        from .gpu_defect_mass_leaf_research import DeviceLeafMass
        self.setup(reference.n,[reference.k,reference.bi,reference.bi.T],native);cp=self.cp
        try:
            self.g=cp.asarray(reference.g);self.cap=reference.cap;self.voltage=cp.empty((1,1),dtype=cp.float64,order='F')
            self.electric_rhs=cp.empty((reference.bi.shape[1],1),dtype=cp.float64,order='F');self.eta=cp.empty_like(self.electric_rhs)
            self.electric=DeviceSeparatedDielectric(reference.electrical,1,native=native);self.children.append(self.electric)
            self.masses=[]
            for columns,mass in zip(reference.columns,reference.mass):
                m=DeviceLeafMass(mass,1,native=native);self.children.append(m)
                self.masses.append((cp.asarray(columns,dtype=cp.int64),m,cp.empty((len(columns),1),dtype=cp.float64,order='F'),cp.empty((len(columns),1),dtype=cp.float64,order='F')))
            self.report=dict(reference.report,graph_supported=native,precision='FP64')
        except BaseException:self.close();raise

    stiffness=DeviceDefectComponent.stiffness

    def apply(self,x,y):
        self._validate(x,y);self.stiffness(x,self.feedback)
        for columns,mass,b,out in self.masses:
            count=np.int32(mass.n)
            self._launch('pack_retained',mass.n,(columns,self.feedback,b,count,np.int32(self.n),np.int32(1)))
            mass.apply(b,out)
            self._launch('scatter_retained',mass.n,(columns,out,y,count,np.int32(self.n),np.int32(1)))
