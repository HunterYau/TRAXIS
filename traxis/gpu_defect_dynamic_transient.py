"""FP64 causal PZT state realization with persistent sparse host/mass actions."""
import numpy as np
from scipy import sparse
from .gpu_defect_cms_research import _CouponDevice,DeviceDecoupledMass
from .grouped_component_mass_research import attach_grouped_cms_mass


CODE=r'''
extern "C" __global__ void rect(const double* a,const double* x,double* y,int rows,int cols){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
 if(row>=rows)return;double value=0.;for(int j=lane;j<cols;j+=32)value+=a[row*cols+j]*x[j];
 for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffff,value,d);if(lane==0)y[row]=value;
}
extern "C" __global__ void modal_add(const double* cross,const double* lam,const double* x,double* y,int nh,int nr){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<nr)y[nh+j]=cross[j]+lam[j]*x[nh+j];
}
extern "C" __global__ void subcycle(const double* wm,const double* lam,const double* u,const double* old,
 const double* drive,const double* samples,double* weighted,double* out,int nh,int nr,int p,double h2){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nr)return;
 double q0=2*u[nh+i],q1=q0+h2*(-wm[i]+drive[i]*samples[0]-lam[i]*u[nh+i]),sum=p*u[nh+i];
 for(int j=1;j<p;++j){sum+=(p-j)*q1;double q2=2*q1-q0+h2*(-2*wm[i]+drive[i]*samples[j]-lam[i]*q1);q0=q1;q1=q2;}
 weighted[i]=sum;out[nh+i]=q1-old[nh+i];
}
extern "C" __global__ void weighted_force(const double* a,const double* b,double* out,int n,double h2,double H2){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=H2*a[i]+h2*b[i];
}
extern "C" __global__ void host_update(const double* u,const double* old,const double* delta,double* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=2*u[i]-old[i]-delta[i];
}
extern "C" __global__ void host_driven(const double* u,const double* old,const double* delta,const double* drive,
 const double* sample,double* out,int n,double H2){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=2*u[i]-old[i]-delta[i]+H2*drive[i]*sample[0];
}
'''


class DeviceCausalCondensed(_CouponDevice):
    def __init__(self,reference,*,native=True):
        p=reference.port;nh=reference.host_dofs
        hk=sparse.block_diag([reference.hk,sparse.csr_matrix((p.nr,p.nr))],format='csr')
        contact=sparse.hstack([reference.contact,sparse.csr_matrix((p.nb,p.nr))],format='csr')
        self.setup(reference.n,[hk,contact,contact.T],native);self.nh=nh;self.p=p
        cp=self.cp
        try:
            self.kbb=cp.asarray(p.kbb,order='C');self.c=cp.asarray(p.c,order='C');self.ct=cp.asarray(p.c.T,order='C');self.lam=cp.asarray(p.lam)
            self.ub=cp.empty((p.nb,1),dtype=cp.float64,order='F');self.fb=cp.empty_like(self.ub);self.cross=cp.empty_like(self.ub)
            self.modal=cp.empty((p.nr,1),dtype=cp.float64,order='F')
            module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'))
            self.rect=module.get_function('rect');self.add=module.get_function('modal_add')
            self.subcycle=module.get_function('subcycle');self.weighted=module.get_function('weighted_force');self.finish=module.get_function('host_update')
            self.finish_driven=module.get_function('host_driven')
            self.accumulated=cp.empty_like(self.modal);self.delta=cp.empty_like(self.force)
            self.mass=DeviceDecoupledMass(reference.mass,native=native);self.children.append(self.mass)
            attach_grouped_cms_mass(self,reference.mass)
            self.report=dict(reference.report,causal_dynamic_condensation=True,local_eigenvalues_on_gpu=True,
                dense_interior_stiffness_removed=True,graph_supported=native,history_truncated=False,
                actual_device_local_bytes=sum(a.nbytes for a in (self.kbb,self.c,self.ct,self.lam)))
        except BaseException:self.close();raise

    def product(self,a,x,y,rows,cols):
        self.rect(((rows+7)//8,),(256,),(a,x,y,np.int32(rows),np.int32(cols)))

    def stiffness(self,x,y):
        self._validate(x,y);p=self.p
        self.multiply(0,x,self.force);self.multiply(1,x,self.ub)
        self.product(self.kbb,self.ub,self.fb,p.nb,p.nb)
        self.product(self.c,x[self.nh:],self.cross,p.nb,p.nr)
        self.cp.add(self.fb,self.cross,out=self.fb);self.multiply(2,self.fb,self.feedback)
        self.cp.add(self.force,self.feedback,out=y)
        self.product(self.ct,self.ub,self.modal,p.nr,p.nb)
        self.add(((p.nr+255)//256,),(256,),(self.modal,self.lam,x,y,np.int32(self.nh),np.int32(p.nr)))

    def apply(self,x,y):
        self._validate(x,y);self.stiffness(x,self.force);self.mass.apply(self.force,y)

    def apply_local_modal(self,x,y):
        """Exact A P with modal-only input: skip the known zero host action.

        This retains the selected-region advantage of the earlier LTS path;
        a generic full-operator-on-zero-host baseline would waste work.
        """
        self._validate(x,y);p=self.p
        self.product(self.c,x[self.nh:],self.fb,p.nb,p.nr);self.multiply(2,self.fb,self.feedback)
        self.mass.host_mass.apply(self.feedback[:self.nh],y[:self.nh])
        self.cp.multiply(self.lam[:,None],x[self.nh:],out=y[self.nh:])

    def fused_lf2(self,previous,current,out,H,ratio,drive_modal,symmetric_source_samples,drive_host=None):
        """True temporal blocking of modal auxiliary substeps in registers.

        Source samples are f(t) then f(t+j*h)+f(t-j*h), j=1..p-1.
        No future coarse/interface displacement is guessed. The exact host
        reaction is accumulated analytically, then one consistent mass solve
        is performed. This is the original LF2 polynomial, not a new scheme.
        """
        self._validate(current,out);self._validate(previous,out)
        if type(ratio) is not int or not 1<=ratio<=16 or not np.isfinite(H) or H<=0:raise ValueError('Existing LF2 step/ratio limits')
        if drive_modal.shape!=(self.p.nr,1) or symmetric_source_samples.shape!=(ratio,):raise ValueError('Matching fine-source samples required')
        if drive_host is not None and (ratio!=1 or drive_host.shape!=(self.nh,1)):raise ValueError('General host forcing is enabled only for the original global LF2 step')
        p=self.p;nh=self.nh;h=H/ratio
        self.multiply(0,current,self.force);self.multiply(1,current,self.ub)
        self.product(self.kbb,self.ub,self.fb,p.nb,p.nb);self.multiply(2,self.fb,self.feedback)
        self.cp.add(self.force,self.feedback,out=self.force)
        self.product(self.ct,self.ub,self.modal,p.nr,p.nb)
        self.subcycle(((p.nr+255)//256,),(256,),(self.modal,self.lam,current,previous,drive_modal,symmetric_source_samples,self.accumulated,out,
            np.int32(nh),np.int32(p.nr),np.int32(ratio),np.float64(h*h)))
        self.product(self.c,self.accumulated,self.fb,p.nb,p.nr);self.multiply(2,self.fb,self.feedback)
        self.weighted(((nh+255)//256,),(256,),(self.force,self.feedback,self.delta,np.int32(nh),np.float64(h*h),np.float64(H*H)))
        self.mass.host_mass.apply(self.delta[:nh],self.force[:nh])
        if drive_host is None:self.finish(((nh+255)//256,),(256,),(current,previous,self.force,out,np.int32(nh)))
        else:self.finish_driven(((nh+255)//256,),(256,),(current,previous,self.force,drive_host,symmetric_source_samples,out,np.int32(nh),np.float64(H*H)))
