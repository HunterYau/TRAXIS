"""Optional exact mass recovery layout. Original PCR/coefficient plans remain.

Transpose solved vertex tiles in shared memory before recovering physical
coordinates. The retained matrix, PCR arithmetic and integration are unchanged.
"""
import numpy as np
from .gpu_blocked_tensor_mass import BlockedTensorMassGPU

CODE=r'''
extern "C" __global__ void recover_tile(const double* f,const double* work,double* out,const double* left,const double* right,const double* odd,int n,int nv,int stride,int total,int count){
 __shared__ double tile[33][33];int lane=threadIdx.x,ty=threadIdx.y;
 int lines=total/n*count;
 for(int j=0;j<32;j+=8){int v=blockIdx.y*32+lane,l=blockIdx.x*32+ty+j;
  tile[lane][ty+j]=(v<nv&&l<lines)?work[(long long)l*nv+v]:0.;}
 __syncthreads();
 for(int j=0;j<32;j+=8){int v=blockIdx.y*32+ty+j,l=blockIdx.x*32+lane;
  if(v<nv&&l<lines){int outer=total/(n*stride);long long base=(long long)((l/stride)%outer)*n*stride+l%stride+(long long)(l/(stride*outer))*total;
   double a=tile[ty+j][lane];out[base+(long long)(2*v)*stride]=a;
   if(v<nv-1){double b=(ty+j<31)?tile[ty+j+1][lane]:work[(long long)l*nv+v+1];long long i=base+(long long)(2*v+1)*stride;out[i]=(f[i]-left[v]*a-right[v]*b)/odd[v];}}}}
extern "C" __global__ void dense_scaled(const double* M,const double* x,double* y,int n,int stride,int total,int count,double rho){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)total*count)return;
 int j=(t%total/stride)%n;long long base=t-(long long)j*stride;double sum=0.;
 for(int k=0;k<n;k++)sum+=M[j*n+k]*x[base+(long long)k*stride];y[t]=sum/rho;}
'''


class CoalescedTensorMassGPU(BlockedTensorMassGPU):
    def __init__(self,*args,coalesced=True,fused_density=True,**kwargs):
        super().__init__(*args,**kwargs);mod=self.cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'))
        self.recover_tile=mod.get_function('recover_tile');self.dense_scaled=mod.get_function('dense_scaled');self.coalesced=coalesced;self.fused_density=fused_density
        self.report.update(coalesced_recovery=coalesced,fused_density=fused_density,reference='BlockedTensorMassGPU',FP64=True)
    def apply(self,x,y):
        current=x
        for j,a in enumerate(self.axes):
            out=y if j==2 else self.buffers[j];n=a['n'];stride=a['stride']
            if 'inverse' in a:
                args=(a['inverse'],current,out,np.int32(n),np.int32(stride),np.int32(self.n),np.int32(self.nrhs))
                if j==2 and self.fused_density:self.dense_scaled(((self.n*self.nrhs+255)//256,),(256,),(*args,np.float64(self.ref.density)))
                else:self.dense(((self.n*self.nrhs+255)//256,),(256,),args)
            else:
                d=a['data'];nv=a['nv'];lines=a['lines'];v=a['work'][0]
                self.pack(((lines+31)//32,(nv+31)//32),(32,8),(current,v,d['left'],d['right'],d['odd'],np.int32(n),np.int32(nv),np.int32(stride),np.int32(self.n),np.int32(lines)))
                self.solve_line((lines,),(256,),(v,*a['blocked_coefficients'],d['diagonal'],np.int32(nv),np.int32(len(a['stages']))),shared_mem=nv*16)
                args=(current,v,out,d['left'],d['right'],d['odd'],np.int32(n),np.int32(nv),np.int32(stride),np.int32(self.n),np.int32(self.nrhs))
                if self.coalesced:self.recover_tile(((lines+31)//32,(nv+31)//32),(32,8),args)
                else:self.unpack(((self.n*self.nrhs+255)//256,),(256,),args)
            current=out
        if not (self.fused_density and 'inverse' in self.axes[2]):self.scaling(y,self.ref.density,y)
