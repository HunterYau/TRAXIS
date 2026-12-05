"""Exact FP64 line-PCR with iterations blocked in shared memory.

Reuses all original tensor/line coefficients. This blocks linear-solver
iterations, NOT multiple physical time steps. Original implementation retained.
"""
import numpy as np
from .gpu_defect_capacitance_mass import TensorMassGPU

CODE=r'''
extern "C" __global__ void pack_condense(const double* x,double* work,const double* left,const double* right,const double* odd,int n,int nv,int stride,int total,int lines){
 __shared__ double tile[32][33];int lane=threadIdx.x,vy=threadIdx.y;
 for(int j=0;j<32;j+=8){int v=blockIdx.y*32+vy+j,l=blockIdx.x*32+lane;double value=0.;
  if(v<nv&&l<lines){int outer=total/(n*stride);long long base=(long long)((l/stride)%outer)*n*stride+l%stride+(long long)(l/(stride*outer))*total;value=x[base+(long long)(2*v)*stride];if(v>0)value-=right[v-1]*x[base+(long long)(2*v-1)*stride]/odd[v-1];if(v<nv-1)value-=left[v]*x[base+(long long)(2*v+1)*stride]/odd[v];}tile[vy+j][lane]=value;}
 __syncthreads();
 for(int j=0;j<32;j+=8){int v=blockIdx.y*32+lane,l=blockIdx.x*32+vy+j;if(v<nv&&l<lines)work[(long long)l*nv+v]=tile[lane][vy+j];}}
extern "C" __global__ void line_pcr(double* work,const double* a,const double* b,const double* diagonal,int nv,int stages){
 extern __shared__ double data[];double* x=data;double* y=data+nv;int line=blockIdx.x;
 for(int v=threadIdx.x;v<nv;v+=blockDim.x)x[v]=work[(long long)line*nv+v];__syncthreads();
 for(int k=0;k<stages;k++){int jump=1<<k;for(int v=threadIdx.x;v<nv;v+=blockDim.x){double q=x[v];if(v>=jump)q+=a[k*nv+v]*x[v-jump];if(v+jump<nv)q+=b[k*nv+v]*x[v+jump];y[v]=q;}__syncthreads();double* tmp=x;x=y;y=tmp;}
 for(int v=threadIdx.x;v<nv;v+=blockDim.x)work[(long long)line*nv+v]=x[v]/diagonal[v];}
extern "C" __global__ void recover(const double* f,const double* v,double* out,const double* left,const double* right,const double* odd,int n,int nv,int stride,int total,int count){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)total*count)return;int j=(t%total/stride)%n,outer=total/(n*stride);int line=((t%total)/(n*stride))*stride+t%stride+(t/total)*outer*stride;
 if(j%2==0)out[t]=v[(long long)line*nv+j/2];else{int q=j/2;out[t]=(f[t]-left[q]*v[(long long)line*nv+q]-right[q]*v[(long long)line*nv+q+1])/odd[q];}}
'''

class BlockedTensorMassGPU(TensorMassGPU):
    def __init__(self,reference,nrhs,*,small_axis=17):
        super().__init__(reference,nrhs,small_axis=small_axis);cp=self.cp;mod=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.pack=mod.get_function('pack_condense');self.solve_line=mod.get_function('line_pcr');self.unpack=mod.get_function('recover')
        for a in self.axes:
            if 'inverse' in a:continue
            if a['nv']>512:raise ValueError('Explicit shared-line NV<=512 qualification; select retained tensor for other grids')
            a['blocked_coefficients']=(cp.stack([v for _,v,_ in a['stages']]),cp.stack([v for _,_,v in a['stages']]))
            a['work']=a['work'][:1]  # global ping-pong scratch no longer needed
        # stack() enqueues device work on the construction stream. Plans may
        # subsequently execute on a different NONBLOCKING graph stream.
        # Finish immutable coefficient preparation before exposing the owner.
        cp.cuda.get_current_stream().synchronize()
        self.report.update(shared_memory_PCR=True,physical_time_blocking=False,global_PCR_passes_removed=sum(max(0,len(a.get('stages',[]))-1) for a in self.axes))
    def apply(self,x,y):
        current=x
        for j,a in enumerate(self.axes):
            out=y if j==2 else self.buffers[j];n=a['n'];stride=a['stride']
            if 'inverse' in a:self.dense(((self.n*self.nrhs+255)//256,),(256,),(a['inverse'],current,out,np.int32(n),np.int32(stride),np.int32(self.n),np.int32(self.nrhs)))
            else:
                d=a['data'];nv=a['nv'];lines=a['lines'];v=a['work'][0]
                self.pack(((lines+31)//32,(nv+31)//32),(32,8),(current,v,d['left'],d['right'],d['odd'],np.int32(n),np.int32(nv),np.int32(stride),np.int32(self.n),np.int32(lines)))
                self.solve_line((lines,),(256,),(v,*a['blocked_coefficients'],d['diagonal'],np.int32(nv),np.int32(len(a['stages']))),shared_mem=nv*16)
                self.unpack(((self.n*self.nrhs+255)//256,),(256,),(current,v,out,d['left'],d['right'],d['odd'],np.int32(n),np.int32(nv),np.int32(stride),np.int32(self.n),np.int32(self.nrhs)))
            current=out
        self.scaling(y,self.ref.density,y)
    def bytes(self):return super().bytes()+sum(x.nbytes for a in self.axes for x in a.get('blocked_coefficients',()))
