"""Separate FP64 two-pass, node-centered structured elasticity operator."""
import numpy as np
from scipy import sparse
from traxis.structured_elastic_research import StructuredElasticity

KERNEL=r'''
__device__ double read_u(const double* x,const int* mapping,long long i,int c,long long ns){
 int row=mapping[i];return row<0 ? 0. : x[(long long)c*ns+row];}
extern "C" __global__ void first(const double* x,const int* map,double* div,double* combo,
 const int* ptr,const int* col,const double* val,const double* boundary,
 int nx,int ny,int nz,long long ns,double lam,double mu){
 long long node=(long long)blockIdx.x*blockDim.x+threadIdx.x,total=(long long)nx*ny*nz;if(node>=total)return;
 int pos[3]={(int)(node/(ny*nz)),(int)((node/nz)%ny),(int)(node%nz)};
 int bases[3]={0,nx,nx+ny};long long stride[3]={(long long)ny*nz,nz,1};double d=0.,r=0.;
 for(int a=0;a<3;++a){int row=bases[a]+pos[a];double v=0.;
  for(int j=ptr[row];j<ptr[row+1];++j)v+=val[j]*read_u(x,map,node+((long long)col[j]-pos[a])*stride[a],a,ns);
  d+=v;r+=boundary[row]*read_u(x,map,node,a,ns);}
 div[node]=d;combo[node]=(lam+mu)*d-lam*r;
}
extern "C" __global__ void second(const double* x,const int* map,const double* div,const double* combo,double* out,
 const int* dp,const int* dc,const double* dv,const int* lp,const int* lc,const double* lv,
 const int* ep,const int* ec,const double* ev,const double* boundary,const double* mass,
 int nx,int ny,int nz,long long ns,double mu){
 long long node=(long long)blockIdx.x*blockDim.x+threadIdx.x,total=(long long)nx*ny*nz;if(node>=total)return;
 int mapped=map[node];if(mapped<0)return;
 int pos[3]={(int)(node/(ny*nz)),(int)((node/nz)%ny),(int)(node%nz)};
 int bases[3]={0,nx,nx+ny};long long stride[3]={(long long)ny*nz,nz,1};
 double weight=mass[pos[0]]*mass[nx+pos[1]]*mass[nx+ny+pos[2]];
 for(int c=0;c<3;++c){double value=0.;
  for(int a=0;a<3;++a){int row=bases[a]+pos[a];double s=0.;
   for(int j=lp[row];j<lp[row+1];++j)s+=lv[j]*read_u(x,map,node+((long long)lc[j]-pos[a])*stride[a],c,ns);
   value+=mu*s;}
  int row=bases[c]+pos[c];double e=0.,d=0.;
  for(int j=ep[row];j<ep[row+1];++j)e+=ev[j]*read_u(x,map,node+((long long)ec[j]-pos[c])*stride[c],c,ns);
  for(int j=dp[row];j<dp[row+1];++j)d+=dv[j]*combo[node+((long long)dc[j]-pos[c])*stride[c]];
  out[(long long)c*ns+mapped]+=weight*(value+e-d+mu*boundary[row]*div[node]);}
}
'''


class NodeElasticity:
    def __init__(self,layout,material,*,mapping=None,output_scalar_dofs=None):
        import cupy as cp
        self.cp=cp;cpu=StructuredElasticity(layout,material);self.shape=cpu.shape;self.n=cpu.n
        self.ns=self.n if output_scalar_dofs is None else int(output_scalar_dofs)
        mapping=np.arange(self.n,dtype=np.int32) if mapping is None else np.asarray(mapping)
        valid=mapping[mapping>=0]
        if mapping.shape!=(self.n,) or len(np.unique(valid))!=len(valid) or np.any(valid>=self.ns):raise ValueError('Injective parent mapping required')
        reserve=(2*self.n*8+mapping.size*4+3*self.ns*8)
        if reserve>.25*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Structured operator exceeds available GPU headroom')
        self.map=cp.asarray(mapping,dtype=cp.int32);self.div=cp.empty(self.n);self.combo=cp.empty(self.n)
        self.ops={}
        for name in ('D','L','E'):
            # Block diagonal row pointer; column indices stay axis-local.
            matrices=[line[name] for line in cpu.lines];starts=np.r_[0,np.cumsum([m.nnz for m in matrices])]
            ptr=np.r_[*[m.indptr[:-1]+s for m,s in zip(matrices,starts)],starts[-1]]
            self.ops[name]=(cp.asarray(ptr,dtype=cp.int32),cp.asarray(np.concatenate([m.indices for m in matrices]),dtype=cp.int32),
                cp.asarray(np.concatenate([m.data for m in matrices])))
        self.mass=cp.asarray(np.concatenate([line['mass'] for line in cpu.lines]));self.boundary=cp.asarray(np.concatenate([line['boundary'] for line in cpu.lines]))
        self.lam,self.mu=material.lame;self.module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
        self.first=self.module.get_function('first');self.second=self.module.get_function('second')
        self.report=dict(precision='float64',global_sparse_stiffness=False,atomic_scatter=False,
            scratch_bytes=self.div.nbytes+self.combo.nbytes,mapping_bytes=self.map.nbytes,
            line_coefficients_bytes=sum(x.nbytes for ops in self.ops.values() for x in ops)+self.mass.nbytes+self.boundary.nbytes,
            sbp_relative_errors=[line['sbp_relative_error'] for line in cpu.lines])
    def apply(self,x,out):
        if x.dtype!=np.dtype('float64') or out.dtype!=x.dtype or x.size!=3*self.ns or out.size!=x.size:raise ValueError('Matching FP64 structured buffers required')
        if not x.flags.c_contiguous or not out.flags.c_contiguous:raise ValueError('Contiguous buffers required')
        if max(x.data.ptr,out.data.ptr)<min(x.data.ptr+x.nbytes,out.data.ptr+out.nbytes):raise ValueError('Distinct input/output required')
        out.fill(0.);grid=((self.n+127)//128,);dims=tuple(np.int32(v) for v in self.shape)
        self.first(grid,(128,),(x,self.map,self.div,self.combo,*self.ops['D'],self.boundary,*dims,np.int64(self.ns),np.float64(self.lam),np.float64(self.mu)))
        self.second(grid,(128,),(x,self.map,self.div,self.combo,out,*self.ops['D'],*self.ops['L'],*self.ops['E'],self.boundary,self.mass,*dims,np.int64(self.ns),np.float64(self.mu)))
