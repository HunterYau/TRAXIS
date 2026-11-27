"""Exact affine-thickness mass condensation with one batched sparse GPU solve."""
import numpy as np
from traxis.spectral_mass_research import CondensedMass
from traxis.gpu_local_aluminum_batched import combine_factors
from traxis.gpu_spectral_matrixfree import csr_arrays

KERNEL=r'''
extern "C" __global__ void boundary_pack(const long long* ids,const double* x,double* rhs,int n,int rows,int offset){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*n)rhs[(t%3)*rows+offset+t/3]=x[ids[t]];}
extern "C" __global__ void boundary_scatter(const long long* ids,const double* rhs,double* x,int n,int rows,int offset){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*n)x[ids[t]]=rhs[(t%3)*rows+offset+t/3];}
extern "C" __global__ void host_pack(const int* ptr,const int* col,const double* w,const long long* host,
 const long long* free,const double* k,const double* x,double* rhs,int nh,int nz,int rows,int offset){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nh){int h=t/3,c=t%3;double sum=0.;
 for(int j=ptr[h];j<ptr[h+1];++j){double s=0.;int i=col[j];for(int z=0;z<nz;++z)s+=k[z]*x[free[(i*nz+z)*3+c]];sum+=w[j]*s;}
 rhs[c*rows+offset+h]=x[host[t]]-sum;}}
extern "C" __global__ void free_pack(const long long* ids,const double* x,double* rhs,int nxy,int nz,int rows,int offset){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nxy*nz){int i=t/(3*nz),c=t%3,z=(t/3)%nz;rhs[(3*z+c)*rows+offset+i]=x[ids[t]];}}
extern "C" __global__ void free_scatter(const int* ptr,const int* col,const double* w,const long long* ids,
 const double* zi,const double* k,const double* rhs,double* x,int nxy,int nz,int rows,int hs,int as){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nxy*nz){int i=t/(3*nz),c=t%3,z=(t/3)%nz;double a=0.,h=0.;
 for(int j=0;j<nz;++j)a+=zi[z*nz+j]*rhs[(3*j+c)*rows+as+i];
 for(int j=ptr[i];j<ptr[i+1];++j)h+=w[j]*rhs[c*rows+hs+col[j]];x[ids[t]]=a-k[z]*h;}}
extern "C" __global__ void divide_mass(double* x,const double* d,long long n){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t<n)x[t]/=d[t];}
'''

class CondensedBatchedMass:
    def __init__(self,system,mesh,attachments):
        import cupy as cp
        from traxis.gpu_cached_lu import CachedLU
        from traxis.gpu_native_cusparse import NativeCachedLU,NativeLibrary
        self.cp=cp;self.diagonal=system.stiffness.storage.diagonal
        factors=[];self.boundaries=[];self.bodies=[];offset=0
        for b in mesh.mass_blocks:
            q=len(b.ids);ids=cp.asarray(np.column_stack([b.ids+c*mesh.n for c in range(3)]).ravel(),dtype=cp.int64)
            self.boundaries.append((ids,q,offset));factors.append(b.factor);offset+=q
        host=np.tile(mesh.diagonal,3);max_free=1
        support=[]
        for a in attachments:
            mass=CondensedMass(a,host);nxy,nz=mass.free.shape;max_free=max(max_free,nz)
            hs=offset;factors.append(mass.S_lu);offset+=mass.S.shape[0]
            az=offset;factors.append(mass.A_lu);offset+=mass.A.shape[0]
            self.bodies.append(dict(P=csr_arrays(mass.P),PT=csr_arrays(mass.P.T),nh=a.nh,nxy=nxy,nz=nz,hs=hs,az=az,
                host=cp.asarray(a.indices[a.positions[:a.nh]].ravel(),dtype=cp.int64),
                free=cp.asarray(a.indices[a.positions[a.nh+mass.free.ravel()]].ravel(),dtype=cp.int64),
                zi=cp.asarray(mass.Zinv,order='C'),k=cp.asarray(mass.k)))
            support.append(a.indices)
        support=np.r_[*[np.concatenate([b.ids+c*mesh.n for c in range(3)]) for b in mesh.mass_blocks],*support]
        if len(np.unique(support))!=len(support):raise ValueError('Mass supports overlap')
        reserve=4*sum(f.L.data.nbytes+f.U.data.nbytes for f in factors)+offset*(3*max_free)*8*8
        if reserve>.4*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Insufficient GPU headroom for condensed exact factors')
        self.rows=offset;self.rhs_count=3*max_free;combined=combine_factors(factors)
        self.factor=NativeCachedLU(CachedLU(combined,self.rhs_count),NativeLibrary())
        module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
        self.ops={name:module.get_function(name) for name in ['boundary_pack','boundary_scatter','host_pack','free_pack','free_scatter','divide_mass']}
        self.report=dict(scalar_rows=self.rows,rhs_columns=self.rhs_count,lower_nnz=combined.L.nnz,upper_nnz=combined.U.nnz,
            factor_bytes=self.factor.bytes(),approximation=False,thickness_condensation='verified consistent Kronecker mass',dense_spatial_inverse=False)
        self.report['extra_gpu_bytes']=self.factor.bytes()+sum(i.nbytes for i,q,o in self.boundaries)+sum(
            a.nbytes for b in self.bodies for a in (*b['P'],*b['PT'],b['host'],b['free'],b['zi'],b['k']))
    def launch(self,name,n,args):self.ops[name](((n+255)//256,),(256,),args)
    def apply(self,x):
        rhs=self.factor.rhs;rows=np.int32(self.rows)
        for ids,q,offset in self.boundaries:
            self.launch('boundary_pack',3*q,(ids,x,rhs,np.int32(q),rows,np.int32(offset)))
        for b in self.bodies:
            nh,nxy,nz=map(np.int32,(b['nh'],b['nxy'],b['nz']))
            self.launch('host_pack',3*int(nh),(*b['PT'],b['host'],b['free'],b['k'],x,rhs,nh,nz,rows,np.int32(b['hs'])))
            self.launch('free_pack',3*int(nxy)*int(nz),(b['free'],x,rhs,nxy,nz,rows,np.int32(b['az'])))
        self.launch('divide_mass',len(x),(x,self.diagonal,np.int64(len(x))))
        answer=self.factor.solve()
        for ids,q,offset in self.boundaries:
            self.launch('boundary_scatter',3*q,(ids,answer,x,np.int32(q),rows,np.int32(offset)))
        for b in self.bodies:
            nh,nxy,nz=map(np.int32,(b['nh'],b['nxy'],b['nz']))
            self.launch('boundary_scatter',3*int(nh),(b['host'],answer,x,nh,rows,np.int32(b['hs'])))
            self.launch('free_scatter',3*int(nxy)*int(nz),(*b['P'],b['free'],b['zi'],b['k'],answer,x,nxy,nz,rows,np.int32(b['hs']),np.int32(b['az'])))
