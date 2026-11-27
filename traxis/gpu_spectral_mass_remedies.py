"""Separate component mass experiments: exact thickness, diagonal/polynomial XY.

Not connected to a production runner or an LTS executor. Pure FP64 inverse
actions retain exact host Schur factors and the original interface mapping.
"""
import numpy as np
from scipy import sparse
from traxis.spectral_mass_research import CondensedMass
from traxis.spectral_mass_remedies import proxy_attachment,xy_spectral_bounds,chebyshev_plan
from traxis.gpu_local_aluminum_batched import combine_factors
from traxis.gpu_condensed_spectral_mass import KERNEL as PACK_KERNEL
from traxis.gpu_condensed_spectral_mass import CondensedBatchedMass
from traxis.gpu_spectral_matrixfree import csr_arrays

KERNEL=r'''
extern "C" __global__ void free_weighted(const long long* ids,const double* k,const double* x,double* out,int nxy,int nz){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nxy){int i=t/3,c=t%3;double sum=0.;
 for(int z=0;z<nz;++z)sum+=k[z]*x[ids[(i*nz+z)*3+c]];out[t]=sum;}}
extern "C" __global__ void host_pack_warp(const int* ptr,const int* col,const double* val,const long long* ids,
 const double* weighted,const double* x,double* rhs,int nh,int rows,int offset){
 int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(warp>=3*nh)return;
 int h=warp/3,c=warp%3;double sum=0.;for(int j=ptr[h]+lane;j<ptr[h+1];j+=32)sum+=val[j]*weighted[3*col[j]+c];
 for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
 if(lane==0)rhs[c*rows+offset+h]=x[ids[warp]]-sum;}
extern "C" __global__ void initialize(const double* rhs,const double* scale,double* prev,double* older,double* acc,int n,int cols,double coefficient){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*cols){prev[t]=rhs[t]*scale[t%n];older[t]=0.;acc[t]=coefficient*prev[t];}}
extern "C" __global__ void step(const int* ptr,const int* col,const double* val,const double* scale,
 const double* prev,const double* older,double* out,double* acc,int n,int cols,double center,double width,double coefficient,int first){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*cols){int i=t%n,offset=t-i;double h=0.;
 for(int j=ptr[i];j<ptr[i+1];++j)h+=val[j]*scale[col[j]]*prev[offset+col[j]];
 double v=(h*scale[i]-center*prev[t])/width;if(!first)v=2.*v-older[t];out[t]=v;acc[t]+=coefficient*v;}}
extern "C" __global__ void finalize(const double* acc,const double* scale,double* out,int n,int cols){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*cols)out[t]=acc[t]*scale[t%n];}
extern "C" __global__ void diagonal_solve(const double* rhs,const double* diagonal,double* out,int n,int cols){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*cols)out[t]=rhs[t]/diagonal[t%n];}
extern "C" __global__ void free_scatter(const int* ptr,const int* col,const double* w,const long long* ids,
 const double* zi,const double* k,const double* host,const double* xy,double* x,int nxy,int nz,int rows,int hs){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<3*nxy*nz){int i=t/(3*nz),c=t%3,z=(t/3)%nz;double a=0.,h=0.;
 for(int j=0;j<nz;++j)a+=zi[z*nz+j]*xy[(3*j+c)*nxy+i];
 for(int j=ptr[i];j<ptr[i+1];++j)h+=w[j]*host[c*rows+hs+col[j]];x[ids[t]]=a-k[z]*h;}}
'''


class PolynomialXYInverse:
    def __init__(self,matrix,preconditioner,columns,bounds,tolerance):
        import cupy as cp
        if matrix.dtype!=np.dtype('float64') or np.asarray(preconditioner).dtype!=np.dtype('float64'):
            raise TypeError('FP64 mass and preconditioner required')
        if not np.all(np.isfinite(preconditioner)) or np.any(preconditioner<=0):raise ValueError('Positive finite diagonal required')
        if type(columns) is not int or columns<1:raise ValueError('Positive fixed RHS count required')
        self.cp=cp;self.n=matrix.shape[0];self.columns=columns;self.csr=csr_arrays(matrix)
        self.diagonal=cp.asarray(preconditioner);self.scale=1/cp.sqrt(self.diagonal)
        self.rhs=cp.zeros((self.n,columns),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs)
        self.is_diagonal=(matrix-sparse.diags(matrix.diagonal())).nnz==0
        self.module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
        self.ops={name:self.module.get_function(name) for name in ('initialize','step','finalize','diagonal_solve','free_scatter','free_weighted','host_pack_warp')}
        self.plan=None
        if not self.is_diagonal:
            self.plan=chebyshev_plan(*bounds,tolerance=tolerance)
            self.prev=cp.empty_like(self.rhs);self.older=cp.empty_like(self.rhs);self.work=cp.empty_like(self.rhs);self.acc=cp.empty_like(self.rhs)
        self.report=dict(rows=self.n,rhs_columns=columns,diagonal=self.is_diagonal,
            degree=0 if self.plan is None else self.plan.degree,
            inverse_residual_bound=0. if self.plan is None else self.plan.inverse_residual_bound,
            spectral_interval=bounds,tolerance=tolerance)
    def launch(self,name,args):self.ops[name](((self.n*self.columns+255)//256,),(256,),args)
    def solve(self):
        n,cols=map(np.int32,(self.n,self.columns))
        if self.is_diagonal:
            self.launch('diagonal_solve',(self.rhs,self.diagonal,self.result,n,cols));return self.result
        plan=self.plan;prev,older,work=self.prev,self.older,self.work
        self.launch('initialize',(self.rhs,self.scale,prev,older,self.acc,n,cols,np.float64(plan.coefficients[0])))
        for degree in range(1,plan.degree+1):
            self.launch('step',(*self.csr,self.scale,prev,older,work,self.acc,n,cols,np.float64(plan.center),
                np.float64(plan.halfwidth),np.float64(plan.coefficients[degree]),np.int32(degree==1)))
            prev,older,work=work,prev,older
        self.launch('finalize',(self.acc,self.scale,self.result,n,cols));return self.result
    def bytes(self):
        arrays=[*self.csr,self.diagonal,self.scale,self.rhs,self.result]
        if not self.is_diagonal:arrays.extend([self.prev,self.older,self.work,self.acc])
        return sum(a.nbytes for a in arrays)


class DirectionalMassInverse:
    """Pure mass action. Reference mass/physics/integration objects untouched."""
    def __init__(self,system,mesh,attachments,choice,*,tolerance=1e-13):
        import cupy as cp
        from traxis.gpu_cached_lu import CachedLU
        from traxis.gpu_native_cusparse import NativeCachedLU,NativeLibrary
        self.cp=cp;self.diagonal=system.stiffness.storage.diagonal;self.boundaries=[];self.bodies=[]
        # Scope is deliberately explicit: a common component, Q2, same layer
        # topology, disjoint ties. Do not silently generalize these assumptions.
        if not attachments or any(a.data is not attachments[0].data for a in attachments):raise ValueError('One shared component required')
        if len(set(a.nf for a in attachments))!=1:raise ValueError('Matching free-plane topology required')
        factors=[];offset=0;host=np.tile(mesh.diagonal,3)
        cpu=[CondensedMass(proxy_attachment(a,choice),host) for a in attachments]
        nxy,nz=cpu[0].free.shape;fraction=choice.consistent_fraction
        bounds=xy_spectral_bounds(attachments[0].data,fraction)
        preconditioner=choice.gll_xy_diagonal
        reserve=64*2**20+4*sum(m.S_lu.L.data.nbytes+m.S_lu.U.data.nbytes for m in cpu)+nxy*3*nz*len(cpu)*8*8
        if reserve>.4*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Insufficient component GPU headroom')
        self.xy=PolynomialXYInverse(choice.xy_mass,preconditioner,3*nz*len(cpu),bounds,tolerance)
        for b in mesh.mass_blocks:
            q=len(b.ids);ids=cp.asarray(np.column_stack([b.ids+c*mesh.n for c in range(3)]).ravel(),dtype=cp.int64)
            self.boundaries.append((ids,q,offset));factors.append(b.factor);offset+=q
        supports=[]
        for i,(a,m) in enumerate(zip(attachments,cpu)):
            hs=offset;factors.append(m.S_lu);offset+=m.S.shape[0];supports.append(a.indices)
            self.bodies.append(dict(P=csr_arrays(m.P),PT=csr_arrays(m.P.T),nh=a.nh,hs=hs,
                host=cp.asarray(a.indices[a.positions[:a.nh]].ravel(),dtype=cp.int64),
                free=cp.asarray(a.indices[a.positions[a.nh+m.free.ravel()]].ravel(),dtype=cp.int64),
                zi=cp.asarray(m.Zinv,order='C'),k=cp.asarray(m.k),rhs=self.xy.rhs[:,i*3*nz:(i+1)*3*nz],
                answer=self.xy.result[:,i*3*nz:(i+1)*3*nz],weighted=cp.empty(nxy*3,dtype=cp.float64)))
        support=np.r_[*[np.concatenate([b.ids+c*mesh.n for c in range(3)]) for b in mesh.mass_blocks],*supports]
        if len(np.unique(support))!=len(support):raise ValueError('Mass supports overlap')
        self.rows=offset;self.nxy=nxy;self.nz=nz;combined=combine_factors(factors)
        self.factor=NativeCachedLU(CachedLU(combined,3),NativeLibrary())
        module=cp.RawModule(code=PACK_KERNEL,options=('--std=c++11','--fmad=false'))
        self.ops={name:module.get_function(name) for name in ('boundary_pack','boundary_scatter','host_pack','free_pack','divide_mass')}
        self.report=dict(variant=choice.name,xy=self.xy.report,mass_quadrature_approximation=choice.approximate,
            host_schur='exact sparse LU',thickness='unchanged chosen small matrix',factor_bytes=self.factor.bytes(),
            xy_bytes=self.xy.bytes(),physical_consistent_mass_retained=not choice.approximate,no_production_integration=True)
    def launch(self,name,n,args):self.ops[name](((n+255)//256,),(256,),args)
    def apply(self,x):
        rhs=self.factor.rhs;rows=np.int32(self.rows);nxy=np.int32(self.nxy);nz=np.int32(self.nz)
        for ids,q,offset in self.boundaries:
            self.launch('boundary_pack',3*q,(ids,x,rhs,np.int32(q),rows,np.int32(offset)))
        for b in self.bodies:
            nh=np.int32(b['nh'])
            self.xy.ops['free_weighted'](((self.nxy*3+255)//256,),(256,),(b['free'],b['k'],x,b['weighted'],nxy,nz))
            self.xy.ops['host_pack_warp'](((3*b['nh']+7)//8,),(256,),(*b['PT'],b['host'],b['weighted'],x,rhs,nh,rows,np.int32(b['hs'])))
            self.launch('free_pack',3*self.nxy*self.nz,(b['free'],x,b['rhs'],nxy,nz,nxy,np.int32(0)))
        self.launch('divide_mass',len(x),(x,self.diagonal,np.int64(len(x))))
        answer=self.factor.solve();self.xy.solve()
        for ids,q,offset in self.boundaries:
            self.launch('boundary_scatter',3*q,(ids,answer,x,np.int32(q),rows,np.int32(offset)))
        for b in self.bodies:
            self.launch('boundary_scatter',3*b['nh'],(b['host'],answer,x,np.int32(b['nh']),rows,np.int32(b['hs'])))
            n=3*self.nxy*self.nz
            self.xy.ops['free_scatter'](((n+255)//256,),(256,),(*b['P'],b['free'],b['zi'],b['k'],answer,b['answer'],x,nxy,nz,rows,np.int32(b['hs'])))


class WarpCondensedMass(CondensedBatchedMass):
    """Same consistent LU fallback, separate faster equivalent RHS reduction."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);cp=self.cp
        module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
        self.weighted_kernel=module.get_function('free_weighted');self.warp_kernel=module.get_function('host_pack_warp')
        for b in self.bodies:b['weighted']=cp.empty(3*b['nxy'],dtype=cp.float64)
        self.report=dict(self.report,interface_rhs='separate free-plane contraction and warp-cooperative transpose projection')
        self.report['extra_gpu_bytes']+=sum(b['weighted'].nbytes for b in self.bodies)
    def apply(self,x):
        rhs=self.factor.rhs;rows=np.int32(self.rows)
        for ids,q,offset in self.boundaries:
            self.launch('boundary_pack',3*q,(ids,x,rhs,np.int32(q),rows,np.int32(offset)))
        for b in self.bodies:
            nh,nxy,nz=map(np.int32,(b['nh'],b['nxy'],b['nz']))
            self.weighted_kernel(((3*b['nxy']+255)//256,),(256,),(b['free'],b['k'],x,b['weighted'],nxy,nz))
            self.warp_kernel(((3*b['nh']+7)//8,),(256,),(*b['PT'],b['host'],b['weighted'],x,rhs,nh,rows,np.int32(b['hs'])))
            self.launch('free_pack',3*b['nxy']*b['nz'],(b['free'],x,rhs,nxy,nz,rows,np.int32(b['az'])))
        self.launch('divide_mass',len(x),(x,self.diagonal,np.int64(len(x))))
        answer=self.factor.solve()
        for ids,q,offset in self.boundaries:
            self.launch('boundary_scatter',3*q,(ids,answer,x,np.int32(q),rows,np.int32(offset)))
        for b in self.bodies:
            nh,nxy,nz=map(np.int32,(b['nh'],b['nxy'],b['nz']))
            self.launch('boundary_scatter',3*b['nh'],(b['host'],answer,x,nh,rows,np.int32(b['hs'])))
            self.launch('free_scatter',3*b['nxy']*b['nz'],(*b['P'],b['free'],b['zi'],b['k'],answer,x,nxy,nz,rows,np.int32(b['hs']),np.int32(b['az'])))
