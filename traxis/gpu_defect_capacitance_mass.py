"""Exact FP64 tensor/PCR background with persistent local mass corrections.

No time integration, physical-mass or electrical formulation changes. Native
plans, factors and buffers are prepared before capture. Dense matrices are
bounded patch lifts and the port correction, never a global inverse.
"""
import time
import numpy as np
from .defect_native_dgemm import NativeDgemm

class TransposeDgemm(NativeDgemm):
    def __init__(self,A,B,C):
        import cupy as cp
        if any(v.dtype!=np.dtype('float64') or not v.flags.f_contiguous for v in (A,B,C)) or A.shape[0]!=B.shape[0] or C.shape!=(A.shape[1],B.shape[1]):raise ValueError('Explicit transposed FP64 GEMM dimensions')
        dummy=cp.empty((1,1),dtype=cp.float64,order='F');super().__init__(dummy,dummy,dummy);self.A,self.B,self.C=A,B,C
        # Same verified 14-argument API; CUBLAS_OP_T=1, OP_N=0.
        self.args=(self.handle,1,0,A.shape[1],B.shape[1],A.shape[0],self.alpha.ctypes.data,A.data.ptr,A.shape[0],B.data.ptr,B.shape[0],self.beta.ctypes.data,C.data.ptr,C.shape[0])

TENSOR_CODE=r'''
extern "C" __global__ void dense_line(const double* M,const double* x,double* y,int n,int stride,int total,int count){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)total*count)return;
 int j=(t%total/stride)%n;long long base=t-(long long)j*stride;double sum=0.;
 for(int k=0;k<n;k++)sum+=M[j*n+k]*x[base+(long long)k*stride];y[t]=sum;}
extern "C" __global__ void condense(const double* x,double* r,const double* left,const double* right,const double* odd,int n,int nv,int stride,int total,int lines){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)nv*lines)return;
 int v=t/lines,l=t%lines,outer=total/(n*stride);long long base=(long long)((l/stride)%outer)*n*stride+l%stride+(long long)(l/(stride*outer))*total;double q=x[base+(long long)(2*v)*stride];
 if(v>0)q-=right[v-1]*x[base+(long long)(2*v-1)*stride]/odd[v-1];
 if(v<nv-1)q-=left[v]*x[base+(long long)(2*v+1)*stride]/odd[v];r[t]=q;}
extern "C" __global__ void pcr(const double* x,double* y,const double* alpha,const double* beta,int jump,int nv,int lines){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)nv*lines)return;int v=t/lines;double q=x[t];
 if(v>=jump)q+=alpha[v]*x[t-(long long)jump*lines];if(v+jump<nv)q+=beta[v]*x[t+(long long)jump*lines];y[t]=q;}
extern "C" __global__ void recover(const double* f,const double* v,double* out,const double* diagonal,const double* left,const double* right,const double* odd,int n,int nv,int stride,int total,int count){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)total*count)return;int j=(t%total/stride)%n,outer=total/(n*stride),lines=outer*stride*count;
 int line=((t%total)/(n*stride))*stride+t%stride+(t/total)*outer*stride;
 if(j%2==0)out[t]=v[(long long)(j/2)*lines+line]/diagonal[j/2];
 else{int q=j/2;out[t]=(f[t]-left[q]*v[(long long)q*lines+line]/diagonal[q]-right[q]*v[(long long)(q+1)*lines+line]/diagonal[q+1])/odd[q];}}
'''

def line_reduction(M):
    n=len(M);even=np.arange(0,n,2);odd=np.arange(1,n,2);D=M[odd,odd];C=M[np.ix_(odd,even)];Z=M[np.ix_(even,even)]-C.T@(C/D[:,None]);off=Z-np.diag(Z.diagonal())-np.diag(np.diag(Z,-1),-1)-np.diag(np.diag(Z,1),1)
    if n%2!=1 or np.max(abs(off),initial=0)>1e-14*np.max(abs(Z)) or np.any(D<=0):raise ValueError('Exact Q2 1-D bubble/tridiagonal structure required')
    left=M[odd,2*np.arange(len(odd))];right=M[odd,2*np.arange(len(odd))+2];a=np.r_[0.,np.diag(Z,-1)];b=Z.diagonal().copy();c=np.r_[np.diag(Z,1),0.];stages=[];jump=1;nv=len(even)
    while jump<nv:
        alpha=np.zeros(nv);beta=np.zeros(nv);alpha[jump:]=-a[jump:]/b[:-jump];beta[:-jump]=-c[:-jump]/b[jump:];new=b.copy();new[jump:]+=alpha[jump:]*c[:-jump];new[:-jump]+=beta[:-jump]*a[jump:];aa=np.zeros(nv);cc=np.zeros(nv);aa[jump:]=alpha[jump:]*a[:-jump];cc[:-jump]=beta[:-jump]*c[jump:];stages.append((jump,alpha,beta));a,b,c=aa,new,cc;jump*=2
    if np.any(b<=0):raise ArithmeticError('PCR lost positive 1-D mass pivots')
    return dict(left=left,right=right,odd=D,diagonal=b,stages=stages)

class TensorMassGPU:
    def __init__(self,reference,nrhs,*,small_axis=17):
        import cupy as cp
        self.cp=cp;self.ref=reference;self.n=reference.n;self.nrhs=nrhs;self.axes=[];self.buffers=[cp.empty((self.n,nrhs),dtype=cp.float64,order='F') for _ in range(2)]
        module=cp.RawModule(code=TENSOR_CODE,options=('--std=c++11','--fmad=false'));self.dense=module.get_function('dense_line');self.condense=module.get_function('condense');self.pcr=module.get_function('pcr');self.recover=module.get_function('recover')
        for j,M in enumerate(reference.mass):
            n=len(M);stride=int(np.prod(reference.shape[j+1:]));lines=self.n//n*nrhs
            if n<=small_axis:self.axes.append(dict(n=n,stride=stride,inverse=cp.asarray(reference.inverses[j],order='C')))
            else:
                r=line_reduction(M);nv=(n+1)//2;self.axes.append(dict(n=n,stride=stride,nv=nv,lines=lines,data={k:cp.asarray(r[k]) for k in ('left','right','odd','diagonal')},stages=[(jump,cp.asarray(a),cp.asarray(b)) for jump,a,b in r['stages']],work=[cp.empty(nv*lines,dtype=cp.float64) for _ in range(2)]))
        self.scaling=cp.ElementwiseKernel('float64 x,float64 rho','float64 y','y=x/rho;','tensor_mass_density64')
        self.report=dict(shape=reference.shape,nrhs=nrhs,full_consistent_mass=True,axis_methods=['bounded dense line' if 'inverse' in a else 'exact bubble elimination + precomputed PCR' for a in self.axes],pcr_stages=[len(a.get('stages',[])) for a in self.axes])
    def apply(self,x,y):
        current=x
        for j,a in enumerate(self.axes):
            out=y if j==2 else self.buffers[j];n=a['n'];stride=a['stride']
            if 'inverse' in a:self.dense(((self.n*self.nrhs+255)//256,),(256,),(a['inverse'],current,out,np.int32(n),np.int32(stride),np.int32(self.n),np.int32(self.nrhs)))
            else:
                d=a['data'];nv=a['nv'];lines=a['lines'];v,tmp=a['work'];grid=((nv*lines+255)//256,)
                self.condense(grid,(256,),(current,v,d['left'],d['right'],d['odd'],np.int32(n),np.int32(nv),np.int32(stride),np.int32(self.n),np.int32(lines)))
                for jump,alpha,beta in a['stages']:self.pcr(grid,(256,),(v,tmp,alpha,beta,np.int32(jump),np.int32(nv),np.int32(lines)));v,tmp=tmp,v
                self.recover(((self.n*self.nrhs+255)//256,),(256,),(current,v,out,d['diagonal'],d['left'],d['right'],d['odd'],np.int32(n),np.int32(nv),np.int32(stride),np.int32(self.n),np.int32(self.nrhs)))
            current=out
        self.scaling(y,self.ref.density,y)
    def bytes(self):
        return sum(b.nbytes for b in self.buffers)+sum(a['inverse'].nbytes if 'inverse' in a else sum(x.nbytes for x in a['data'].values())+sum(x.nbytes+y.nbytes for _,x,y in a['stages'])+sum(x.nbytes for x in a['work']) for a in self.axes)

PORT_CODE=r'''
extern "C" __global__ void gather(const long long* ids,const double* x,double* y,int n,int total,int count){long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t<(long long)n*count)y[t]=x[ids[t%n]+(t/n)*total];}
extern "C" __global__ void embed(const long long* from,const long long* to,const double* x,double* y,int n,int source,int target,int count){long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t<(long long)n*count)y[to[t%n]+(t/n)*target]=x[from[t%n]+(t/n)*source];}
extern "C" __global__ void subtract(const long long* ids,const double* x,double* y,int n,int total,int count){long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t<(long long)n*count)y[ids[t%n]+(t/n)*total]-=x[t];}
extern "C" __global__ void reconstruct(const long long* ids,const double* first,const double* lift,double* y,int n,int total,int count){long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t<(long long)n*count)y[ids[t%n]+(t/n)*total]=first[t]-lift[t];}
'''

class DenseLocalFactor:
    """Bounded local PLANAR inverse, never a 3-D/global dense inverse."""
    def __init__(self,A,nrhs,inverse=None,split=False):
        import cupy as cp
        from scipy.linalg import cho_factor,cho_solve
        self.n=A.shape[0];self.nrhs=nrhs;self.closed=False
        if self.n>4096 or self.n*self.n*8>128*2**20 or self.n*self.n*8>.15*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Local exact dense mass factor exceeds explicit bounded budget')
        raw=cho_solve(cho_factor(A.toarray(),lower=True),np.eye(self.n)) if inverse is None else None
        self.inverse=cp.asarray(raw.T if split else raw,order='F') if inverse is None else inverse;self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs)
        if split:
            from .defect_dense_readout import DenseTransposeReadout
            self.plan=DenseTransposeReadout(self.inverse,self.rhs,self.result)
        else:self.plan=NativeDgemm(self.inverse,self.rhs,self.result)
        self.report=dict(n=self.n,nrhs=nrhs,bounded_planar_dense=True,split_K=split,FP64=True)
    def solve(self):self.plan.solve();return self.result
    def bind_stream(self,s):self.plan.bind_stream(s)
    def close(self):
        if not self.closed:self.plan.close();self.closed=True
    def bytes(self):return self.inverse.nbytes+self.rhs.nbytes+self.result.nbytes+(self.plan.sums.nbytes if hasattr(self.plan,'sums') else 0)

def regional_device(leaf,nrhs,coords,center,reflection=False,split=False,controlled=False,cache=None,reflection_factory=None):
    import cupy as cp,hashlib
    from .defect_accelerated_gpu import MultiRHSLeafMass
    class LocalLeaf(MultiRHSLeafMass):
        def initial_forecast(self,leaf,nrhs):return leaf.n*nrhs*8*12
        def __init__(self,leaf,nrhs):
            self.equations={id(leaf.factor):(leaf.matrix,coords[leaf.reference.retained[leaf.core]])};self.equations.update({id(p.factor):(p.a,coords[p.ids[:,0]]) for p in leaf.reference.parts});self.cache={};super().__init__(leaf,nrhs,native=True)
        def _factor(self,f,nrhs):
            a,xy=self.equations[id(f)];a=a.tocsr()
            if controlled and a.shape[0]>2048:
                from .defect_compact_inverse import CompactInverseFactor
                op=CompactInverseFactor(a,xy,nrhs,drop=1e-5,tolerance=1e-10,method='chebyshev',source_cache=cache,cache=cache)
            elif reflection:
                from .defect_reflection_mass import ReflectionFactor
                op=(reflection_factory or ReflectionFactor)(a,xy,center,nrhs)
            else:
                key=hashlib.sha256(a.indptr.tobytes()+a.indices.tobytes()+a.data.tobytes()).hexdigest();op=DenseLocalFactor(a,nrhs,self.cache.get(key),split=split);self.cache[key]=op.inverse
            self.factors.append(op);return op
    class Device:
        def __init__(self):
            self.owner=LocalLeaf(leaf,nrhs);self.rhs=cp.empty((leaf.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.report=dict(leaf.report,local_factors=[f.report for f in self.owner.factors],exact_regional=not controlled,inverse_energy_error_bound=max((f.report.get('inverse_energy_error_bound',f.report.get('analytic_relative_energy_error_upper',0.)) for f in self.owner.factors),default=0.))
        def solve(self):self.owner.apply(self.rhs,self.result);return self.result
        def bind_stream(self,s):self.owner.bind_stream(s)
        def close(self):self.owner.close()
        def bytes(self):return sum(f.bytes() for f in self.owner.factors)+self.rhs.nbytes+self.result.nbytes+leaf.n*nrhs*8*12
    return Device()

class CapacitanceMassGPU:
    def __init__(self,reference,nrhs=3,*,budget_bytes=None,local_backend='sparse3d',split=False,split_local=False,cache=None,reflection_factory=None):
        import cupy as cp
        from .gpu_cached_lu import CachedLU
        from .gpu_native_cusparse import NativeCachedLU,NativeLibrary
        tick=time.perf_counter();self.cp=cp;self.reference=reference;self.n=reference.n;self.nrhs=nrhs;self.closed=False;self.plans=[];self.factors=[];self.parts=[]
        forecast=reference.report['dense_local_lift_bytes']+reference.H.nbytes+64*sum(p.factor.nnz for p in reference.parts)+(reference.background.n*10+self.n*4)*nrhs*8
        if forecast>min(.65*cp.cuda.runtime.memGetInfo()[0],budget_bytes or float('inf')):raise MemoryError('Exact capacitance adapter exceeds actual GPU headroom')
        self.tensor=TensorMassGPU(reference.background,nrhs);ng=reference.background.n;r=len(reference.boundary);self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.padded=cp.empty((ng,nrhs),dtype=cp.float64,order='F');self.first=cp.empty_like(self.padded);self.second=cp.empty_like(self.padded);self.port=cp.empty((r,nrhs),dtype=cp.float64,order='F');self.correction=cp.empty_like(self.port);self.H=cp.asarray(reference.H,order='F')
        if split:
            from .defect_dense_readout import DenseTransposeReadout
            self.port_plan=DenseTransposeReadout(self.H,self.port,self.correction)
        else:self.port_plan=NativeDgemm(self.H,self.port,self.correction)
        self.plans.append(self.port_plan)
        self.exterior=cp.asarray(reference.exterior,dtype=cp.int64);self.exterior_background=cp.asarray(reference.exterior_background,dtype=cp.int64);self.boundary_background=cp.asarray(reference.boundary_background,dtype=cp.int64)
        module=cp.RawModule(code=PORT_CODE,options=('--std=c++11','--fmad=false'));self.gather=module.get_function('gather');self.embed=module.get_function('embed');self.subtract=module.get_function('subtract');self.reconstruct=module.get_function('reconstruct')
        try:
            lib=NativeLibrary()
            for p in reference.parts:
                if local_backend=='sparse3d':factor=NativeCachedLU(CachedLU(p.factor,nrhs),lib)
                elif local_backend in ('regional','regional-reflection','regional-hybrid'):factor=regional_device(p.regional,nrhs,p.coordinates,p.center,reflection=local_backend=='regional-reflection',split=split_local,controlled=local_backend=='regional-hybrid',cache=cache,reflection_factory=reflection_factory)
                else:raise ValueError('Explicit local sparse3d/regional backend required')
                self.factors.append(factor);T=cp.asarray(p.T,order='F');bc=cp.empty((len(p.boundary),nrhs),dtype=cp.float64,order='F');bvalue=cp.empty_like(bc);lift=cp.empty_like(factor.rhs)
                if split:forward=DenseTransposeReadout(T,factor.rhs,bc)
                else:forward=TransposeDgemm(T,factor.rhs,bc)
                backward=NativeDgemm(T,bvalue,lift);self.plans.extend((forward,backward))
                # Boundary concatenation follows patch order, not sorted IDs.
                start=sum(len(q.boundary) for q in reference.parts[:len(self.parts)]);b0=reference.boundary_background[start:start+len(p.boundary)]
                self.parts.append(dict(ids=cp.asarray(p.inside,dtype=cp.int64),b0=cp.asarray(b0,dtype=cp.int64),factor=factor,T=T,bc=bc,bvalue=bvalue,lift=lift,forward=forward,backward=backward))
            merge=max(reference.report.get('roundoff_region_merge_bounds',[0.]));error=max((f.report.get('inverse_energy_error_bound',0.) for f in self.factors if hasattr(f,'report')),default=0.)
            self.report=dict(reference.report,tensor=self.tensor.report,nrhs=nrhs,local_backend=local_backend,split_K=split,split_K_local=split_local,forecast_bytes=forecast,device_bytes=self.bytes(),setup_s=time.perf_counter()-tick,inverse_energy_error_bound=(merge+error)/(1-merge),native_cuda_graphs=True,no_implicit_fallback=True,factor_bytes=self.bytes())
        except BaseException:self.close();raise
    def _gather(self,ids,x,y,total):
        n=ids.size;self.gather(((n*self.nrhs+255)//256,),(256,),(ids,x,y,np.int32(n),np.int32(total),np.int32(self.nrhs)))
    def _subtract(self,ids,x,y,total):
        n=ids.size;self.subtract(((n*self.nrhs+255)//256,),(256,),(ids,x,y,np.int32(n),np.int32(total),np.int32(self.nrhs)))
    def apply(self,x,y):
        if any(v.dtype!=np.dtype('float64') or v.shape!=(self.n,self.nrhs) or not v.flags.f_contiguous for v in (x,y)):raise ValueError('Fixed FP64 Fortran mass buffers required')
        ref=self.reference;ng=ref.background.n;self.padded.fill(0.);ne=self.exterior.size
        self.embed(((ne*self.nrhs+255)//256,),(256,),(self.exterior,self.exterior_background,x,self.padded,np.int32(ne),np.int32(self.n),np.int32(ng),np.int32(self.nrhs)))
        for p in self.parts:self._gather(p['ids'],x,p['factor'].rhs,self.n);p['forward'].solve();self._subtract(p['b0'],p['bc'],self.padded,ng)
        self.tensor.apply(self.padded,self.first);self._gather(self.boundary_background,self.first,self.port,ng);self.port_plan.solve();self._subtract(self.boundary_background,self.correction,self.padded,ng);self.tensor.apply(self.padded,self.second)
        self.embed(((ne*self.nrhs+255)//256,),(256,),(self.exterior_background,self.exterior,self.second,y,np.int32(ne),np.int32(ng),np.int32(self.n),np.int32(self.nrhs)))
        for p in self.parts:
            self._gather(p['b0'],self.second,p['bvalue'],ng);p['backward'].solve();value=p['factor'].solve();n=p['ids'].size;self.reconstruct(((n*self.nrhs+255)//256,),(256,),(p['ids'],value,p['lift'],y,np.int32(n),np.int32(self.n),np.int32(self.nrhs)))
    def solve(self):self.apply(self.rhs,self.result);return self.result
    def bind_stream(self,s):
        for p in self.plans:p.bind_stream(s)
        for f in self.factors:f.bind_stream(s)
    def bytes(self):
        total=self.tensor.bytes()+sum(x.nbytes for x in (self.rhs,self.result,self.padded,self.first,self.second,self.port,self.correction,self.H,self.exterior,self.exterior_background,self.boundary_background))
        return total+sum(f.bytes() for f in self.factors)+sum(sum(p[k].nbytes for k in ('ids','b0','T','bc','bvalue','lift')) for p in self.parts)+sum(p.sums.nbytes for p in self.plans if hasattr(p,'sums'))
    def close(self):
        if not self.closed:
            for p in self.plans:p.close()
            for f in self.factors:f.close()
            self.closed=True
