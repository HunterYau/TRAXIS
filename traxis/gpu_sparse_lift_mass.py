"""Sparse interface action instead of dense A_II^-1 A_IB GPU lifts.

Same block inverse, same local consistent-mass factors and exact exterior
Schur inverse. Two local solves replace two dense lifts plus one local solve.
The added error of inexact local factors is explicitly bounded, not ignored.
"""
import numpy as np
from .gpu_defect_capacitance_mass import CapacitanceMassGPU
from .defect_accelerated_gpu import SparseAction


class MultiSparseAction(SparseAction):
    def __init__(self,A,nrhs):
        super().__init__(A)
        from .gpu_sparse_pzt_core import KERNEL
        self.nrhs=nrhs;self.kernel=self.cp.RawModule(code=f'#define BATCHES {nrhs}\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')
    def apply(self,x,y):
        if self.closed or x.dtype!=np.float64 or y.dtype!=np.float64 or not x.flags.f_contiguous or not y.flags.f_contiguous or x.shape!=(self.shape[1],self.nrhs) or y.shape!=(self.shape[0],self.nrhs):raise ValueError('Fixed FP64 Fortran sparse-interface RHS')
        self.kernel(((self.shape[0]+7)//8,),(256,),(*self.arrays,x,y,np.int32(self.shape[0]),np.int32(self.shape[1])))


def coupling_bound(reference,epsilon):
    """Padded numerical energy enclosure; not formal interval arithmetic.

    z=A^(-1/2)bI, w=S^(-1/2)(bE-C.T A^-1 bI), R=A^-1/2 C S^-1/2.
    Approximate inverse quadratic form is z.T(I+E)z+|w-R.T E z|².
    Bound its difference by eps*(1+2||R||)+eps²||R||².
    S^-1 on boundary ports is G-G H G; use norm bounds without cubic products.
    """
    import psutil
    if not np.isfinite(epsilon) or epsilon<0:raise ValueError('Nonnegative finite local inverse error required')
    b=reference.boundary_background
    if len(b)**2*8*4>.25*psutil.virtual_memory().available:raise MemoryError('Bounded port certificate exceeds current host headroom')
    G=reference.background.entries(b,b,inverse=True);Gnorm=float(np.max(np.sum(abs(G),axis=1)))
    Hnorm=float(np.max(np.sum(abs(reference.H),axis=1)));loose=Gnorm+Gnorm*Gnorm*Hnorm
    P=G-G@reference.H@G;P=(P+P.T)*.5
    Pbound=float(np.max(np.sum(abs(P),axis=1)))+10*len(b)*np.finfo(float).eps*loose
    Jnorm=max(float(np.max(np.sum(abs(p.ib.T@p.T),axis=1))) for p in reference.parts)
    kappa=np.sqrt(Pbound*Jnorm)*(1+1e-10);delta=(epsilon*(1+2*kappa)+epsilon*epsilon*kappa*kappa)*(1+1e-10)+2e-12
    if not np.isfinite(delta) or delta>=1e-8:raise ArithmeticError('Sparse-lift inverse enclosure exceeds research limit; retain dense reference')
    return dict(local_inverse_energy_error=epsilon,coupling_norm_upper=float(kappa),inverse_energy_error_bound=float(delta),G_infinity_norm=Gnorm,port_inverse_norm_upper=Pbound,interface_gram_norm=Jnorm,scope='Padded floating-point norm enclosure, not interval arithmetic')


class SparseLiftMassGPU(CapacitanceMassGPU):
    def __init__(self,*args,min_sparse_dofs=0,**kwargs):
        super().__init__(*args,**kwargs)
        selected=[j for j,p in enumerate(self.parts) if p['ids'].size>=min_sparse_dofs]
        certificate=coupling_bound(self.reference,self.report['inverse_energy_error_bound']) if selected else dict(inverse_energy_error_bound=self.report['inverse_energy_error_bound']);removed=0
        for j,(p,ref) in enumerate(zip(self.parts,self.reference.parts)):
            p['sparse']=j in selected
            if not p['sparse']:continue
            for key in ('forward','backward'):
                plan=p.pop(key);self.plans.remove(plan);plan.close()
            removed+=p.pop('T').nbytes
            p['interface']=MultiSparseAction(ref.ib,self.nrhs);p['transpose']=MultiSparseAction(ref.ib.T,self.nrhs)
        self.sparse_lift=True;self.report.update(sparse_mass_lifts=bool(selected),sparse_lift_patch_indices=selected,min_sparse_dofs=min_sparse_dofs,removed_dense_GPU_lift_bytes=removed,local_solves_per_selected_patch=2,certificate=certificate,inverse_energy_error_bound=certificate['inverse_energy_error_bound'],device_bytes=self.bytes(),factor_bytes=self.bytes())
        code='extern "C" __global__ void scatter(const long long* ids,const double* v,double* y,int n,int total,int count){long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t<(long long)n*count)y[ids[t%n]+(t/n)*total]=v[t];}'
        self.scatter_kernel=self.cp.RawKernel(code,'scatter',options=('--std=c++11','--fmad=false'))
        self.cp.cuda.get_current_stream().synchronize()
    def apply(self,x,y):
        if any(v.dtype!=np.float64 or v.shape!=(self.n,self.nrhs) or not v.flags.f_contiguous for v in (x,y)):raise ValueError('Fixed FP64 mass buffers')
        ref=self.reference;ng=ref.background.n;ne=self.exterior.size;self.padded.fill(0.)
        self.embed(((ne*self.nrhs+255)//256,),(256,),(self.exterior,self.exterior_background,x,self.padded,np.int32(ne),np.int32(self.n),np.int32(ng),np.int32(self.nrhs)))
        for p in self.parts:
            self._gather(p['ids'],x,p['factor'].rhs,self.n)
            if p['sparse']:v=p['factor'].solve();p['transpose'].apply(v,p['bc'])
            else:p['forward'].solve()
            self._subtract(p['b0'],p['bc'],self.padded,ng)
        self.tensor.apply(self.padded,self.first);self._gather(self.boundary_background,self.first,self.port,ng);self.port_plan.solve();self._subtract(self.boundary_background,self.correction,self.padded,ng);self.tensor.apply(self.padded,self.second)
        self.embed(((ne*self.nrhs+255)//256,),(256,),(self.exterior_background,self.exterior,self.second,y,np.int32(ne),np.int32(ng),np.int32(self.n),np.int32(self.nrhs)))
        for p in self.parts:
            self._gather(p['b0'],self.second,p['bvalue'],ng);n=p['ids'].size
            if p['sparse']:
                p['interface'].apply(p['bvalue'],p['lift']);self._gather(p['ids'],x,p['factor'].rhs,self.n);self.cp.subtract(p['factor'].rhs,p['lift'],out=p['factor'].rhs);v=p['factor'].solve();self._scatter(p['ids'],v,y)
            else:
                p['backward'].solve();v=p['factor'].solve();self.reconstruct(((n*self.nrhs+255)//256,),(256,),(p['ids'],v,p['lift'],y,np.int32(n),np.int32(self.n),np.int32(self.nrhs)))
    def _scatter(self,ids,value,y):
        # The source rows of value are consecutive; reuse the existing gather
        # transpose kernel with persistent consecutive source indices.
        if not hasattr(self,'scatter_kernel'):
            raise RuntimeError('Sparse lift scatter was not prepared before capture')
        n=ids.size;self.scatter_kernel(((n*self.nrhs+255)//256,),(256,),(ids,value,y,np.int32(n),np.int32(self.n),np.int32(self.nrhs)))
    def bytes(self):
        if not getattr(self,'sparse_lift',False):return super().bytes()
        total=self.tensor.bytes()+sum(x.nbytes for x in (self.rhs,self.result,self.padded,self.first,self.second,self.port,self.correction,self.H,self.exterior,self.exterior_background,self.boundary_background))
        return total+sum(f.bytes() for f in self.factors)+sum(sum(p[k].nbytes for k in ('ids','b0','bc','bvalue','lift'))+(p['interface'].bytes+p['transpose'].bytes if p['sparse'] else p['T'].nbytes) for p in self.parts)+sum(p.sums.nbytes for p in self.plans if hasattr(p,'sums'))
