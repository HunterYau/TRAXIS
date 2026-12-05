"""Separate fixed-tolerance FP64 mass solver and Cartesian group sharing.

No original physical mass, leaf condensation or solver is modified. Allows
different exact symmetry boundary conditions for y versus x/z. Every factor
is still a fixed symmetric inverse polynomial of its original SPD matrix.
"""
import math,time
import numpy as np
from .defect_accelerated_gpu import MultiRHSLeafMass,leaf_identity,CODE
from .defect_local_inverse_mass import LocalInverseLeafMass,LocalInverseFactor

class FusedCorrectedFactor(LocalInverseFactor):
    """Same FP64 reduction order; fuse only row residual and row update.

The input to the additive kernel is the separate residual, so in-place x
updates have no cross-row read/write race. No inter-step temporal blocking.
"""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from .gpu_sparse_pzt_core import KERNEL
        prefix=f'#define BATCHES {self.nrhs}\n'
        residual=KERNEL.replace('double* y,int rows','const double* rhs,double* y,int rows').replace('y[b*rows+warp]=sums[b];','y[b*rows+warp]=rhs[b*rows+warp]-sums[b];')
        correction=KERNEL.replace('y[b*rows+warp]=sums[b];','y[b*rows+warp]+=sums[b];')
        self.residual_kernel=self.cp.RawModule(code=prefix+residual,options=('--std=c++11','--fmad=false')).get_function('multiply')
        self.correction_kernel=self.cp.RawModule(code=prefix+correction,options=('--std=c++11','--fmad=false')).get_function('multiply');self.report['fused_row_residual_and_update']=True
    def solve(self):
        args=(np.int32(self.n),np.int32(self.nrhs));grid=((self.n*self.nrhs+255)//256,);sparse_grid=((self.n+7)//8,)
        self.scaling(grid,(256,),(self.rhs,self.scale,self.b,*args));self.multiply(1,self.b,self.x)
        for _ in range(1,self.report['fixed_applications']):
            self.residual_kernel(sparse_grid,(256,),(*self.arrays[0][0],self.x,self.b,self.residual,np.int32(self.n),np.int32(self.n)))
            self.correction_kernel(sparse_grid,(256,),(*self.arrays[1][0],self.residual,self.x,np.int32(self.n),np.int32(self.n)))
        self.scaling(grid,(256,),(self.x,self.scale,self.result,*args));return self.result

def physical_coordinates(plate):
    xyz=plate.host_mesh.points_m;body=plate.body_mesh.points_m;free=np.flatnonzero(body[:,2]>body[:,2].min()+1e-14);sets=[np.tile(xyz,(3,1))]
    for port in plate.ports:
        sign=np.array([1.,1.,1.]) if port['surface']=='top' else np.array([1.,-1.,-1.]);local=body[free]*sign;local[:,:2]+=port['center_xy_m'];local[:,2]+=xyz[:,2].max() if port['surface']=='top' else xyz[:,2].min();sets.append(np.tile(local,(3,1)))
    return np.vstack(sets)[plate.free]

class ControlledLeaf(LocalInverseLeafMass):
    def __init__(self,leaf,nrhs,coords,*,tolerance=1e-14,halo=4,target=16,cache=None,fused=False,**kwargs):
        if not 1e-14<=tolerance<=1e-8:raise ValueError('Explicit research tolerance 1e-14..1e-8 required')
        self.equations={id(leaf.factor):(leaf.matrix,coords[leaf.reference.retained[leaf.core]],False)}
        for p in leaf.reference.parts:self.equations[id(p.factor)]=(p.a,coords[p.ids[:,0]],True)
        self.halo=halo;self.target=target;self.storage='float64';self.cache=cache;self.inverse_cache={};self.tolerance=tolerance;self.fused=fused
        MultiRHSLeafMass.__init__(self,leaf,nrhs,**kwargs)
        self.report.update(inner_factors=[f.report for f in self.factors],requested_inverse_energy_tolerance=tolerance,FP64=True,full_consistent_mass_preserved=True)
    def _factor(self,reference,nrhs):
        A,xy,planar=self.equations[id(reference)]
        if self.fused and not (planar and A.shape[0]<=2048):
            f=FusedCorrectedFactor(A,xy,nrhs,halo=self.halo,target=self.target,cache=self.cache);self.factors.append(f)
        else:f=super()._factor(reference,nrhs)
        if isinstance(f,LocalInverseFactor):
            q=f.report['contraction_infinity_upper'];k=max(1,int(math.ceil(math.log(self.tolerance)/math.log(q))));f.report=dict(f.report,strict_fixed_applications=f.report['fixed_applications'],fixed_applications=k,analytic_relative_energy_error_upper=q**k,requested_inverse_energy_tolerance=self.tolerance)
        return f

class GroupedControlledMass:
    def __init__(self,plate,*,tolerance=1e-14,cache=None,native=True,budget_bytes=None,fused=False):
        import cupy as cp
        tick=time.perf_counter();self.cp=cp;self.closed=False;self.groups=[];coords=physical_coordinates(plate);identities=[leaf_identity(m) for m in plate.mass];groups={}
        for j,key in enumerate(identities):groups.setdefault(key,[]).append(j)
        self.reconstruct=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.gather=self.reconstruct.get_function('gather');self.scatter=self.reconstruct.get_function('scatter_set')
        try:
            for key,axes in groups.items():
                ids=np.concatenate([plate.columns[j] for j in axes]);ns=len(plate.columns[axes[0]]);nr=len(axes)
                if len(ids)!=ns*nr:raise ValueError('Different sizes cannot share Cartesian factors')
                owner=ControlledLeaf(plate.mass[axes[0]],nr,coords[plate.columns[axes[0]]],tolerance=tolerance,cache=cache,native=native,budget_bytes=budget_bytes,fused=fused);device_ids=cp.asarray(ids,dtype=cp.int64);b=cp.empty((ns,nr),dtype=cp.float64,order='F');out=cp.empty_like(b);self.groups.append(dict(ids=device_ids,b=b,out=out,owner=owner,axes=axes))
            maximum=max((f.report.get('analytic_relative_energy_error_upper',0.) for g in self.groups for f in g['owner'].factors),default=0.)
            self.report=dict(Cartesian_groups=[g['axes'] for g in self.groups],groups=[g['owner'].report for g in self.groups],factor_bytes=sum(f.bytes() for g in self.groups for f in g['owner'].factors),inverse_energy_error_bound=maximum,setup_s=time.perf_counter()-tick,no_implicit_fallback=True)
        except BaseException:self.close();raise
    def apply(self,x,y):
        for g in self.groups:
            n=g['ids'].size;self.gather(((n+255)//256,),(256,),(g['ids'],x,g['b'],np.int32(n)));g['owner'].apply(g['b'],g['out']);self.scatter(((n+255)//256,),(256,),(g['ids'],g['out'],y,np.int32(n)))
    def bind_stream(self,s):
        for g in self.groups:g['owner'].bind_stream(s)
    def close(self):
        if not self.closed:
            for g in self.groups:g['owner'].close()
            self.closed=True
