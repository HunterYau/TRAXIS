"""Budgeted persistent GPU assembly and exact Riesz LF2(2) adapter.

Existing CUDA kernels, native factors, quadrature, mass and LF2 algebra are
reused. The component-only owners remain untouched as conservative references.
"""
import numpy as np
from .gpu_defect_mass_leaf_research import DeviceLeafMass,KERNEL as LEAF_CODE
from .gpu_defect_cms_research import _CouponDevice
from .gpu_defect_extruded_optimization import DeviceSeparatedDielectric


class BudgetedSeparatedDielectric(DeviceSeparatedDielectric):
    """Same exact batched line eigensystem; available-memory rather than 1-GiB cap."""
    def __init__(self,reference,nrhs,*,native=True,budget_bytes=None):
        import cupy as cp
        from .gpu_local_aluminum_batched import combine_factors
        forecast=64*sum(f.nnz for f in reference.factors)+reference.n*nrhs*8*8
        free=cp.cuda.runtime.memGetInfo()[0]
        if forecast>min(.65*free,budget_bytes if budget_bytes is not None else .65*free):raise MemoryError('Exact electrical factors exceed current available GPU budget')
        self._initialize(nrhs,native);self.n=len(reference.inside);self.nx,self.nz=reference.lookup.shape
        try:
            self.lookup=cp.asarray(reference.lookup,dtype=cp.int32);self.v=cp.asarray(reference.v,order='C')
            self.factor=self._factor(combine_factors(reference.factors),nrhs)
            self.report=dict(reference.report,forecast_bytes=forecast,graph_supported=native,factor_bytes=self.factor.bytes(),approximation=False)
        except BaseException:self.close();raise


class BudgetedLeafMass(DeviceLeafMass):
    def __init__(self,leaf,*,native=True,budget_bytes=None):
        import cupy as cp
        free=cp.cuda.runtime.memGetInfo()[0]
        forecast=64*(leaf.factor.nnz+sum(p.factor.nnz for p in leaf.reference.parts))+sum(p.a.shape[0]*(p.ids.shape[1]+1)*8*6 for p in leaf.reference.parts)
        budget=int(min(.65*free,budget_bytes if budget_bytes is not None else .65*free))
        if forecast>budget:raise MemoryError(f'GPU factor/workspace forecast {forecast} exceeds {budget}')
        self._initialize(1,native);self.n=leaf.n;self.nr=len(leaf.reference.retained);self.nc=len(leaf.core)
        try:
            self.retained=cp.asarray(leaf.reference.retained,dtype=cp.int64);self.core=cp.asarray(leaf.core,dtype=cp.int64)
            self.boundary_rhs=cp.empty((self.nr,1),dtype=cp.float64,order='F');self.boundary_solution=cp.empty_like(self.boundary_rhs)
            self.schur=self._factor(leaf.factor,1);self.parts=[]
            for j,p in enumerate(leaf.reference.parts):
                end=leaf.by_part.get(j);nx,nz=p.ids.shape
                extra=None if end is None else dict(ids=cp.asarray(end.ids,dtype=cp.int64),other=self._csr(end.other),transpose=self._csr(end.other.T),alpha=float(end.cross/end.diagonal),diagonal=float(end.diagonal))
                self.parts.append(dict(nx=nx,nz=nz,ids=cp.asarray(p.ids,dtype=cp.int64),zi=cp.asarray(p.zi,order='C'),w=cp.asarray(p.w,order='C'),
                    boundary=self._csr(p.boundary),transpose=self._csr(p.boundary.T),leaf=extra,factor=self._factor(p.factor,nz+int(extra is not None))))
            module=cp.RawModule(code=LEAF_CODE,options=('--std=c++11','--fmad=false'))
            self.leaf_kernels={k:module.get_function(k) for k in ('core_pack','leaf_condense','leaf_pack','core_scatter','leaf_scatter')}
            self.report=dict(leaf.report,forecast_bytes=forecast,budget_bytes=budget,factor_bytes=sum(f.bytes() for f in self.factors),graph_supported=native)
        except BaseException:self.close();raise


class DeviceCompletePlate(_CouponDevice):
    def __init__(self,plate,*,native=True,budget_bytes=None):
        import cupy as cp
        from .defect_extruded_optimization import sparse_bytes
        factor_nnz=plate.grouped_mass.factor.nnz+sum(p.factor.nnz for p in plate.grouped_mass.reference.parts)
        factor_nnz+=sum(f.nnz for f in plate.electrical.factors) if plate.electrical is not None else plate.local_dielectric_factor.nnz
        forecast=64*factor_nnz+4*sum(sparse_bytes(a) for a in (plate.k,plate.bi,plate.g))+plate.n*8*16
        free=cp.cuda.runtime.memGetInfo()[0]
        if forecast>min(.8*free,budget_bytes if budget_bytes is not None else .8*free):raise MemoryError('Complete GPU operator exceeds available factor/CSR budget before upload')
        g=plate.g[:,plate.receivers].tocsr();self.setup(plate.n,[plate.k,plate.bi,plate.bi.T,g,g.T],native);cp=self.cp
        self.count=len(plate.maps);self.ne=len(plate.inside);self.receivers=len(plate.receivers)
        try:
            if plate.electrical is not None:
                self.electric=BudgetedSeparatedDielectric(plate.electrical,self.count,native=native,budget_bytes=budget_bytes);self.children.append(self.electric)
            else:self.electric=self._factor(plate.local_dielectric_factor,self.count)
            self.mass=BudgetedLeafMass(plate.grouped_mass,native=native,budget_bytes=budget_bytes);self.children.append(self.mass)
            self.rhs=cp.empty((self.ne*self.count,1),dtype=cp.float64,order='F');self.eta=cp.empty_like(self.rhs)
            self.batched_rhs=self.rhs.reshape(self.ne,self.count,order='F');self.batched_eta=self.eta.reshape(self.ne,self.count,order='F')
            self.ports=cp.empty((self.receivers,1),dtype=cp.float64,order='F');self.inverse_cap=cp.asarray((1/plate.cap[plate.receivers])[:,None],order='F')
            self.report=dict(plate.report,backend='budgeted persistent exact sparse + electrical batching + region/leaf mass',cuda_graphs=native)
        except BaseException:self.close();raise

    from .gpu_defect_plate_unified import DeviceUnifiedDefectivePlate as _Reference
    stiffness=_Reference.stiffness
    apply=_Reference.apply


PROJECTION_CODE=r'''
extern "C" __global__ void negative_scatter(const long long* ids,const double* c,double* y,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[ids[i]]=-c[i];}
'''


class DeviceRieszPartition(_CouponDevice):
    def __init__(self,partition,*,native=True,budget_bytes=None):
        from scipy import sparse
        self.setup(partition.n,[(partition.plate.m[partition.coarse]@sparse.diags(partition.fine.astype(float))).tocsr()],native)
        cp=self.cp;self.mask=cp.asarray(partition.fine.astype(float)[:,None],order='F');self.nc=len(partition.coarse)
        self.coarse=cp.asarray(partition.coarse,dtype=cp.int64)
        self.rhs=cp.empty((self.nc,1),dtype=cp.float64,order='F');self.answer=cp.empty_like(self.rhs)
        self.scatter=cp.RawKernel(PROJECTION_CODE,'negative_scatter',options=('--std=c++11','--fmad=false'))
        try:
            self.mass=None if not self.nc else BudgetedLeafMass(partition.inverse,native=native,budget_bytes=budget_bytes)
            if self.mass is not None:self.children.append(self.mass)
        except BaseException:self.close();raise

    def apply(self,x,y):
        self._validate(x,y);self.cp.multiply(x,self.mask,out=y)
        if self.nc:
            self.multiply(0,x,self.rhs);self.mass.apply(self.rhs,self.answer)
            self.scatter(((self.nc+255)//256,),(256,),(self.coarse,self.answer,y,np.int32(self.nc)))


class DeviceSpatialLF2:
    """Allocation-free original p=2 recurrence, with exact physical projector."""
    def __init__(self,plate,partition,force,*,native=True,budget_bytes=None,ratio=2):
        self.plate=plate;self.partition=partition;self.closed=False;self.physical_force=np.asarray(force).copy()
        self.owner=DeviceCompletePlate(plate,native=native,budget_bytes=budget_bytes);self.cp=self.owner.cp;cp=self.cp
        try:
            self.projector=DeviceRieszPartition(partition,native=native,budget_bytes=budget_bytes) if ratio==2 else None
            acceleration,self.source_closure=partition.check_force(force) if ratio==2 else (plate.grouped_mass.solve(force),None)
            self.drive=cp.asarray(acceleration[:,None],order='F');self.n=plate.n
            self.work=[cp.empty_like(self.drive) for _ in range(4)]
            self.subtract=cp.ElementwiseKernel('float64 a,float64 drive,raw float64 sample','float64 y','y=a-drive*sample[0];','spatial_lf2_drive64')
            from .gpu_defect_lts_runtime import CODE
            self.result=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false')).get_function('result2')
        except BaseException:self.close();raise

    def bind_stream(self,stream):
        self.owner.bind_stream(stream)
        if self.projector is not None:self.projector.bind_stream(stream)

    def apply(self,old,u,out,H,ratio,samples):
        if ratio not in (1,2):raise ValueError('Qualified original LF2 ratios are 1/2')
        if ratio==2 and self.projector is None:raise ValueError('Uniform-only owner has no LTS partition plans')
        if not np.isfinite(H) or H<=0:raise ValueError('Positive step required')
        a,tmp,projected,b=self.work;cp=self.cp;self.owner.apply(u,a)
        self.subtract(a,self.drive,samples,tmp)
        if ratio==1:
            cp.multiply(tmp,-H*H,out=tmp);cp.add(u,u,out=out);cp.subtract(out,old,out=out);cp.add(out,tmp,out=out);return
        self.projector.apply(tmp,projected);self.owner.apply(projected,b)
        self.result(((self.n+255)//256,),(256,),(old,u,a,b,self.drive,samples,out,np.int32(self.n),np.float64(H*H),np.float64(H**4)))

    def close(self):
        if not self.closed:
            for name in ('projector','owner'):
                child=getattr(self,name,None)
                if child is not None:child.close()
            self.closed=True
