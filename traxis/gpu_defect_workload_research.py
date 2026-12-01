"""Opt-in subspace GPU adapter, reusing the frozen exact GPU operations.

Only the coordinate space is approximated. Sparse K/B, full interior electric
fields, exact consistent-mass inversion, native factors, buffers and graph
execution reuse da2a85c. No LTS or production builder is changed.
"""
import time
import numpy as np
from scipy import sparse
from .gpu_defect_extruded_optimization import DeviceDefectComponent,_Owner,DeviceConsistentRegionMass,DeviceSeparatedDielectric
from .defect_extruded_optimization import ConsistentRegionMass,SeparatedDielectric


def projected_operators(model,space):
    tick=time.perf_counter();r=space.r
    k=(r.T@model.k@r).tocsr();m=(r.T@model.m@r).tocsr();bi=(r.T@model.bi).tocsr();g=np.asarray(r.T@model.g)
    return dict(k=k,m=m,bi=bi,g=g,preprocessing_s=time.perf_counter()-tick)


class DeviceThicknessComponent(DeviceDefectComponent):
    """Inherited complete M^-1K action in reduced mechanical coordinates."""
    def __init__(self,model,space,nrhs=1,*,native=True,projected=None):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL as CSR_KERNEL
        if not 1<=nrhs<=8:raise ValueError('Component batches 1..8 only')
        data=projected or projected_operators(model,space)
        reserve=4*sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes for a in (data['k'],data['bi']))+64*2**20
        if reserve>min(1536*2**20,.35*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Reduced GPU component budget')
        self._initialize(nrhs,native);self.n=space.r.shape[1];self.children=[]
        try:
            self.arrays=[self._csr(a) for a in (data['k'],data['bi'],data['bi'].T)]
            self.shapes=[a.shape for a in (data['k'],data['bi'],data['bi'].T)]
            self.csr=cp.RawKernel(CSR_KERNEL,'multiply',options=('--std=c++11','--fmad=false',f'-DBATCHES={nrhs}'))
            self.force=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force)
            self.g=cp.asarray(data['g']);self.cap=model.cap;self.voltage=cp.empty((1,nrhs),dtype=cp.float64,order='F')
            self.electric_rhs=cp.empty((len(model.inside),nrhs),dtype=cp.float64,order='F');self.eta=cp.empty_like(self.electric_rhs)
            self.electric=DeviceSeparatedDielectric(SeparatedDielectric(model.body_tensor,model.pzt_material.stress_charge[2]),nrhs,native=native)
            self.children.append(self.electric)
            positions=np.stack([np.flatnonzero(space.components==c) for c in range(3)])
            self.ns=positions.shape[1];self.positions=cp.asarray(positions,dtype=cp.int32)
            inverse=ConsistentRegionMass(space.projected_mass_inputs(),self.ns)
            self.mass=DeviceConsistentRegionMass(inverse,3*nrhs,native=native);self.children.append(self.mass)
            self.mass_rhs=cp.empty((self.ns,3*nrhs),dtype=cp.float64,order='F');self.acceleration=cp.empty_like(self.mass_rhs)
            self.report=dict(coordinate_restriction=space.report,exact_gpu_kernels_reused=True,
                full_consistent_mass=True,full_electrical_fields=True,numerical_approximation='mechanical Galerkin restriction only',
                mass=self.mass.report,electrical=self.electric.report,projected_preprocessing_s=data['preprocessing_s'])
        except BaseException:self.close();raise
