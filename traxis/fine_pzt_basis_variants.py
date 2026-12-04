"""PZT-only response-basis enrichment; original FineCoupledCMS is retained.

No aluminum restriction, modified mass, integrator or contact reduction is
introduced. All operator/mass implementations are inherited or reused.
"""
import time
import numpy as np
from scipy import sparse
from .fine_pzt_reduction_research import FineCoupledCMS,SparseMassLiftBasis,ProjectedSurfaceMass
from .defect_workload_research import ThicknessSubspace
from .defect_component_optimized import isotropic_tensor


OPTIONS={
    'degree6':dict(degree=6,modes=8,shifts=(0.,100000.,250000.),tolerance=1e-9,full_static=True),
    'modal32':dict(degree=6,modes=32,shifts=(0.,100000.,250000.),tolerance=1e-9,full_static=True),
    'responseMHz':dict(degree=6,modes=32,shifts=(0.,100000.,250000.,1000000.,3000000.,6000000.),tolerance=1e-10,full_static=True),
    'enriched16':dict(degree=6,modes=16,shifts=(0.,100000.,200000.,250000.,350000.),tolerance=1e-10,full_static=True),
    'enriched32':dict(degree=6,modes=32,shifts=(0.,75000.,150000.,225000.,300000.,400000.),tolerance=1e-11,full_static=True),
}


class FinePZTVariant(FineCoupledCMS):
    def __init__(self,model,*,variant='degree6',cache=None):
        tick=time.perf_counter();self.original=model;self.variant=variant
        self.basis=SparseMassLiftBasis(model,cache=cache,**OPTIONS[variant])
        basis=self.basis;nb=len(model.body.points_m);nh=model.nh
        self.host_space=ThicknessSubspace(model);hp=self.host_space;_,keep=hp.homogeneous()
        self.host_columns=np.array([c for c in keep if hp.labels[c][0]=='host'],int)
        hs=hp.r[:3*nh][:,self.host_columns].tocsr();self.host_projection=hs;self.host_dofs=hs.shape[1];self.n=self.host_dofs+basis.nr
        self.contact=(model.t[basis.allowed[basis.b]][:,:3*nh]@hs).tocsr()
        self.j=sparse.bmat([[self.contact,sparse.csr_matrix((basis.nb,basis.nr))],
            [sparse.csr_matrix((basis.nr,self.host_dofs)),sparse.eye(basis.nr)]],format='csr')
        lookup=np.full(3*nb,-1,int);lookup[basis.allowed]=np.arange(len(basis.allowed))
        lower=np.flatnonzero(abs(model.body.points_m[:,2]-model.body.points_m[:,2].min())<1e-14)
        free=np.setdiff1d(np.arange(nb),lower);oldrows=[];newrows=[]
        for axis in range(3):
            for pos,node in enumerate(free):
                row=lookup[node+axis*nb]
                if row>=0:oldrows.append(3*nh+axis*len(free)+pos);newrows.append(row)
        hostmap=sparse.hstack([model.hmap.T@hs,sparse.csr_matrix((model.nd,basis.nr))],format='csr')
        insert=sparse.coo_matrix((np.ones(len(oldrows)),(oldrows,np.arange(len(oldrows)))),shape=(model.nd,len(oldrows))).tocsr()
        self.r=(hostmap+insert@(basis.t[newrows]@self.j)).tocsr()
        if self.r[model.boundary_indices()[-1]].nnz:raise ArithmeticError('PZT basis violates frozen boundary')
        h=model.host_tensor.assemble(isotropic_tensor(model.host_material),np.zeros((3,6)),np.zeros((3,3)),model.host_material.density_kg_m3)
        self.hk=(hs.T@h.stiffness@hs).tocsr();self.hm=(hs.T@h.mass@hs).tocsr()
        self.mass=ProjectedSurfaceMass(hp,self.host_columns,self.contact,basis.surface_mass,basis.allowed[basis.b]//nb,basis.nr)
        self.report=dict(local=basis.report,host_degree=None,host_hi=None,host_free_dofs=self.host_dofs,
            reduced_free_dofs=self.n,preprocessing_s=time.perf_counter()-tick,mass=self.mass.report,
            production_default_changed=False,variant=variant,aluminum_reduced=False)
