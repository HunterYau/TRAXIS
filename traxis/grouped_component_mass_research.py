"""Exact direct-sum batching of free-coordinate Cartesian leaf mass inverses.

Restores batching in the separate component adapters without assuming that
all Cartesian supports are identical. LU factors are reused, not refactored.
Original scalar adapters remain the CPU oracle and GPU fallback.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from .defect_extruded_optimization import ConsistentRegionMass
from .defect_mass_leaf_research import LeafCondensedMass
from .defect_coupled_cms_research import ProtectedLeafMass
from .gpu_local_aluminum_batched import combine_factors


def combined(factors):
    result=combine_factors(factors);result.nnz=result.L.nnz+result.U.nnz
    offsets=np.r_[0,np.cumsum([f.shape[0] for f in factors])]
    def solve(rhs):return np.concatenate([f.solve(rhs[a:b]) for f,a,b in zip(factors,offsets[:-1],offsets[1:])])
    result.solve=solve;return result


def embed(a,start,width):
    return sparse.hstack([sparse.csr_matrix((a.shape[0],start)),a,sparse.csr_matrix((a.shape[0],width-start-a.shape[1]))],format='csr')


def group_leaf_inverses(inverses,columns,n):
    tick=time.perf_counter();ref=ConsistentRegionMass.__new__(ConsistentRegionMass);ref.n=n
    offsets=np.r_[0,np.cumsum([len(x.reference.retained) for x in inverses])]
    core_offsets=np.r_[0,np.cumsum([len(x.core) for x in inverses])]
    ref.retained=np.concatenate([c[x.reference.retained] for c,x in zip(columns,inverses)])
    if len(set(ref.retained.tolist()))!=len(ref.retained):raise ValueError('Overlapping Cartesian retained supports')
    ref.schur=sparse.block_diag([x.reference.schur for x in inverses],format='csc')
    # ProtectedLeafMass updates its surface Schur after the old host factor
    # was constructed. That unused intermediate factor is stale; repair only
    # the separate grouped reference so its own fallback solve is also valid.
    restored=sum(isinstance(x,ProtectedLeafMass) for x in inverses)
    ref.factor=combined([splu(x.reference.schur,permc_spec='MMD_AT_PLUS_A') if isinstance(x,ProtectedLeafMass)
        else x.reference.factor for x in inverses]);groups={}
    for axis,inv in enumerate(inverses):
        for j,p in enumerate(inv.reference.parts):
            leaf=inv.by_part.get(j)
            key=(p.ids.shape[1],p.zi.tobytes(),p.w.tobytes(),p.beta.tobytes(),None if leaf is None else leaf.end)
            groups.setdefault(key,[]).append((axis,p,leaf))
    ref.parts=[];leaves=[]
    for number,group in enumerate(groups.values()):
        first=group[0][1]
        part=SimpleNamespace(ids=np.ascontiguousarray(np.vstack([columns[a][p.ids] for a,p,_ in group])),
            a=sparse.block_diag([p.a for _,p,_ in group],format='csc'),factor=combined([p.factor for _,p,_ in group]),
            zi=first.zi,w=first.w,beta=first.beta,
            boundary=sparse.vstack([embed(p.boundary,int(offsets[a]),int(offsets[-1])) for a,p,_ in group],format='csr'))
        ref.parts.append(part)
        if group[0][2] is not None:
            sample=group[0][2]
            leaves.append(SimpleNamespace(part=number,end=sample.end,ids=np.concatenate([leaf.ids+offsets[a] for a,_,leaf in group]),
                other=sparse.vstack([embed(leaf.other,int(core_offsets[a]),int(core_offsets[-1])) for a,_,leaf in group],format='csr'),
                diagonal=sample.diagonal,cross=sample.cross))
    out=LeafCondensedMass.__new__(LeafCondensedMass);out.reference=ref;out.n=n
    out.core=np.concatenate([x.core+offsets[a] for a,x in enumerate(inverses)]);out.leaves=leaves;out.by_part={x.part:x for x in leaves}
    out.matrix=sparse.block_diag([x.matrix for x in inverses],format='csc');out.factor=combined([x.factor for x in inverses])
    out.report=dict(approximation=False,full_consistent_mass=True,direct_sum=True,scalar_inputs=len(inverses),
        original_parts=sum(len(x.reference.parts) for x in inverses),grouped_parts=len(ref.parts),
        core_schur_dofs=len(out.core),preprocessing_s=time.perf_counter()-tick,restored_intermediate_surface_factors=restored)
    ref.report=dict(factor_nnz=ref.factor.nnz+sum(p.factor.nnz for p in ref.parts))
    covered=np.concatenate([ref.retained,*[p.ids.ravel() for p in ref.parts]])
    if len(covered)!=n or len(np.unique(covered))!=n:raise ValueError('Grouped mass does not cover every scalar coordinate exactly')
    return out


def grouped_device_exact(reference,native=True):
    from .gpu_defect_cms_research import DeviceExactCoupon
    from .gpu_defect_mass_leaf_research import DeviceLeafMass
    class Grouped(DeviceExactCoupon):
        def __init__(self):
            super().__init__(reference,native=native)
            self.grouped_cpu=group_leaf_inverses(reference.mass,reference.columns,reference.n)
            self.grouped_mass=DeviceLeafMass(self.grouped_cpu,1,native=native);self.children.append(self.grouped_mass)
            self.report=dict(self.report,grouping=self.grouped_cpu.report,fallback_preserved=True)
        def apply(self,x,y):
            self._validate(x,y);self.stiffness(x,self.feedback);self.grouped_mass.apply(self.feedback,y)
    return Grouped()


def attach_grouped_cms_mass(device,reference):
    from .gpu_defect_cms_research import _CouponDevice
    from .gpu_defect_mass_leaf_research import DeviceLeafMass
    class Grouped(_CouponDevice):
        def __init__(self):
            self.setup(reference.n,[],device.native);self.nh=reference.nh
            self.cpu=group_leaf_inverses(reference.parts,reference.columns,reference.nh)
            self.host_mass=DeviceLeafMass(self.cpu,1,native=device.native);self.children.append(self.host_mass)
            self.report=dict(self.cpu.report,modal_identity=True,fallback_preserved=True)
        def apply(self,x,y):
            self._validate(x,y);self.host_mass.apply(x[:self.nh],y[:self.nh]);self.cp.copyto(y[self.nh:],x[self.nh:])
    fresh=Grouped();device.mass_before_grouping=device.mass;device.mass=fresh;device.children.append(fresh)
    return fresh
