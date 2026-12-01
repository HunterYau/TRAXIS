"""Separate exact-assembly adapter for the retained small harmonic reference.

No production time stepping, excitation, contact mapping, or reference data
are changed. Solve, boundary, Lamb loading and residual rules are inherited
verbatim. Select ``backend='reference'`` to use the original implementation.
"""
import time
import numpy as np
from scipy.sparse.linalg import splu
from .defect_component_transfer_research import SparsePortDefectComponent, coupled_maps
from .defect_extruded_optimization import ExtrudedOperators


def isotropic_tensor(material):
    lam,mu=material.lame
    c=np.diag([2*mu]*3+[mu]*3);c[:3,:3]+=lam
    return c


class StructuredDefectComponent(SparsePortDefectComponent):
    """Same sparse port equations and full consistent mass, factored assembly."""
    def __init__(self,host,body,host_material,pzt_material,*,method='nested',quadrature=6):
        started=time.perf_counter()
        self.host,self.body,self.host_material=host,body,host_material
        self.pzt_material=pzt_material
        c,e,eps=pzt_material.stress_charge
        if any(np.iscomplexobj(t) for t in (c,e,eps)):
            raise ValueError('Current separate adapter requires real lossless material tensors')
        for axis,enabled in ((0,host.quarter_voltage),(1,host.half_y)):
            if not enabled:continue
            polar=np.eye(3);polar[axis,axis]=-1
            strain=np.diag([1,1,1,1,-1,-1] if axis==0 else [1,1,1,-1,1,-1])
            if any(np.linalg.norm(a-b)>1e-12*np.linalg.norm(a) for a,b in ((c,strain@c@strain),(e,polar@e@strain),(eps,polar@eps@polar))):
                raise ValueError('Material tensors do not preserve requested mirror symmetry')
        self.hmap,self.t,self.xyz,self.components,self.coupling=coupled_maps(host,body,method)
        self.nd=self.t.shape[1];self.nh=len(host.points_m);nb=len(body.points_m)
        limit=104000 if getattr(host,'stacked_component',False) else 46000
        if self.nd>limit:raise MemoryError('Original bounded component DOF limit retained')
        self.host_tensor=ExtrudedOperators(host,quadrature=quadrature)
        self.body_tensor=ExtrudedOperators(body,quadrature=quadrature)
        h=self.host_tensor.assemble(isotropic_tensor(host_material),np.zeros((3,6)),np.zeros((3,3)),host_material.density_kg_m3)
        a=self.body_tensor.assemble(c,e,eps,pzt_material.density_kg_m3)
        lower=np.flatnonzero(abs(body.points_m[:,2]-body.points_m[:,2].min())<1e-14)
        upper=np.flatnonzero(abs(body.points_m[:,2]-body.points_m[:,2].max())<1e-14)
        inside=np.setdiff1d(np.arange(nb),np.r_[lower,upper]);di=a.dielectric[inside][:,inside].tocsc()
        factor=splu(di);psi=np.zeros(nb);psi[upper]=1.;psi[inside]=-factor.solve(a.dielectric[inside]@psi)
        self.psi,self.inside,self.di=psi,inside,di
        self.cap=float(psi@a.dielectric@psi);self.g=np.asarray(self.t.T@(a.coupling@psi))
        self.bi=(self.t.T@a.coupling[:,inside]).tocsc()
        self.k=(self.hmap.T@h.stiffness@self.hmap+self.t.T@a.stiffness@self.t).tocsr()
        self.m=(self.hmap.T@h.mass@self.hmap+self.t.T@a.mass@self.t).tocsr()
        median=float(np.median(self.k.diagonal()[self.k.diagonal()>0]))
        self.scale_v=np.sqrt(median/self.cap);self.scale_i=np.sqrt(median/np.median(di.diagonal()))
        residual=float(np.linalg.norm(a.dielectric[inside]@psi)/max(np.linalg.norm(di.data)*np.linalg.norm(psi),1e-30))
        if residual>1e-12:raise ArithmeticError('Original electrostatic-basis residual criterion failed')
        self.report=dict(**self.coupling,host_nodes=self.nh,pzt_nodes=nb,electrical_inside_dofs=len(inside),
            capacitance_f=self.cap,host_volume_m3=h.volume_m3,pzt_volume_m3=a.volume_m3,quadrature=quadrature,
            electrical_basis='exact existing port + sparse interior fluctuations',full_consistent_mass=True,
            electrostatic_basis_residual=residual,dense_condensed_stiffness_constructed=False,
            defect_depth_m=getattr(host,'defect_depth_m',0.),defect_radius_m=getattr(host,'defect_radius_m',None),
            exact_y_symmetry=host.half_y,exact_x_even_voltage_projection=host.quarter_voltage,
            material_mirror_symmetry_verified=True,approximation=False,
            host_assembly='separate exact planar/thickness contractions',
            factorization='unchanged FP64 sparse harmonic port solve',
            tensor_host=self.host_tensor.report,tensor_pzt=self.body_tensor.report,
            initialization_s=time.perf_counter()-started)


def build_component(host,body,host_material,pzt_material,*,backend='structured',**kwargs):
    if backend not in ('structured','reference'):raise ValueError('Choose structured or retained reference explicitly')
    cls=StructuredDefectComponent if backend=='structured' else SparsePortDefectComponent
    return cls(host,body,host_material,pzt_material,**kwargs)
