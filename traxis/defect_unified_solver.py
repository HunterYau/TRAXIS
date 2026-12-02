"""Opt-in unified electromechanical defect operator and component executor.

No production defaults or existing integration routines are changed. Assembly
and geometry remain the supplied validated model's responsibility. This path
joins the previously separate exact/CMS/HP, GPU, electrode, broadband and time
options. A component certificate must not be used as plate authorization.
"""
from dataclasses import dataclass
import time,json
from pathlib import Path
import numpy as np
from scipy import sparse
from .fine_pzt_reduction_research import FineCoupledCMS,ProjectedExactComponent,basis_cache_key
from .grouped_component_mass_research import group_leaf_inverses
from .defect_dynamic_transient import CausalCondensedComponent
from .local_time import lf2_step,polyphase_reconstruct


@dataclass(frozen=True)
class DefectOptions:
    pzt_modes: bool=False
    thickness_degree: object=None
    dynamic_condensation: bool=False
    native_gpu: bool=True
    precision: str='FP64'


def guard_basis_cache(model,cache):
    """A mismatched study must never overwrite a previous basis archive."""
    if cache is None:return
    path=Path(cache);meta=path.with_suffix('.json');data=path.with_suffix('.npz')
    if not meta.exists() and not data.exists():return
    if not meta.exists() or not data.exists():raise ValueError('Incomplete existing basis cache; choose a new path')
    free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1])
    allowed=np.flatnonzero(np.asarray(abs(model.t[:,free]).sum(axis=1)).ravel()>1e-14)
    key=basis_cache_key(model,allowed,dict(degree=4,modes=8,shifts=[0.,100000.,250000.],tolerance=1e-9,full_static=True))
    if json.loads(meta.read_bytes()).get('fingerprint')!=key:
        raise ValueError('Existing basis has a different input/source fingerprint; preserve it and choose a new cache path')


class UnifiedDefectSolver:
    def __init__(self,model,options=DefectOptions(),*,basis_cache=None):
        tick=time.perf_counter()
        if options.precision!='FP64':raise ValueError('Reference precision must be preserved')
        if options.thickness_degree not in (None,7):raise ValueError('Only qualified narrow HP7 can be selected here')
        if options.dynamic_condensation and not options.pzt_modes:raise ValueError('Causal adapter requires the existing mass-lifted PZT basis')
        self.model=model;self.options=options;self.plate=None
        if options.pzt_modes:
            guard_basis_cache(model,basis_cache)
            op=FineCoupledCMS(model,full_static=True,host_degree=options.thickness_degree,cache=basis_cache)
            self.original_cms=op
            if options.dynamic_condensation:op=CausalCondensedComponent(op)
            self.cpu=op;self.projection=op.r;self.g=np.asarray(op.r.T@model.g);self.cap=model.cap
            self.grouped_mass=group_leaf_inverses(op.mass.parts,op.mass.columns,op.mass.nh)
            self.nh=op.mass.nh
        else:
            self.cpu=ProjectedExactComponent(model,host_degree=options.thickness_degree);self.projection=self.cpu.r
            self.g=self.cpu.g;self.cap=model.cap;self.nh=self.cpu.n
            self.grouped_mass=group_leaf_inverses(self.cpu.mass,self.cpu.columns,self.cpu.n)
        self.n=self.cpu.n;self.observation=self.g/self.cap;self.device=None;self._certificates={}
        if options.pzt_modes:
            # Exact mass-orthogonal congruence already established by the basis
            # constructor. Avoid R.T @ M @ R on its large dense modal columns.
            base=self.original_cms
            host_mass=base.hm+base.contact.T@sparse.csr_matrix(base.basis.surface_mass)@base.contact
            self.m=sparse.block_diag([host_mass,sparse.eye(base.basis.nr)],format='csc')
        else:self.m=(self.projection.T@model.m@self.projection).tocsc()
        self.report=dict(options=vars(options),mechanical_dofs=self.n,preprocessing_s=time.perf_counter()-tick,
            retained=dict(sparse_mechanical=True,full_interior_electrical=True,consistent_mass=True,
                exact_region_leaf_inverse=True,cartesian_batching=True,original_interface=True,
                original_defect_geometry=True,full_electrode_voltage=True,fp64=True,
                broadband='existing exact discrete polyphase reconstruction',time_stepper='unchanged local_time.lf2_step'),
            production_default=False,full_plate_qualified=False)

    @classmethod
    def from_plate(cls,plate,*,native_gpu=True):
        """Same frontend for the complete multi-transducer defect assembly.

        Approximate local modes are intentionally not silently transplanted
        from a quarter-coupon basis into a different plate/port layout.
        """
        from .defect_plate_unified import UnifiedDefectivePlate
        if not isinstance(plate,UnifiedDefectivePlate):raise TypeError('Verified coupled plate assembly required')
        out=cls.__new__(cls);out.plate=plate;out.model=plate;out.options=DefectOptions(native_gpu=native_gpu);out.cpu=plate
        out.projection=sparse.eye(plate.n,format='csr');out.g=plate.g;out.cap=plate.cap
        out.grouped_mass=plate.grouped_mass;out.nh=out.n=plate.n;out.observation=sparse.diags(1/plate.cap)@plate.g.T
        out.device=None;out._certificates={};out.m=plate.m
        out.report=dict(plate.report,frontend='UnifiedDefectSolver',production_default=False,full_plate_qualified=False,
            retained=dict(full_multi_pzt_backreaction=True,physical_electrode_drives=True,sparse_pzt=True,
                full_electrical=True,consistent_mass=True,electrical_batching=True,cartesian_batching=True,
                native_gpu_graphs=True,original_lf2=True,original_broadband=True),approximate_component_modes_disabled=True)
        return out

    def inverse_mass(self,rhs):
        if self.nh==self.n:return self.grouped_mass.solve(rhs)
        return np.concatenate([self.grouped_mass.solve(rhs[:self.nh]),rhs[self.nh:]])

    def stiffness(self,x):
        if self.plate is not None:return self.plate.stiffness(x)
        if not self.options.pzt_modes and x.ndim==2:
            op=self.cpu
            return op.k@x+op.bi@op.electrical.solve(op.bi.T@x)+op.g[:,None]*(op.g@x)[None,:]/op.cap
        return self.cpu.stiffness(x)

    def action(self,x):return self.inverse_mass(self.stiffness(x))

    def voltage(self,x):
        if self.plate is not None and self.plate.driven:raise ValueError('Use component_electrode_trace or plate.voltage with actual driven values')
        return self.observation@x

    def device_operator(self):
        if self.device is not None and self.device.closed:self.device=None
        if self.device is not None:return self.device
        if self.plate is not None:
            self.device=self.plate.device_operator(native=self.options.native_gpu)
            return self.device
        if self.options.dynamic_condensation:
            from .gpu_defect_dynamic_transient import DeviceCausalCondensed
            self.device=DeviceCausalCondensed(self.cpu,native=self.options.native_gpu)
        elif self.options.pzt_modes:
            from .gpu_defect_cms_research import DeviceCMS
            from .grouped_component_mass_research import attach_grouped_cms_mass
            self.device=DeviceCMS(self.cpu,native=self.options.native_gpu);attach_grouped_cms_mass(self.device,self.cpu.mass)
        else:
            from .grouped_component_mass_research import grouped_device_exact
            self.device=grouped_device_exact(self.cpu,native=self.options.native_gpu)
        return self.device

    def validate_partition(self,fine,load):
        fine=np.asarray(fine);load=np.asarray(load)
        if fine.dtype!=np.dtype(bool):raise ValueError('An explicit boolean region mask is required')
        if fine.shape!=(self.n,) or load.shape!=(self.n,):raise ValueError('Matching region/source required')
        coo=self.m.tocoo();cross=fine[coo.row]!=fine[coo.col];diag=self.m.diagonal()
        scaled=coo.data[cross]/np.sqrt(diag[coo.row[cross]]*diag[coo.col[cross]])
        if np.max(abs(scaled),initial=0.)>2e-11:raise ValueError('LTS partition cuts a consistent-mass block')
        if np.linalg.norm(load[~fine])>2e-12*max(np.linalg.norm(load),1e-300):raise ValueError('Existing LF2 source must lie wholly in fine partition')
        return fine

    def component_certificate(self,dt,fine,ratio=1,method='lf2'):
        if self.n>1600:raise ValueError('Dense numerical stability certificate is component-only')
        key=(float(dt),ratio,method,np.asarray(fine,dtype=bool).tobytes())
        if key in self._certificates:return dict(self._certificates[key],cache_reused=True)
        from scipy.linalg import eigvalsh
        identity=np.eye(self.n);a=self.action(identity);local=lambda x:a@(x*fine[:,None])
        if method=='lf2':
            b=identity-lf2_step(identity,identity,dt,ratio,lambda x:a@x,local,fine,0.,lambda t:0.,0.)
        elif method=='fourth' and ratio==1:b=dt*dt*a-dt**4/12*(a@a)
        elif method in ('me4','cheb4'):
            if self.n>650:raise ValueError('Retained fourth-order LTS component implementation is bounded to 650 DOFs')
            from .fourth_lts_research import me4_step,cheb4_step
            fn=me4_step if method=='me4' else cheb4_step
            b=identity-fn(identity,identity,dt,ratio,lambda x:a@x,local,np.zeros_like(identity),np.zeros_like(identity))
        else:raise ValueError('Unsupported selectable integration configuration')
        m=self.m.toarray();mb=m@b
        asym=np.linalg.norm(mb-mb.T)/max(np.linalg.norm(mb),1e-300)
        if asym>2e-8:raise ArithmeticError('Effective LTS operator lost mass-weighted symmetry')
        values=eigvalsh((mb+mb.T)/2,m)
        if values[0]<=0 or values[-1]>=4:raise ArithmeticError('Requested component step exceeds theoretical effective cutoff')
        result=dict(method=method,ratio=ratio,effective_min=float(values[0]),effective_max=float(values[-1]),weighted_symmetry=asym)
        self._certificates[key]=result
        return dict(result,cache_reused=False)

    def component_trace(self,load,source,dt,steps,*,fine=None,ratio=1,method='lf2',source_second=None):
        """Small regression executor using the existing integrator verbatim."""
        if self.n>1600 or not 1<=steps<=200000:raise ValueError('Time marching here is component-only, <=1600 DOFs')
        fine=self.validate_partition(np.ones(self.n,bool) if fine is None else fine,load)
        if not np.isfinite(dt) or dt<=0:raise ValueError('Positive step required')
        certificate=self.component_certificate(dt,fine,ratio,method)
        if method!='lf2' and source_second is None:raise ValueError('Fourth order requires the actual source second derivative')
        acceleration=self.inverse_mass(load);u=np.zeros(self.n);old=u.copy()
        trace=np.zeros((steps+1,) if self.plate is None else (steps+1,len(self.plate.maps)))
        action=self.action;local=lambda x:action(x*fine);tick=time.perf_counter()
        for j in range(steps):
            if method=='lf2':new=lf2_step(old,u,dt,ratio,action,local,fine,acceleration,source,j*dt)
            elif method=='fourth':
                from .time_workload_research import fourth_order_step
                new=fourth_order_step(old,u,dt,action,acceleration*source(j*dt),acceleration*source_second(j*dt))
            else:
                from .fourth_lts_research import me4_step,cheb4_step
                fn=me4_step if method=='me4' else cheb4_step
                new=fn(old,u,dt,ratio,action,local,acceleration*source(j*dt),acceleration*source_second(j*dt))
            old,u=u,new;trace[j+1]=self.voltage(u)
        return trace,dict(execution_s=time.perf_counter()-tick,steps=steps,dt_s=dt,stability=certificate,
            preprocessing_s=self.report['preprocessing_s'],full_plate_simulation=False)

    broadband_reconstruct=staticmethod(polyphase_reconstruct)

    def component_trace_gpu(self,load,source,H,steps,*,ratio=2,fused=True,tile=16):
        from .gpu_defect_lts_runtime import component_modal_trace
        return component_modal_trace(self,load,source,H,steps,ratio,fused=fused,tile=tile)

    def component_broadband_gpu(self,load,fine_sources,H,*,ratio=1):
        """Propagate one kernel per input phase, then reuse for all frequencies.

        The mechanical load, receiver, electrode conditions, geometry, time
        step and operator must be identical across the supplied input cases.
        A frequency-dependent Lamb boundary profile is a different load and
        cannot be reconstructed from one such scalar-input kernel bank.
        """
        sources=np.asarray(fine_sources)
        if sources.ndim!=2 or sources.dtype!=np.float64 or not np.isfinite(sources).all() or np.any(sources[:,0]!=0):
            raise ValueError('Finite, zero-start FP64 source histories required')
        if type(ratio) is not int or not 1<=ratio<=16 or (sources.shape[1]-1)%ratio:raise ValueError('Fine input grid must match LF2 ratio')
        steps=(sources.shape[1]-1)//ratio;h=H/ratio;kernels=[];reports=[]
        for phase in range(ratio):
            def impulse(t,index=phase+1):return 1. if abs(t/h-index)<1e-7 else 0.
            v,r=self.component_trace_gpu(load,impulse,H,steps,ratio=ratio)
            kernels.append(v[:,None]);reports.append(r)
        kernels=np.stack(kernels)
        output=np.stack([self.broadband_reconstruct(kernels,s)[:,0] for s in sources])
        return output,dict(kernel_propagations=ratio,input_cases=len(sources),phase_kernels=reports,
            exact_discrete_superposition=True,voltage_or_phase_fitting=False,component_only=True)

    def component_electrode_trace(self,source,dt,steps):
        if self.plate is None:raise ValueError('Physical electrode inputs require the complete plate assembly')
        return self.plate.component_trace(source,dt,steps)

    def close(self):
        if self.device is not None:self.device.close();self.device=None
