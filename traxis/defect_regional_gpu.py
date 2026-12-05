"""Separate combined exact stiffness/mass adapter, unchanged time recurrence."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from .defect_structured_mass_gpu import StructuredMass,StructuredPlate,StructuredPolynomial
from .defect_regular_stencil import RegularDefectMechanical
from .defect_accelerated_gpu import CompactElectrical,SparseAction,CODE
from .defect_accelerated_time import coefficients,CODE as TIME_CODE

def selected_local_backend(cfg,mesh):
    return cfg.get('regional_operator',{}).get('local_mass',{}).get(mesh.get('id'),'regional-hybrid')

class RegionalMass(StructuredMass):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from .gpu_blocked_tensor_mass import BlockedTensorMassGPU
        self.owner.tensor=BlockedTensorMassGPU(self.reference.background,3)
        self.owner.report.update(tensor=self.owner.tensor.report,device_bytes=self.owner.bytes(),factor_bytes=self.owner.bytes(),shared_memory_PCR=True)
        self.report.update(device=self.owner.report,factor_bytes=self.owner.bytes(),shared_memory_PCR=True)

class RegionalPlate(StructuredPlate):
    def __init__(self,plate,cfg,resolution,*,native=True,budget_bytes=None,local_backend=None,cache=None,variant='sumfactor',blocked_tensor=None):
        import cupy as cp
        if variant not in ('csr','sumfactor'):raise ValueError('FP64 reference CSR or sum factorization required')
        blocked=cfg.get('regional_operator',{}).get('blocked_tensor',True) if blocked_tensor is None else blocked_tensor
        selected=local_backend or selected_local_backend(cfg,resolution);tick=time.perf_counter();self.cp=cp;self.native=native;self.n=plate.n;self.closed=False;self.children=[];self.options=dict(compact=True,tensor=True,mass_backend='structured',local_backend=selected,mechanical=variant,blocked_tensor=blocked)
        try:
            self.mass=(RegionalMass if blocked else StructuredMass)(plate,cfg,resolution,native=native,budget_bytes=budget_bytes,local_backend=selected,cache=cache);self.children.append(self.mass)
            self.mechanical=SparseAction(plate.k) if variant=='csr' else RegularDefectMechanical(plate,self.mass.reference,variant=variant,budget_bytes=budget_bytes);self.children.append(self.mechanical)
            self.electrical=CompactElectrical(plate,native=native,budget_bytes=budget_bytes);self.children.append(self.electrical);self.force=cp.empty((self.n,1),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force)
            cp.cuda.get_current_stream().synchronize()  # immutable assets ready before nonblocking graph use
            self.report=dict(options=self.options,mass=self.mass.report,mechanical=self.mechanical.report if hasattr(self.mechanical,'report') else dict(csr_bytes=self.mechanical.bytes),electrical=self.electrical.report,setup_s=time.perf_counter()-tick,FP64=True,no_implicit_fallback=True)
        except BaseException:self.close();raise

class RegionalPolynomial(StructuredPolynomial):
    """Constructor plumbing only; inherits all f000aa4 update methods."""
    def __init__(self,plate,partition,force,H,cfg,resolution,*,native=True,budget_bytes=None,local_backend=None,cache=None):
        import cupy as cp
        self.plate=plate;self.partition=partition;self.physical_force=np.asarray(force).copy();self.closed=False;self.projector=None;self.cp=cp;self.n=plate.n
        self.owner=RegionalPlate(plate,cfg,resolution,native=native,budget_bytes=budget_bytes,local_backend=local_backend,cache=cache)
        self.drive=cp.asarray(plate.grouped_mass.solve(force)[:,None],order='F');self.acceleration=cp.empty_like(self.drive);self.work=[self.acceleration];module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.result=module.get_function('recurrence');self.update=module.get_function('advance');self.subtract=cp.ElementwiseKernel('float64 a,float64 drive,raw float64 sample','float64 y','y=a-drive*sample[0];','regional_source64')
        self.H=H;self.method='fourth';self.coeff=coefficients('fourth');self.second=cp.empty_like(self.drive);self.v=cp.empty_like(self.drive);self.temp=cp.empty_like(self.drive);self.axpy=cp.ElementwiseKernel('float64 x,float64 y,float64 a,float64 b','float64 z','z=a*x+b*y;','regional_filter64');self.owner.apply(self.drive,self.second);cp.multiply(self.second,self.coeff[-1],out=self.v);self.axpy(self.drive,self.v,1.,-H*H,self.drive)
        mod=cp.RawModule(code=TIME_CODE,options=('--std=c++11','--fmad=false'));self.update_polynomial=mod.get_function('fourth_step');self.out_polynomial=mod.get_function('fourth_out');self.time_fingerprint=hashlib.sha256(Path(__file__).read_bytes()+json.dumps(dict(H_s=H,resolution=resolution,options=self.owner.options),sort_keys=True).encode()).hexdigest()

class RegionalScientificExecution:
    def __new__(cls,plate,partition,H,source,amplitudes,stability,*,configuration,resolution,temporal_receipt,local_backend=None,cache=None,**kwargs):
        from .defect_accelerated_recording import AcceleratedScientificExecution
        from .defect_targeted_gpu import stability_decision
        op=RegionalPolynomial(plate,partition,plate.drive_force(amplitudes),H,configuration,resolution,native=kwargs.get('native',True),budget_bytes=kwargs.get('budget_bytes'),local_backend=local_backend,cache=cache)
        try:
            decision=stability_decision(H,stability,temporal_receipt,inverse_error=op.owner.mass.report['inverse_energy_error_bound']);translated=dict(stability,physical_reference_certificate=stability,integrator_decision=decision,safe_lts2_coarse_cutoff_s=np.sqrt(decision['threshold']/(stability['lambda_upper_s2']*(1+decision['mass_solve_allowance_relative']))),executor_guard_is_polynomial_not_LF2=True)
            return AcceleratedScientificExecution(plate,partition,H,source,amplitudes,translated,prepared_operator=op,features=op.owner.options,**kwargs)
        except BaseException:op.close();raise
