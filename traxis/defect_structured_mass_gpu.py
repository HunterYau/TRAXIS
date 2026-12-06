"""Separate complete-plate adapter; existing physics/integrator inherited.

Only setup plumbing selects tensor/patch mass. Sparse mechanical/electrical
actions, all physical states and original fourth-order update methods remain.
"""
import hashlib,time,json
from pathlib import Path
import numpy as np
from .defect_accelerated_gpu import AcceleratedPlate,SharedCartesianMass,SparseAction,CompactElectrical,CODE
from .defect_accelerated_time import PolynomialUniform,coefficients,CODE as TIME_CODE

class StructuredMass(SharedCartesianMass):
    def __init__(self,plate,cfg,resolution,*,native=True,budget_bytes=None,local_backend='regional-hybrid',cache=None):
        if not native:raise ValueError('Explicit native graph-compatible backend required; retain reference for other execution')
        from .defect_capacitance_mass import from_plate
        from .gpu_defect_capacitance_mass import CapacitanceMassGPU
        tick=time.perf_counter();reference=from_plate(plate,cfg,resolution,max_setup_bytes=cfg.get('host_budget_bytes'));self.reference=reference
        super().__init__(plate,native=True,budget_bytes=budget_bytes,leaf_factory=lambda leaf,nrhs,**kw:(getattr(plate,'capacitance_mass_factory',None) or CapacitanceMassGPU)(reference,nrhs,budget_bytes=budget_bytes,local_backend=local_backend,split=True,split_local=False,cache=cache,reflection_factory=getattr(plate,'reflection_factor_factory',None)))
        self.report.update(algorithm='tensor background + full patch mass condensation',reference=reference.report,device=self.owner.report,inverse_energy_error_bound=self.owner.report['inverse_energy_error_bound'],setup_s=time.perf_counter()-tick)

class StructuredPlate(AcceleratedPlate):
    def __init__(self,plate,cfg,resolution,*,native=True,budget_bytes=None,local_backend='regional-hybrid',cache=None):
        import cupy as cp
        tick=time.perf_counter();self.cp=cp;self.native=native;self.n=plate.n;self.closed=False;self.children=[];self.options=dict(compact=True,tensor=False,mass_backend='structured',local_backend=local_backend)
        try:
            self.mechanical=SparseAction(plate.k);self.children.append(self.mechanical);self.mass=StructuredMass(plate,cfg,resolution,native=native,budget_bytes=budget_bytes,local_backend=local_backend,cache=cache);self.children.append(self.mass);self.electrical=CompactElectrical(plate,native=native,budget_bytes=budget_bytes);self.children.append(self.electrical);self.force=cp.empty((self.n,1),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force);self.report=dict(options=self.options,mass=self.mass.report,electrical=self.electrical.report,mechanical_csr_bytes=self.mechanical.bytes,setup_s=time.perf_counter()-tick,FP64=True,no_implicit_fallback=True)
        except BaseException:self.close();raise

class StructuredPolynomial(PolynomialUniform):
    """Constructor only. _forces/apply/advance are the original methods."""
    def __init__(self,plate,partition,force,H,cfg,resolution,*,native=True,budget_bytes=None,local_backend='regional-hybrid',cache=None):
        import cupy as cp
        self.plate=plate;self.partition=partition;self.physical_force=np.asarray(force).copy();self.closed=False;self.projector=None;self.cp=cp;self.n=plate.n;self.owner=StructuredPlate(plate,cfg,resolution,native=native,budget_bytes=budget_bytes,local_backend=local_backend,cache=cache)
        self.drive=cp.asarray(plate.grouped_mass.solve(force)[:,None],order='F');self.acceleration=cp.empty_like(self.drive);self.work=[self.acceleration];module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.result=module.get_function('recurrence');self.update=module.get_function('advance');self.subtract=cp.ElementwiseKernel('float64 a,float64 drive,raw float64 sample','float64 y','y=a-drive*sample[0];','structured_mass_source64')
        self.H=H;self.method='fourth';self.coeff=coefficients('fourth');self.second=cp.empty_like(self.drive);self.v=cp.empty_like(self.drive);self.temp=cp.empty_like(self.drive);self.axpy=cp.ElementwiseKernel('float64 x,float64 y,float64 a,float64 b','float64 z','z=a*x+b*y;','structured_mass_filter64');self.owner.apply(self.drive,self.second);cp.multiply(self.second,self.coeff[-1],out=self.v);self.axpy(self.drive,self.v,1.,-H*H,self.drive)
        time_module=cp.RawModule(code=TIME_CODE,options=('--std=c++11','--fmad=false'));self.update_polynomial=time_module.get_function('fourth_step');self.out_polynomial=time_module.get_function('fourth_out');self.time_fingerprint=hashlib.sha256(Path(__file__).read_bytes()+json.dumps(dict(H_s=H,mesh=resolution,local_backend=local_backend),sort_keys=True).encode()).hexdigest()

class StructuredScientificExecution:
    def __new__(cls,plate,partition,H,source,amplitudes,stability,*,configuration,resolution,temporal_receipt,local_backend='regional-hybrid',cache=None,**kwargs):
        from .defect_accelerated_recording import AcceleratedScientificExecution
        from .defect_targeted_gpu import stability_decision
        op=StructuredPolynomial(plate,partition,plate.drive_force(amplitudes),H,configuration,resolution,native=kwargs.get('native',True),budget_bytes=kwargs.get('budget_bytes'),local_backend=local_backend,cache=cache)
        try:
            d=stability_decision(H,stability,temporal_receipt,inverse_error=op.owner.mass.report['inverse_energy_error_bound']);translated=dict(stability,physical_reference_certificate=stability,integrator_decision=d,safe_lts2_coarse_cutoff_s=np.sqrt(d['threshold']/(stability['lambda_upper_s2']*(1+d['mass_solve_allowance_relative']))),executor_guard_is_polynomial_not_LF2=True)
            return AcceleratedScientificExecution(plate,partition,H,source,amplitudes,translated,prepared_operator=op,features=dict(mass_algorithm='structured exact background and retained patches',local_backend=local_backend),**kwargs)
        except BaseException:op.close();raise
