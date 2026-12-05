"""Separate measured-tolerance research adapter; no existing solver edits.

Same physical consistent mass and fixed symmetric iteration, in FP64. The
only approximation is the explicitly reported inverse polynomial truncation.
Not a default launch backend. Graph execution uses the existing integrator.
"""
import hashlib,time
from pathlib import Path
import numpy as np
from .defect_accelerated_gpu import AcceleratedPlate,EquivalentUniformLF2,CompactElectrical,SparseAction,CODE
from .defect_accelerated_time import PolynomialUniform,coefficients,CODE as TIME_CODE
from .defect_controlled_mass import GroupedControlledMass

class TargetedPlate(AcceleratedPlate):
    def __init__(self,plate,*,tolerance=1e-10,cache=None,native=True,budget_bytes=None,fused=False):
        import cupy as cp
        tick=time.perf_counter();self.cp=cp;self.native=native;self.n=plate.n;self.closed=False;self.children=[];self.options=dict(compact=True,tensor=False,consistent_mass=True,inverse_tolerance=tolerance,fused_mass_rows=fused)
        try:
            self.mechanical=SparseAction(plate.k);self.children.append(self.mechanical)
            self.mass=GroupedControlledMass(plate,tolerance=tolerance,cache=cache,native=native,budget_bytes=budget_bytes,fused=fused);self.children.append(self.mass)
            self.electrical=CompactElectrical(plate,native=native,budget_bytes=budget_bytes);self.children.append(self.electrical)
            self.force=cp.empty((self.n,1),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force)
            self.report=dict(options=self.options,mass=self.mass.report,electrical=self.electrical.report,mechanical_csr_bytes=self.mechanical.bytes,setup_s=time.perf_counter()-tick,fp64=True,no_implicit_fallback=True)
        except BaseException:self.close();raise

class TargetedUniform(EquivalentUniformLF2):
    def __init__(self,plate,partition,force,*,tolerance=1e-10,cache=None,native=True,budget_bytes=None,fused=False):
        import cupy as cp
        self.plate=plate;self.partition=partition;self.physical_force=np.asarray(force).copy();self.closed=False;self.projector=None;self.cp=cp;self.n=plate.n
        self.owner=TargetedPlate(plate,tolerance=tolerance,cache=cache,native=native,budget_bytes=budget_bytes,fused=fused)
        self.drive=cp.asarray(plate.grouped_mass.solve(force)[:,None],order='F');self.acceleration=cp.empty_like(self.drive);self.work=[self.acceleration]
        module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.result=module.get_function('recurrence');self.update=module.get_function('advance')
        self.subtract=cp.ElementwiseKernel('float64 a,float64 drive,raw float64 sample','float64 y','y=a-drive*sample[0];','targeted_lf2_source64')

class TargetedPolynomial(PolynomialUniform):
    def __init__(self,plate,partition,force,H,*,method='fourth',stages=3,nu=.05,**kwargs):
        TargetedUniform.__init__(self,plate,partition,force,**kwargs)
        self.H=H;self.method=method;self.coeff=coefficients(method,stages,nu);cp=self.cp
        self.second=cp.empty_like(self.drive);self.v=cp.empty_like(self.drive);self.temp=cp.empty_like(self.drive)
        self.axpy=cp.ElementwiseKernel('float64 x,float64 y,float64 a,float64 b','float64 z','z=a*x+b*y;','targeted_filter_axpy64')
        self.owner.apply(self.drive,self.second);cp.multiply(self.second,self.coeff[-1],out=self.v)
        for c in self.coeff[-2::-1]:self.owner.apply(self.v,self.temp);self.axpy(self.temp,self.second,H*H,c,self.v)
        self.axpy(self.drive,self.v,1.,-H*H,self.drive)
        module=cp.RawModule(code=TIME_CODE,options=('--std=c++11','--fmad=false'));self.update_polynomial=module.get_function('fourth_step');self.out_polynomial=module.get_function('fourth_out')
        self.time_fingerprint=hashlib.sha256(Path(__file__).read_bytes()+repr((method,stages,nu,H,kwargs.get('tolerance',1e-10))).encode()).hexdigest()

def stability_decision(H,certificate,receipt,*,inverse_error,method='fourth',stages=3,nu=.05):
    """Same connected stability interval, inflated by ACTUAL solve bound.

Exact leaf block congruences preserve a relative inverse-energy inequality;
the global bound is the maximum fixed polynomial block error, not a sum.
Additional FP64 allowance is retained. No automatic step reduction.
"""
    from .defect_accelerated_time import accepted_step,scalar_cutoff
    if not 0<=inverse_error<=1e-8:raise ValueError('Unqualified mass inverse tolerance')
    result=accepted_step(H,certificate,receipt,method=method,stages=stages,nu=nu)
    score=H*H*certificate['lambda_upper_s2']*(1+inverse_error+2e-12)
    if score>=scalar_cutoff(method,stages,nu):raise ArithmeticError('STABILITY FAILED: controlled mass inflation exceeds connected theoretical cutoff; no propagation')
    return dict(result,score=score,mass_solve_allowance_relative=inverse_error+2e-12,controlled_inverse_experimental=True)

class TargetedScientificExecution:
    """Factory returning the unchanged journal/checkpoint/field executor.

The independently checked adapter is supplied through its existing public
prepared_operator hook. No recorder, integration or physics monkey-patching.
"""
    def __new__(cls,plate,partition,H,source,amplitudes,stability,*,temporal_receipt,tolerance=1e-10,fused=False,cache=None,method='fourth',stages=2,nu=.05,**kwargs):
        from .defect_accelerated_recording import AcceleratedScientificExecution
        if method!='fourth':raise ValueError('Only the qualified plain fourth-order targeted profile is selectable')
        op=TargetedPolynomial(plate,partition,plate.drive_force(amplitudes),H,method=method,stages=stages,nu=nu,tolerance=tolerance,fused=fused,cache=cache,native=kwargs.get('native',True),budget_bytes=kwargs.get('budget_bytes'))
        try:
            decision=stability_decision(H,stability,temporal_receipt,inverse_error=op.owner.mass.report['inverse_energy_error_bound'],method=method,stages=stages,nu=nu)
            translated=dict(stability,physical_reference_certificate=stability,integrator_decision=decision,safe_lts2_coarse_cutoff_s=np.sqrt(decision['threshold']/(stability['lambda_upper_s2']*(1+decision['mass_solve_allowance_relative']))),executor_guard_is_polynomial_not_LF2=True)
            return AcceleratedScientificExecution(plate,partition,H,source,amplitudes,translated,prepared_operator=op,features=dict(targeted_inverse_tolerance=tolerance,fused_mass_rows=fused),**kwargs)
        except BaseException:op.close();raise
