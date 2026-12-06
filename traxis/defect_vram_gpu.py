"""Opt-in memory/work tradeoff adapter; original integration is inherited."""
import hashlib
import numpy as np
from .defect_throughput_gpu import ThroughputPolynomial
from .defect_accelerated_gpu import CompactElectrical


class ResidentElectrical(CompactElectrical):
    def __init__(self,plate,*,budget_bytes=None):
        from .gpu_resident_dielectric import ResidentSeparatedDielectric
        super().__init__(plate,native=True,budget_bytes=budget_bytes)
        old=self.electric
        try:
            nx=plate.electrical.lookup.shape[0]
            self.electric=ResidentSeparatedDielectric(plate.electrical,self.count,
                batched=False,split_rhs=nx<=1024,budget_bytes=budget_bytes)
            self.report.update(resident_dielectric=self.electric.report,
                original_sparse_factor_bytes=old.report['factor_bytes'])
        except BaseException:old.close();raise
        old.close()


class ResidentPolynomial(ThroughputPolynomial):
    def __init__(self,plate,*args,**kwargs):
        super().__init__(plate,*args,**kwargs)
        try:
            old=self.owner.electrical
            new=ResidentElectrical(plate,budget_bytes=kwargs.get('budget_bytes'))
            self.owner.children[self.owner.children.index(old)]=new
            self.owner.electrical=new;old.close()
            # Recompute the original forcing filter with the selected owner.
            # This is the same polynomial, physical load and FP64 arithmetic.
            self.drive[:]=self.cp.asarray(plate.grouped_mass.solve(self.physical_force)[:,None],order='F')
            self.owner.apply(self.drive,self.second)
            self.cp.multiply(self.second,self.coeff[-1],out=self.v)
            self.axpy(self.drive,self.v,1.,-self.H*self.H,self.drive)
            self.owner.report['electrical']=new.report
            self.owner.options['resident_dielectric']=True
            self.owner.report['vram_profile']='resident electrical + retained throughput methods'
            self.time_fingerprint=hashlib.sha256((self.time_fingerprint+'resident-planar-electrical-v1').encode()).hexdigest()
        except BaseException:self.close();raise


class ResidentScientificExecution:
    def __new__(cls,plate,partition,H,source,amplitudes,stability,*,configuration,resolution,temporal_receipt,local_backend=None,cache=None,**kwargs):
        from .defect_accelerated_recording import AcceleratedScientificExecution
        from .defect_targeted_gpu import stability_decision
        plate.throughput_options=dict(configuration.get('throughput',getattr(plate,'throughput_options',{})))
        op=ResidentPolynomial(plate,partition,plate.drive_force(amplitudes),H,
            configuration,resolution,native=kwargs.get('native',True),
            budget_bytes=kwargs.get('budget_bytes'),local_backend=local_backend,cache=cache)
        try:
            d=stability_decision(H,stability,temporal_receipt,inverse_error=op.owner.mass.report['inverse_energy_error_bound'])
            translated=dict(stability,physical_reference_certificate=stability,
                integrator_decision=d,safe_lts2_coarse_cutoff_s=np.sqrt(d['threshold']/(stability['lambda_upper_s2']*(1+d['mass_solve_allowance_relative']))),executor_guard_is_polynomial_not_LF2=True)
            return AcceleratedScientificExecution(plate,partition,H,source,amplitudes,
                translated,prepared_operator=op,features=op.owner.options,**kwargs)
        except BaseException:op.close();raise
