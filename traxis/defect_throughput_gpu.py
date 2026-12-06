"""Separate exact throughput adapter. Original time update methods inherited."""
import numpy as np
from .defect_regional_gpu import RegionalPolynomial


class ThroughputPolynomial(RegionalPolynomial):
    def __init__(self,plate,*args,**kwargs):
        from .gpu_batched_reflection import ProjectedReflectionFactor
        from .gpu_coalesced_tensor_mass import CoalescedTensorMassGPU
        flags=getattr(plate,'throughput_options',dict(layout=True,projection=True))
        from .gpu_sparse_lift_mass import SparseLiftMassGPU
        absent=object();previous_mass=getattr(plate,'capacitance_mass_factory',absent)
        from functools import partial
        plate.capacitance_mass_factory=partial(SparseLiftMassGPU,min_sparse_dofs=flags.get('sparse_min_dofs',0)) if flags.get('sparse_lift',False) else None
        previous=getattr(plate,'reflection_factor_factory',absent)
        plate.reflection_factor_factory=ProjectedReflectionFactor if flags.get('projection') else None
        try:super().__init__(plate,*args,**kwargs)
        finally:
            if previous_mass is absent:del plate.capacitance_mass_factory
            else:plate.capacitance_mass_factory=previous_mass
            if previous is absent:del plate.reflection_factor_factory
            else:plate.reflection_factor_factory=previous
        mass=self.owner.mass;selected=flags.get('layout',True) and (mass.reference.background.n>=100000 or flags.get('force_layout',False))
        if selected:mass.owner.tensor=CoalescedTensorMassGPU(mass.reference.background,3)
        import hashlib
        self.owner.options['throughput']=dict(flags,layout_selected=bool(selected))
        self.time_fingerprint=hashlib.sha256((self.time_fingerprint+repr(self.owner.options['throughput'])).encode()).hexdigest()
        local_factors=[f for patch in mass.owner.factors for f in getattr(getattr(patch,'owner',patch),'factors',[])]
        self.owner.report['throughput']=dict(layout_selected=bool(selected),projection_requested=bool(flags.get('projection')),projection_selected=any(isinstance(f,ProjectedReflectionFactor) for f in local_factors),sparse_lift_selected=bool(mass.owner.report.get('sparse_mass_lifts',False)),precision='FP64',physical_time_methods_unchanged=True)
        self.owner.report['mass']['device']['tensor']=mass.owner.tensor.report
        self.owner.report['mass']['device']['device_bytes']=mass.owner.bytes()
        self.owner.report['mass']['device']['factor_bytes']=mass.owner.bytes()
        mass.report['factor_bytes']=mass.owner.bytes()


class ThroughputScientificExecution:
    def __new__(cls,plate,partition,H,source,amplitudes,stability,*,configuration,resolution,temporal_receipt,local_backend=None,cache=None,**kwargs):
        from .defect_accelerated_recording import AcceleratedScientificExecution
        from .defect_targeted_gpu import stability_decision
        if 'throughput' in configuration:plate.throughput_options=dict(dict(layout=True,projection=True),**getattr(plate,'throughput_options',{})) | configuration['throughput']
        op=ThroughputPolynomial(plate,partition,plate.drive_force(amplitudes),H,configuration,resolution,native=kwargs.get('native',True),budget_bytes=kwargs.get('budget_bytes'),local_backend=local_backend,cache=cache)
        try:
            decision=stability_decision(H,stability,temporal_receipt,inverse_error=op.owner.mass.report['inverse_energy_error_bound']);translated=dict(stability,physical_reference_certificate=stability,integrator_decision=decision,safe_lts2_coarse_cutoff_s=np.sqrt(decision['threshold']/(stability['lambda_upper_s2']*(1+decision['mass_solve_allowance_relative']))),executor_guard_is_polynomial_not_LF2=True)
            engine=AcceleratedScientificExecution(plate,partition,H,source,amplitudes,translated,prepared_operator=op,features=op.owner.options,**kwargs)
            if configuration.get('throughput',{}).get('async_snapshots',False):
                from .defect_async_snapshots import PinnedSnapshots
                engine.snapshot_callback=PinnedSnapshots(engine.stream,plate.n)
            return engine
        except BaseException:op.close();raise
