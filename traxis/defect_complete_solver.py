"""Unified full-domain frontend: exact assembly, mass partition and execution.

The 7100bcf component frontend and every reference solver remain available.
No approximation or production-setting change is introduced by this frontend.
"""
from .defect_unified_solver import UnifiedDefectSolver
from .defect_complete_layout import CompleteDefectivePlate
from .defect_mass_orthogonal_lts import MassOrthogonalPartition,element_stability


class CompleteDefectSolver(UnifiedDefectSolver):
    @classmethod
    def from_plate(cls,plate,*,native_gpu=True):
        if not isinstance(plate,CompleteDefectivePlate):raise TypeError('Complete conforming layout assembly required')
        out=super().from_plate(plate,native_gpu=native_gpu);out.partitions={};out.stability_result=None
        out.report.update(frontend='CompleteDefectSolver',complete_layout_contact_verified=True,
            exact_formulation=True,original_lf2_retained=True,full_system_accuracy_validated=False)
        return out

    def spatial_partition(self,*,fine=None,boxes=(),edge_width_m=0.):
        fine=self.plate.fine_columns(boxes,edge_width_m) if fine is None else fine
        key=fine.tobytes()
        if key not in self.partitions:self.partitions[key]=MassOrthogonalPartition(self.plate,fine)
        return self.partitions[key]

    def stability_bounds(self):
        if self.stability_result is None:self.stability_result=element_stability(self.plate)
        return dict(self.stability_result)

    def execution(self,H,source,amplitudes,*,partition=None,ratio=2,operator=None):
        from .defect_fullplate_runtime import ExactPlateExecution
        import numpy as np
        if partition is None:partition=self.spatial_partition(fine=np.ones(self.n,bool)) if ratio==1 else self.spatial_partition()
        return ExactPlateExecution(self.plate,partition,H,source,amplitudes,
            self.stability_bounds(),ratio=ratio,native=self.options.native_gpu,operator=operator)
