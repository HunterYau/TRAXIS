"""Separate tensor-mass owner for the ORIGINAL mass-compatible LF2(2).

No LTS formula or projector change. This completes the missing owner plumbing
for component cost/equivalence investigation, not a new production profile.
"""
import numpy as np
from .gpu_defect_complete import DeviceSpatialLF2,DeviceRieszPartition
from .defect_structured_mass_gpu import StructuredPlate

class TensorSpatialLF2(DeviceSpatialLF2):
    def __init__(self,plate,partition,force,cfg,resolution,*,cache=None):
        self.plate=plate;self.partition=partition;self.closed=False;self.physical_force=np.asarray(force).copy();self.n=plate.n
        self.owner=StructuredPlate(plate,cfg,resolution,cache=cache);self.cp=self.owner.cp;cp=self.cp
        try:
            self.projector=DeviceRieszPartition(partition,native=True)
            a,self.source_closure=partition.check_force(force);self.drive=cp.asarray(a[:,None],order='F');self.work=[cp.empty_like(self.drive) for _ in range(4)]
            self.subtract=cp.ElementwiseKernel('float64 a,float64 drive,raw float64 sample','float64 y','y=a-drive*sample[0];','tensor_lts_source64')
            from .gpu_defect_lts_runtime import CODE
            self.result=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false')).get_function('result2')
        except BaseException:self.close();raise
