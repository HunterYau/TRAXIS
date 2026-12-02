"""Persistent sparse multi-PZT plate adapter, exact grouped electric/mass solves."""
import numpy as np
from .gpu_defect_cms_research import _CouponDevice
from .gpu_defect_extruded_optimization import DeviceSeparatedDielectric
from .gpu_defect_mass_leaf_research import DeviceLeafMass


class DeviceUnifiedDefectivePlate(_CouponDevice):
    def __init__(self,reference,*,native=True):
        g=reference.g[:,reference.receivers].tocsr()
        self.setup(reference.n,[reference.k,reference.bi,reference.bi.T,g,g.T],native);cp=self.cp
        self.reference=reference;self.count=len(reference.maps);self.ne=len(reference.inside);self.receivers=len(reference.receivers)
        try:
            if reference.electrical is not None:
                self.electric=DeviceSeparatedDielectric(reference.electrical,self.count,native=native);self.children.append(self.electric)
            else:self.electric=self._factor(reference.local_dielectric_factor,self.count)
            self.mass=DeviceLeafMass(reference.grouped_mass,1,native=native);self.children.append(self.mass)
            self.rhs=cp.empty((self.ne*self.count,1),dtype=cp.float64,order='F');self.eta=cp.empty_like(self.rhs)
            self.batched_rhs=self.rhs.reshape(self.ne,self.count,order='F');self.batched_eta=self.eta.reshape(self.ne,self.count,order='F')
            self.ports=cp.empty((self.receivers,1),dtype=cp.float64,order='F');self.inverse_cap=cp.asarray((1/reference.cap[reference.receivers])[:,None],order='F')
            self.report=dict(reference.report,backend='unchanged FP64 CSR + grouped native SpSM + exact consistent leaf mass',
                graph_supported=native,all_present_transducers_active=True,electrical_rhs_batches=self.count,
                full_interior_potentials_retained=True,mass_inverse='exact Cartesian direct sum',full_plate_qualified=False)
        except BaseException:self.close();raise

    def stiffness(self,x,y):
        self._validate(x,y);self.multiply(0,x,self.force);self.multiply(2,x,self.rhs)
        if isinstance(self.electric,DeviceSeparatedDielectric):self.electric.apply(self.batched_rhs,self.batched_eta)
        else:
            self.cp.copyto(self.electric.rhs,self.batched_rhs);self.cp.copyto(self.batched_eta,self.electric.solve())
        self.multiply(1,self.eta,self.feedback)
        self.cp.add(self.force,self.feedback,out=y)
        if self.receivers:
            self.multiply(4,x,self.ports);self.cp.multiply(self.ports,self.inverse_cap,out=self.ports)
            self.multiply(3,self.ports,self.feedback);self.cp.add(y,self.feedback,out=y)

    def apply(self,x,y):
        self._validate(x,y);self.stiffness(x,self.force);self.mass.apply(self.force,y)
