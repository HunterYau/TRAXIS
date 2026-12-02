"""Exact frequency-domain port condensation, with full consistent inertia.

Every contact DOF remains. Internal mechanical and electric coordinates are
eliminated at a specified frequency, never dropped quasistatically. This is
not a time-domain replacement; transient use needs a causal realization.
"""
import time
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def prepare_dynamic_body(model,indices):
    tick=time.perf_counter();allowed=indices.allowed;c,e,eps=model.pzt_material.stress_charge
    a=model.body_tensor.assemble(c,e,eps,model.pzt_material.density_kg_m3)
    return SimpleNamespace(k=a.stiffness[allowed][:,allowed],mass=a.mass[allowed][:,allowed],
        bi=a.coupling[allowed][:,model.inside],g=np.asarray(a.coupling@model.psi)[allowed],setup_s=time.perf_counter()-tick)


class DynamicPZTPort:
    def __init__(self,model,indices,frequency,operators=None):
        tick=time.perf_counter();allowed,b,i=indices.allowed,indices.b,indices.i
        operators=prepare_dynamic_body(model,indices) if operators is None else operators
        k,mass,bi,g=operators.k,operators.mass,operators.bi,operators.g
        d=k-(2*np.pi*frequency)**2*mass;si,sv=model.scale_i,model.scale_v;ni=len(model.inside)
        lifted=sparse.bmat([[d[i][:,i],bi[i]*si,sparse.csc_matrix(g[i,None]*sv)],
            [bi[i].T*si,-model.di*si*si,sparse.csc_matrix((ni,1))],
            [sparse.csc_matrix(g[i][None]*sv),sparse.csc_matrix((1,ni)),sparse.csc_matrix([[-model.cap*sv*sv]])]],format='csc')
        cross=sparse.hstack([d[b][:,i],bi[b]*si,sparse.csc_matrix(g[b,None]*sv)],format='csr')
        mark=time.perf_counter();factor=splu(lifted,permc_spec='MMD_AT_PLUS_A');factor_s=time.perf_counter()-mark
        rhs=-cross.T.toarray();response=[]
        for start in range(0,len(b),32):response.append(factor.solve(rhs[:,start:start+32]))
        response=np.column_stack(response);res=float(np.linalg.norm(lifted@response-rhs)/np.linalg.norm(rhs))
        self.impedance=d[b][:,b].toarray()+cross@response;self.voltage=response[-1]*sv
        reciprocity=float(np.linalg.norm(self.impedance-self.impedance.T)/np.linalg.norm(self.impedance))
        if res>1e-9 or reciprocity>1e-10:raise ArithmeticError(('Dynamic port equivalence/reciprocity failed',res,reciprocity))
        self.response=response;self.factor=factor;self.cross=cross;self.ni=len(i)
        self.boundary_stiffness=d[b][:,b].tocsr();self.voltage_scale=sv
        charge_rhs=np.zeros(lifted.shape[0]);charge_rhs[-1]=sv
        charge_response=factor.solve(charge_rhs);self.charge_per_voltage=1/(charge_response[-1]*sv)
        self.mixed=np.empty((len(b)+1,len(b)+1));qv=self.charge_per_voltage
        self.mixed[:-1,:-1]=self.impedance+qv*np.outer(self.voltage,self.voltage)
        self.mixed[:-1,-1]=-qv*self.voltage;self.mixed[-1,:-1]=self.mixed[:-1,-1];self.mixed[-1,-1]=qv
        self.report=dict(frequency_hz=frequency,physical_contact_dofs=len(b),internal_mechanical_dofs=len(i),electric_internal_dofs=ni,
            setup_s=time.perf_counter()-tick,factor_s=factor_s,residual=res,reciprocity=reciprocity,
            factor_nnz=factor.nnz,port_storage_bytes=self.impedance.nbytes+self.voltage.nbytes,
            full_consistent_mass=True,all_physical_ports_retained=True,frequency_dependent=True,precision='FP64')

    def direct(self,boundary):
        rhs=-self.cross.T@boundary;x=self.factor.solve(rhs.real)+1j*self.factor.solve(rhs.imag)
        return x

    def apply(self,boundary):return self.impedance@boundary,self.voltage@boundary

    def direct_force_voltage(self,boundary):
        x=self.direct(boundary)
        return self.boundary_stiffness@boundary+self.cross@x,x[-1]*self.voltage_scale
