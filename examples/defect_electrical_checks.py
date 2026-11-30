"""Small independent checks of electrode condensation, loading and power."""
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import splu
from traxis.spectral_piezoelectric import assemble
from traxis.defect_piezo_research import charge_diagnostics


def checks(component,model):
    n=len(component.mesh.points_m);a=assemble(component.mesh,component.material,quadrature_order=6,max_workspace_mib=256)
    top=np.flatnonzero(abs(component.mesh.points_m[:,2]-component.mesh.points_m[:,2].max())<1e-14)
    inside=np.setdiff1d(np.arange(n),np.r_[component.lower,top])
    free=np.concatenate([component.free+c*n for c in range(3)])
    # Electrical nodal unknowns: every interior potential plus one top electrode.
    rr=np.r_[inside,top];cc=np.r_[np.arange(len(inside)),np.full(len(top),len(inside))]
    electric=sparse.coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(n,len(inside)+1)).tocsr()
    kr=a.stiffness[free][:,free].toarray();mass=a.mass[free][:,free].toarray()
    br=np.asarray((a.coupling[free]@electric).toarray());dr=(electric.T@a.dielectric@electric).toarray()
    rows=[]
    def balanced(matrix,rhs):
        scale=np.sqrt(abs(np.diag(matrix)))
        return solve(matrix/scale[:,None]/scale[None,:],rhs/scale,assume_a='sym')/scale
    rng=np.random.default_rng(77);force=rng.normal(size=len(free))*1e-3
    for f in (50000,100000,150000,200000,250000,300000):
        w=2*np.pi*f
        for resistance,capacitance in ((None,0.),(1e6,100e-12),(1.,0.)):
            diag=-dr.astype(complex);diag[-1,-1]+=-capacitance+(0. if resistance is None else 1j/(w*resistance))
            full=np.block([[kr-w*w*mass,br],[br.T,diag]])
            direct=balanced(full,np.r_[force,np.zeros(dr.shape[0])])
            k=component.stiffness[np.ix_(free,free)]-w*w*mass;g=component.g[free]
            reduced=np.block([[k,g[:,None]],[g[None,:],np.array([[-component.capacitance_f-capacitance+(0. if resistance is None else 1j/(w*resistance))]])]])
            condensed=balanced(reduced,np.r_[force,0.])
            rows.append(dict(frequency_hz=f,resistance_ohm=resistance,capacitance_f=capacitance,
                displacement_relative_error=float(np.linalg.norm(direct[:len(free)]-condensed[:-1])/np.linalg.norm(direct[:len(free)])),
                voltage_relative_error=float(abs(direct[-1]-condensed[-1])/max(abs(direct[-1]),1e-30))))
    power=[];reciprocity=[]
    for f in (50000,100000,150000,200000,250000,300000):
        w=2*np.pi*f;alpha=1000.
        result=model.solve(f,driven={0:1.},loads={j:(1e6,100e-12) for j in range(1,len(model.cap))},mass_damping_s1=alpha)
        voltage=result['voltage_v'];charge=result['free_electrode_charge_c'];u=result['displacement']
        supplied=float(.5*np.real(np.conj(voltage[0])*1j*w*charge[0]))
        resistor=float(.5*np.sum(abs(voltage[1:])**2)/1e6)
        mechanical=float(.5*alpha*w*w*np.vdot(u,model.m@u).real)
        power.append(dict(frequency_hz=f,source_power_w=supplied,resistor_power_w=resistor,
            mechanical_dissipation_w=mechanical,relative_balance_error=float(abs(supplied-resistor-mechanical)/max(abs(supplied),1e-30))))
        dynamic=model.k+(-w*w+1j*w*alpha)*model.m
        admittance=1j*w*(np.diag(model.cap)+model.g.T@splu(dynamic.tocsc()).solve(model.g.astype(complex)))
        reciprocity.append(dict(frequency_hz=f,relative_symmetry_error=float(np.linalg.norm(admittance-admittance.T)/np.linalg.norm(admittance)),
            minimum_passive_admittance_eigenvalue_s=float(np.linalg.eigvalsh((admittance+admittance.conj().T)/2).min())))
    # A rigid translation must not change strain-generated net/element charge.
    field=rng.normal(size=3*n)*1e-9;shift=np.repeat([.001,-.002,.003],n)
    first=charge_diagnostics(component,field);second=charge_diagnostics(component,field+shift)
    nodal_unsigned=[float(np.sum(abs(component.g*x))) for x in (field,field+shift)]
    origin=dict(element_unsigned_relative_change=float(abs(first['absolute_element_charge_sum_c']-second['absolute_element_charge_sum_c'])/first['absolute_element_charge_sum_c']),
        net_charge_relative_change=float(abs(first['net_generated_charge_c']-second['net_generated_charge_c'])/first['absolute_element_charge_sum_c']),
        nodal_unsigned_charge_c=nodal_unsigned,nodal_unsigned_change_factor=nodal_unsigned[1]/nodal_unsigned[0])
    return dict(uncondensed_vs_condensed=rows,passive_power=power,reciprocity=reciprocity,charge_origin=origin,
        declared_damping_s1=1000.,declared_load='1 Mohm || 100 pF',physical_identification=False)
