"""Observation-weighted audit of SAVED component fields; no solver changes.

For the homogeneous, z-poled, extruded reference PZT, psi=z/t and
V = integral (e[2]/t):strain dV / C, C=eps33*volume/t**2.
Quarter fields here are the voltage-producing even projection. The omitted
odd projection has zero connected-electrode voltage by verified symmetry.
"""
import numpy as np
from .defect_transfer_fields_research import quadrature_batches,sample_strains


REGIONS=('rim and bottom','bottom only','rim only','remaining body')


def integrate_edge_observation(first,second,u_first,u_second,charge_vector,
                               permittivity_zz,thickness_m,*,quadrature=4):
    """Integrate complete and defect-difference charge errors on common cells.

    Displacements have shape (2,n_observations,3*n_nodes), intact then defect.
    All regions and all strain components are retained. Absolute integrals are
    diagnostic estimates of triangle bounds for THIS computed field change,
    not certified continuum-error estimators or arbitrary perturbation bounds.
    """
    uf=np.asarray(u_first);us=np.asarray(u_second);raw=np.asarray(charge_vector)
    if np.iscomplexobj(raw) and np.any(raw.imag!=0):raise ValueError('This lossless observation audit requires real influence coefficients')
    g=np.asarray(raw.real,float)
    if not all(getattr(m,'half_y',False) and getattr(m,'quarter_voltage',False) for m in (first,second)):
        raise ValueError('Verified quarter-component symmetry required')
    if uf.ndim!=3 or us.ndim!=3 or uf.shape[:2]!=us.shape[:2] or uf.shape[0]!=2:
        raise ValueError('Paired intact/defect observations required')
    if g.shape!=(6,) or not np.isfinite(g).all() or not (permittivity_zz>0 and thickness_m>0):
        raise ValueError('Finite SI influence coefficients and positive capacitance parameters required')
    if np.any(g[3:]!=0):raise ValueError('This mirror-symmetric normal electrode audit requires zero direct shear observation')
    if not np.isfinite(uf).all() or not np.isfinite(us).all():raise ValueError('Finite saved displacement fields required')
    n=uf.shape[1];charge=np.zeros((2,2,n,6),complex)
    regional=np.zeros((2,n,4,6),complex);absolute=np.zeros(n);component_absolute=np.zeros(n)
    regional_absolute=np.zeros((n,4));volume=0.
    for atlas,rw in quadrature_batches(first,second,quadrature):
        a,j=sample_strains(first,uf.reshape(2*n,-1),atlas)
        b,jb=sample_strains(second,us.reshape(2*n,-1),atlas)
        if not np.allclose(j,jb,rtol=1e-9,atol=1e-25):raise ArithmeticError('Physical PZT geometry changed')
        a=a.reshape(2,n,len(atlas),6);b=b.reshape(a.shape);w=rw*j;volume+=float(w.sum())
        for ix,strain in enumerate((a,b)):
            charge[ix]+=4*np.einsum('snpc,p,c->snc',strain,w,g)
        error=(a-b)*g
        delta_error=error[1]-error[0]
        density=delta_error.sum(axis=-1)
        absolute+=4*np.einsum('np,p->n',abs(density),w)
        component_absolute+=4*np.einsum('npc,p->n',abs(delta_error),w)
        rim=(atlas[:,0]>=4)&(atlas[:,1]>.95);bottom=atlas[:,3]<10e-6
        for i,mask in enumerate((rim&bottom,bottom&~rim,rim&~bottom,~rim&~bottom)):
            regional[:,:,i]+=4*np.einsum('snpc,p->snc',error[:,:,mask],w[mask])
            regional_absolute[:,i]+=4*np.einsum('np,p->n',abs(density[:,mask]),w[mask])
    cap=4*permittivity_zz*volume/thickness_m**2
    voltages=charge.sum(axis=-1)/cap
    regional_delta=(regional[1]-regional[0]).sum(axis=-1)/cap
    if not np.allclose(regional_delta.sum(axis=-1),(voltages[0,1]-voltages[0,0])-(voltages[1,1]-voltages[1,0]),rtol=1e-8,atol=1e-15):
        raise ArithmeticError('Charge-region partition does not reconstruct the defect-voltage difference')
    return dict(quadrature=quadrature,full_capacitance_f=cap,quarter_volume_m3=volume,
        source_charge_by_strain_component_c=charge,independent_voltages_v=voltages,
        regional_state_voltage_error_v=regional.sum(axis=-1)/cap,
        regional_defect_voltage_error_v=regional_delta,
        unsigned_defect_voltage_error_estimate_v=absolute/cap,
        componentwise_unsigned_defect_voltage_error_estimate_v=component_absolute/cap,
        regional_unsigned_defect_voltage_error_estimate_v=regional_absolute/cap,
        region_names=REGIONS)
