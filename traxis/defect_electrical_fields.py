"""Reconstruct potential, charge density and correctly separated stored energy."""
import numpy as np
from .spectral_piezoelectric import basis


def fields(component,displacement,voltage_v,quadrature=8):
    base=getattr(component,'piezo_reference',component)
    if not hasattr(base,'electrical_operators'):
        raise ValueError('Use the new explicitly recorded curved electrical component')
    a=base.electrical_operators;inside=base.electrical_inside;n=len(base.mesh.points_m)
    total=len(component.mesh.points_m);full_u=np.asarray(displacement).reshape(3,total)
    u=full_u[:,:n].ravel();phi=base.psi.astype(complex)*voltage_v
    phi[inside]+=base.electrical_factor.solve(np.real(a.coupling[:,inside].T@u))+1j*base.electrical_factor.solve(np.imag(a.coupling[:,inside].T@u))
    free_charge=a.dielectric@phi-a.coupling.T@u
    upper=np.flatnonzero(abs(base.mesh.points_m[:,2]-base.mesh.points_m[:,2].max())<1e-14)
    generated=base.g@u;reconstructed=base.capacitance_f*voltage_v-free_charge[upper].sum()
    mechanical=float(.25*np.vdot(u,a.stiffness@u).real)
    dielectric=float(.25*np.vdot(phi,a.dielectric@phi).real)
    combined=float(.25*np.vdot(u,base.stiffness@u).real+.25*base.capacitance_f*abs(voltage_v)**2)
    shape,ref,weight=basis(2,quadrature);c,e,eps=base.material.stress_charge
    by_strain=np.zeros(6,complex);point_contributions=[];stress=[];xyz=[];strains=[];volume=[]
    for ids in base.mesh.hexahedra:
        points=base.mesh.points_m[ids];jac=ref@points;det=np.linalg.det(jac)
        grad=np.linalg.inv(jac)@ref
        gradient=np.einsum('cn,qjn->qcj',full_u[:,:n][:,ids],grad)
        strain=np.stack([gradient[:,0,0],gradient[:,1,1],gradient[:,2,2],gradient[:,1,2]+gradient[:,2,1],
            gradient[:,0,2]+gradient[:,2,0],gradient[:,0,1]+gradient[:,1,0]],axis=1)
        psi_grad=grad@base.psi[ids];electric=-grad@phi[ids]
        contribution=strain*(psi_grad@e)*(weight*det)[:,None]
        by_strain+=contribution.sum(axis=0);point_contributions.extend(contribution.sum(axis=1))
        stress.append(strain@c.T-electric@e);xyz.append(shape@points)
        strains.append(strain);volume.append(weight*det)
    point_contributions=np.asarray(point_contributions);unsigned=float(abs(point_contributions).sum())
    return dict(potential_v=phi,free_charge_c=free_charge,generated_charge_c=generated,
        generated_charge_from_electrode_balance_c=reconstructed,
        generated_charge_by_strain_c=by_strain,quadrature_charge_c=point_contributions,
        quadrature_unsigned_charge_c=unsigned,
        quadrature_cancellation_fraction=float(1-abs(generated)/unsigned) if unsigned>0 else None,
        strain_charge_reconstruction_relative=float(abs(by_strain.sum()-generated)/max(unsigned,1e-30)),
        electrode_charge_reconstruction_relative=float(abs(reconstructed-generated)/max(unsigned,1e-30)),
        elastic_energy_j=mechanical,dielectric_energy_j=dielectric,total_internal_energy_j=mechanical+dielectric,
        condensed_energy_including_capacitance_j=combined,
        energy_identity_relative=float(abs(mechanical+dielectric-combined)/max(abs(combined),1e-30)),
        stress_pa=np.asarray(stress),strain_eng=np.asarray(strains),volume_weights_m3=np.asarray(volume),xyz_m=np.asarray(xyz),
        note='PZT-only energy. Adhesive/host energies separate. Phasor cancellation uses absolute complex density, not instantaneous charge.')
