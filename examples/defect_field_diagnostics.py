"""Postprocess saved small-model fields and test interface sampling analytically."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import solve
from traxis.defect_accuracy import elastic_fields,surface_interpolation,incident_displacement
from traxis.defect_piezo_research import make_component,charge_diagnostics
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from traxis.tensor_hex import line_rule
from traxis.recess_hex import evaluate_geometry
from examples.defect_physics_audit import ROOT,FREQUENCIES,PLATE,MAT,CENTERS,host,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();out=args.output.resolve()
    source=args.input.resolve()
    if not out.is_relative_to(ROOT/'outputs') or out.exists() or not source.is_relative_to(ROOT/'outputs'):
        raise ValueError('Use existing project input and a new project outputs directory')
    out.mkdir(parents=True);h=host();mesh=h.mesh;ns=len(mesh.points_m);rows=[]
    # Extract displacements, all six independent strains/stresses, and energy.
    for f in FREQUENCIES:
        result=np.load(source/f'gauss6-defect-{f//1000}khz.npz')
        u=result['displacement'][:3*ns];fields=elastic_fields(mesh,u,MAT,6)
        np.savez_compressed(out/f'fields-{f//1000}khz.npz',**fields,host_displacement_m=u.reshape(3,ns))
        xy=fields['xyz_m'][...,:2]-[.012,.010];radius=np.linalg.norm(xy,axis=-1)
        near=(abs(radius-.003)<.0015)&(fields['xyz_m'][...,2]<.002)
        stress=fields['stress_pa'];strain=fields['strain']
        rows.append(dict(frequency_hz=f,maximum_sampled_displacement_m=float(np.max(abs(u))),
            near_recess_strain_rms=float(np.sqrt(np.mean(abs(strain[near])**2))),
            near_recess_stress_rms_pa=float(np.sqrt(np.mean(abs(stress[near])**2))),
            near_recess_stress_component_rms_pa=np.sqrt(np.mean(abs(stress[near])**2,axis=0)),
            maximum_interior_sample_stress_pa=float(np.max(abs(stress))),
            minimum_mean_elastic_energy_density_j_m3=float(fields['mean_elastic_energy_density_j_m3'].min())))
    save(out/'fields.json',dict(records=rows,warning='Coarse finite harmonic fixture. Interior Gauss samples are not converged singular-corner stresses.'))
    # Distances along mapped GLL lines, segregated by local/exterior region.
    spacing={};p=mesh.order
    for e,ids in enumerate(mesh.element_nodes):
        xyz=mesh.points_m[ids].reshape((p+1,p+1,p+1,3));region='patch' if mesh.cell_faces[e]<=8 else 'exterior'
        for axis in range(3):
            gaps=np.linalg.norm(np.diff(xyz,axis=axis),axis=-1)
            key=f'{region}_mapped_axis_{axis}'
            old=spacing.setdefault(key,dict(minimum_gap_m=float('inf'),maximum_gap_m=0.))
            old['minimum_gap_m']=min(old['minimum_gap_m'],float(gaps.min()));old['maximum_gap_m']=max(old['maximum_gap_m'],float(gaps.max()))
    radial_errors=[]
    for name,e,axis,side in mesh.boundary_faces:
        if name!='recess_wall':continue
        r=np.c_[np.full(101,-1.),np.linspace(-1,1,101),np.zeros(101)]
        xyz,_=evaluate_geometry(mesh,int(e),r)
        radial_errors.extend(abs(np.linalg.norm(xyz[:,:2]-[.012,.01],axis=1)-.003))
    save(out/'geometry-resolution.json',dict(spacing=spacing,
        max_wall_radius_error_m=float(max(radial_errors)),
        max_wall_radius_relative_percent=float(100*max(radial_errors)/.003),
        remaining_ligament_m=PLATE.thickness_m-.0012,
        through_thickness_layers=[1,1],field_order=2,geometry_order=2,
        caveat='Mapped axes are radial/circumferential only in annular blocks, not in square core/exterior. No universal nodes-per-wavelength acceptance rule.'))
    # Prescribed exact contact-wave traces isolate interpolation from propagation.
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=make_component(DiskGeometry((0.,0.),.0012,.0002,'top',1),material,sectors=4)
    n=len(component.mesh.points_m);bottom=component.lower;fixed=np.concatenate([bottom+c*n for c in range(3)])
    free=np.setdiff1d(np.arange(3*n),fixed);k=component.stiffness+np.outer(component.g,component.g)/component.capacitance_f
    mass=sparse.block_diag([component.scalar_mass]*3).toarray();comparisons=[]
    for center in (CENTERS[0],CENTERS[3]):
        xy=component.mesh.points_m[bottom,:2]+center;t=surface_interpolation(mesh,xy)
        target=np.c_[xy,np.full(len(xy),PLATE.thickness_m)]
        for f in FREQUENCIES:
            dynamic=k-(2*np.pi*f)**2*mass
            for mode in ('S0','A0','SH0'):
                truth=incident_displacement(target,f,PLATE.thickness_m,mode,MAT)
                approximate=(t@incident_displacement(mesh.points_m,f,PLATE.thickness_m,mode,MAT).reshape(3,ns).T).T.ravel()
                volt=[];charge=[]
                for boundary in (truth,approximate):
                    u=np.zeros(3*n,complex);u[fixed]=boundary
                    u[free]=solve(dynamic[np.ix_(free,free)],-dynamic[np.ix_(free,fixed)]@boundary,assume_a='sym')
                    diagnostic=charge_diagnostics(component,u);charge.append(diagnostic)
                    volt.append(component.g@u/component.capacitance_f)
                scale=abs(volt[0]);absolute=abs(volt[1]-volt[0])
                # SH0 on a symmetric disk can have essentially zero d31 voltage.
                comparisons.append(dict(center_xy_m=center,frequency_hz=f,mode=mode,
                    contact_displacement_relative_percent=float(100*np.linalg.norm(approximate-truth)/np.linalg.norm(truth)),
                    voltage_v=volt,voltage_absolute_difference_v=float(absolute),
                    voltage_relative_percent=float(100*absolute/scale) if scale>1e-8 else None,
                    near_zero_reference=bool(scale<=1e-8),element_charge=charge))
    save(out/'analytical-contact-sampling.json',dict(records=comparisons,
        warning='Forced contact-wave receiver sensitivity, not a propagating-wave simulation of the bonded plate. SH0 near-zero voltages use absolute errors.'))
    print('Saved small-model deformation, stress, geometry and analytical contact tests',flush=True)


if __name__=='__main__':main()
