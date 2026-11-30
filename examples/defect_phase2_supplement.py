"""Boundary invariance, mesh-transition scattering and fixed physical traction masks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.defect_scattering_diagnostics import (mechanical_reference,uniform_host,nested_mesh,
    join_hosts,traction_residuals,fundamental_scattering)
from traxis.defect_contact_research import bounded_coupled_reference
from traxis.defect_accuracy import assemble_reference
from traxis.defect_bond_research import curved_component
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,cell_for,CENTERS,MAT
from examples.defect_physics_audit import ROOT,save,FREQUENCIES


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();source=args.input.resolve();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'outputs') or not source.is_relative_to(ROOT/'outputs'):
        raise ValueError('Use project input and new project output directory')
    out.mkdir(parents=True);start=time.perf_counter();h=host(False);rows=[]
    cases=[('original',h),('nested-xy',assemble_reference(nested_mesh(h.mesh,(2,2,1)),MAT,10)),
        ('nested-z',assemble_reference(nested_mesh(h.mesh,(1,1,2)),MAT,10)),('radial',host(False,radial=(2,3)))]
    for name,h in cases:
        patch=OpenCoupledPatch(mechanical_reference(h),cell_for(h.mesh))
        for f in FREQUENCIES:
            for mode in ('S0','A0','SH0'):
                r=patch.solve(f,incident=mode);rows.append(dict(configuration=name,frequency_hz=f,mode=mode,
                    reflected_power_fraction=r['reflected_fraction'],transmitted_power_fraction=r['transmitted_fraction'],
                    power_balance_relative=r['power_balance_relative']))
        print('Mechanical-only transition control:',name,flush=True)
    save(out/'artificial-transition-scattering.json',rows)
    # The same defect/physical PZTs with added uniform right-hand cells.
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),material,sectors=8)
    h=host();cell=cell_for(h.mesh);base=OpenCoupledPatch(bounded_coupled_reference(h,component,CENTERS),cell)
    buffer_records=[]
    for count in (2,4):
        combined=join_hosts(h,uniform_host(cell,count))
        patch=OpenCoupledPatch(bounded_coupled_reference(combined,component,CENTERS),cell)
        for f in FREQUENCIES:
            a=base.solve(f,incident='A0');b=patch.solve(f,incident='A0');right,left=cell.ports(f)
            expected=np.linalg.matrix_power(right.f,count)@a['periodic_displacement'][base.boundary[1]]
            measured=b['periodic_displacement'][patch.boundary[1]]
            buffer_records.append(dict(cells=count,frequency_hz=f,
                voltage_relative_percent=float(100*np.linalg.norm(a['voltage_v']-b['voltage_v'])/np.linalg.norm(a['voltage_v'])),
                known_discrete_propagation_relative=float(np.linalg.norm(measured-expected)/np.linalg.norm(expected)),
                reflection_difference=float(abs(a['reflected_fraction']-b['reflected_fraction'])),
                power_balance_relative=b['power_balance_relative']))
        print('Outgoing boundary buffer cells:',count,flush=True)
    save(out/'boundary-invariance.json',dict(records=buffer_records,
        note='Propagation by known F^N, no fitted phase/delay; core receiver voltages should not change.'))
    # Identical physical corner distance is used on every mesh, unlike a fixed
    # fraction of each element face, which changes the observation region.
    traction=[]
    for name,factors in [('defect',None),('nested-xy-defect',(2,2,1)),('nested-z-defect',(1,1,2))]:
        mesh=host().mesh
        if factors:mesh=nested_mesh(mesh,factors)
        for f in FREQUENCIES:
            data=np.load(source/f'{name}-{f}-S0.npz');u=data['displacement_m'][:3*len(mesh.points_m)]
            result=traction_residuals(mesh,u,MAT,quadrature=12,corner_distance_m=.00012)
            traction.append(dict(configuration=name,frequency_hz=f,summary=result['summary']))
        print('Fixed physical traction mask:',name,flush=True)
    save(out/'fixed-region-traction.json',dict(corner_exclusion_m=.00012,records=traction,
        caveat='Physical mask is fixed; sharp cutoff integration still has sampling error. Strong stress residual is not weak boundary-force error.'))
    # Power-normalized mode-to-mode reciprocity (reverse both incidence and
    # receiving propagation directions); phases retain the stated basis.
    reciprocity=[]
    for f in FREQUENCIES:
        right,left=cell.ports(f);forward={};reverse={}
        for mode in ('S0','A0','SH0'):
            a=base.solve(f,incident=mode);b=base.solve(f,incident=mode,incident_side='right')
            forward[mode]=fundamental_scattering(right,a['periodic_displacement'][base.boundary[1]],a['power_incident_w'])
            reverse[mode]=fundamental_scattering(left,b['periodic_displacement'][base.boundary[0]],b['power_incident_w'])
        for incoming in forward:
            for outgoing in forward:
                first=forward[incoming][outgoing]['power_fraction'];second=reverse[outgoing][incoming]['power_fraction']
                reciprocity.append(dict(frequency_hz=f,incoming=incoming,outgoing=outgoing,
                    forward_power_fraction=first,reverse_power_fraction=second,absolute_reciprocity_difference=float(abs(first-second))))
    save(out/'modal-reciprocity.json',reciprocity)
    save(out/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,
        full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
