"""Small open-waveguide/component accuracy study. NO full plate or RunPod.

The 16x12 mm periodic-y cell represents an ARRAY, not an isolated infinite-
plate defect. Outgoing discrete-waveguide ends replace reflecting end walls.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,hashlib,gc
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from traxis.config import Plate,CircularRecess,Material
from traxis.embedded_recess import make_embedded_recess_mesh
from traxis.defect_accuracy import assemble_reference,incident_displacement
from traxis.defect_piezo_research import CoupledDefectReference,charge_diagnostics
from traxis.defect_bond_research import curved_component,resolved_bond
from traxis.defect_ports_research import WaveguideCell,OpenCoupledPatch
from traxis.defect_scattering_diagnostics import (mechanical_reference,uniform_host,nested_mesh,
    traction_residuals,angular_content,join_hosts,fundamental_scattering)
from traxis.defect_contact_research import contact_integrals,displacement_gap,mortar_reference,bounded_coupled_reference
from traxis.defect_electrical_fields import fields as electrical_fields
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_audit import save,ROOT,FREQUENCIES

PLATE=Plate(.016,.012,.003175);MAT=Material()
CENTERS=[(.0025,.002),(.008,.002),(.0135,.002),(.0025,.006),(.0135,.006),(.0025,.010),(.008,.010),(.0135,.010)]


def host(defective=True,*,radius=.0012,depth=.0012,position=(.008,.006),quadrature=10,radial=(1,1),layers=(1,1),order=2,geometry_order=2):
    if geometry_order>order:raise ValueError('Geometry degree must not exceed displacement degree for exact rigid motions')
    mesh=make_embedded_recess_mesh(PLATE,CircularRecess(*position,radius,depth),order,
        geometry_order=geometry_order,defective=defective,angular_cells=1,radial_cells=radial,layers=layers,
        patch_bounds_m=(.006,.004,.010,.008),outer_cell_size_m=.006)
    return assemble_reference(mesh,MAT,quadrature)


def cell_for(mesh,*,length=.001):
    face=mesh.points_m[abs(mesh.points_m[:,0])<1e-12]
    y=np.unique(np.round(face[:,1],14));z=np.unique(np.round(face[:,2],14));p=mesh.order
    return WaveguideCell(y[::p],z[::p],length,MAT,order=p,quadrature=8)


def compact_result(result):
    return {k:v for k,v in result.items() if k not in
        ('displacement','periodic_displacement','reflected','transmitted','incident_mode')}


def save_wave(output,name,frequency,kind,patch,result):
    path=output/f'{name}-{int(frequency)}-{kind}.npz'
    np.savez_compressed(path,displacement_m=result['displacement'],voltage_v=result['voltage_v'],
        left_coefficients=result['reflected']['coefficients'],right_coefficients=result['transmitted']['coefficients'],
        left_multipliers=result['reflected']['multipliers'],right_multipliers=result['transmitted']['multipliers'],
        port_yz_m=patch.cell.yz,left_trace_m=result['periodic_displacement'][patch.boundary[0]],
        right_trace_m=result['periodic_displacement'][patch.boundary[1]])


def study_case(name,h,component,output,*,modal=True):
    tick=time.perf_counter();cell=cell_for(h.mesh);model=bounded_coupled_reference(h,component,CENTERS)
    patch=OpenCoupledPatch(model,cell);rows=[]
    for f in FREQUENCIES:
        for kind in (('voltage','S0','A0','SH0') if modal else ('voltage',)):
            start=time.perf_counter();r=patch.solve(f,driven={0:1.} if kind=='voltage' else None,
                incident=None if kind=='voltage' else kind)
            if r['residual']>1e-8 or r['power_balance_relative']>1e-6:
                raise ArithmeticError(f'{name} {kind} {f} fails algebraic/energy conservation check')
            row=dict(configuration=name,frequency_hz=f,excitation=kind,seconds=time.perf_counter()-start,**compact_result(r))
            if kind!='voltage':
                right,left=cell.ports(f);pin=r['power_incident_w']
                row['incident_mode']={k:v for k,v in r['incident_mode'].items() if k not in ('trace','force')}
                row['reflected_fundamental']=fundamental_scattering(left,r['periodic_displacement'][patch.boundary[0]]-r['incident_mode']['trace'],pin)
                row['transmitted_fundamental']=fundamental_scattering(right,r['periodic_displacement'][patch.boundary[1]],pin)
                row['angular_transmitted']=angular_content(right,r['periodic_displacement'][patch.boundary[1]])
                row['evanescent_reflected_boundary_norm']=r['reflected']['evanescent_boundary_norm']
                row['modal_reconstruction_relative']=max(r['reflected']['reconstruction_relative'],r['transmitted']['reconstruction_relative'])
            row['charge']=[charge_diagnostics(component,t@r['displacement']) for t in model.maps]
            save_wave(output,name,f,kind,patch,r);rows.append(row)
            if kind=='S0' and name in ('defect','nested-xy-defect','nested-z-defect'):
                traction=traction_residuals(h.mesh,r['displacement'][:h.stiffness.shape[0]],MAT)
                save(output/f'{name}-{f}-traction.json',traction)
            if kind=='voltage' and name=='defect':
                for j in (0,3):
                    e=electrical_fields(component,model.maps[j]@r['displacement'],r['voltage_v'][j])
                    np.savez_compressed(output/f'pzt-fields-{f}-port{j}.npz',**{k:v for k,v in e.items() if isinstance(v,np.ndarray)})
                    save(output/f'pzt-energy-charge-{f}-port{j}.json',{k:v for k,v in e.items() if not isinstance(v,np.ndarray)})
        print(f'{name}: {f//1000} kHz complete',flush=True)
        save(output/f'{name}.json',dict(host=h.report,seconds=time.perf_counter()-tick,component=component.report,records=rows))
    return rows,patch


def lead_checks(output):
    rows=[]
    for p,layers,length in ((2,1,.001),(2,2,.001),(2,2,.0005),(3,1,.001)):
        z=np.r_[np.linspace(0,.0012,layers+1)[:-1],np.linspace(.0012,.003175,layers+1)]
        cell=WaveguideCell([0,.004,.008,.012],z,length,MAT,order=p)
        for f in FREQUENCIES:
            right,left=cell.ports(f)
            for mode in ('S0','A0','SH0'):
                r=right.fundamental(mode)
                rows.append(dict(frequency_hz=f,mode=mode,order=p,layers_per_partition=layers,length_m=length,
                    phase_wavenumber_error_percent=r['wavenumber_relative_percent'],profile_overlap=r['overlap'],
                    recurrence_relative=right.recurrence_relative,reciprocity_relative=right.symmetry_relative))
    cell=WaveguideCell([0,.004,.008,.012],[0,.0012,.003175],.001,MAT)
    uniform=OpenCoupledPatch(mechanical_reference(uniform_host(cell,4)),cell);checks=[]
    for f in FREQUENCIES:
        for direction in ('left','right'):
            for mode in ('S0','A0','SH0'):
                r=uniform.solve(f,incident=mode,incident_side=direction)
                checks.append(dict(frequency_hz=f,direction=direction,mode=mode,reflection=r['reflected_fraction'],
                    transmission=r['transmitted_fraction'],power_balance_relative=r['power_balance_relative']))
    save(output/'lead-validation.json',dict(dispersion=rows,uniform_chain=checks,
        scope='Exact discrete outgoing lead; continuum phase convergence is checked separately.'))


def interface_checks(output,component):
    h=host();rows=[]
    for center in ((.003,.003),(.0058,.0038)):
        for subdivisions in (1,2,4):
            integral=contact_integrals(h.mesh,component,np.asarray(center),quadrature=6,subdivisions=subdivisions)
            for f in FREQUENCIES:
                for mode in ('S0','A0','SH0'):
                    field=incident_displacement(h.mesh.points_m,f,PLATE.thickness_m,mode,MAT).reshape(3,-1).T
                    rows.append(dict(center_xy_m=center,subdivisions=subdivisions,frequency_hz=f,mode=mode,
                        nodal=displacement_gap(integral,field,integral['nodal']),
                        mortar=displacement_gap(integral,field,integral['projection']),
                        weak_projection_residual=integral['weak_residual_relative'],partition_error=integral['partition_error']))
    save(output/'contact-trace.json',dict(records=rows,
        caveat='Nonzero nodal off-node gap is a representation error, not broken nodal work conservation.'))
    centers=[(.0058,.0038),(.0135,.009)]
    nodal=CoupledDefectReference(h,component,centers);cell=cell_for(h.mesh);models=[('nodal',OpenCoupledPatch(nodal,cell))]
    for subdivision in (1,2,4):models.append((f'mortar-{subdivision}',OpenCoupledPatch(mortar_reference(h,component,centers,subdivisions=subdivision),cell)))
    responses=[]
    for name,model in models:
        for f in FREQUENCIES:
            r=model.solve(f,driven={0:1.});responses.append(dict(interface=name,frequency_hz=f,voltage_v=r['voltage_v'],power_balance_relative=r['power_balance_relative']))
    save(output/'mortar-voltage.json',responses)


def bond_checks(output,component):
    h=host();cell=cell_for(h.mesh);centers=[(.003,.003),(.013,.009)];rows=[];spectra=[]
    for thickness in (0.,5e-6,20e-6,80e-6):
        body=component if thickness==0 else resolved_bond(component,thickness,Material(3e9,.35,1200))
        n=len(body.mesh.points_m);free=np.concatenate([body.free+c*n for c in range(3)])
        mass=sparse.block_diag([body.scalar_mass]*3).toarray()[np.ix_(free,free)]
        stiff=(body.stiffness+np.outer(body.g,body.g)/body.capacitance_f)[np.ix_(free,free)]
        eigen=eigh(stiff,mass,eigvals_only=True)
        spectra.append(dict(bond_thickness_m=thickness,lowest_resonances_hz=np.sqrt(eigen[:12])/(2*np.pi),
            largest_frequency_hz=float(np.sqrt(eigen[-1])/(2*np.pi)),central_difference_limit_s=float(2/np.sqrt(eigen[-1]))))
        model=OpenCoupledPatch(CoupledDefectReference(h,body,centers),cell)
        for f in FREQUENCIES:
            r=model.solve(f,driven={0:1.});rows.append(dict(bond_thickness_m=thickness,frequency_hz=f,
                voltage_v=r['voltage_v'],power_balance_relative=r['power_balance_relative']))
        print('Resolved bond thickness um:',thickness*1e6,flush=True)
    save(output/'bond-reference.json',dict(synthetic_material=dict(young_pa=3e9,poisson=.35,density_kg_m3=1200),
        specimen_identified=False,records=rows,spectra=spectra))


def reciprocity_checks(patch,output):
    rows=[]
    for f in FREQUENCIES:
        right,left=patch.cell.ports(f);n=patch.k.shape[0];rows_i=[];cols=[];data=[]
        for ids,port in zip(patch.boundary,(left,right)):
            rows_i.extend(np.repeat(ids,len(ids)));cols.extend(np.tile(ids,len(ids)));data.extend(port.z.ravel())
        matrix=patch.k-(2*np.pi*f)**2*patch.m+sparse.coo_matrix((data,(rows_i,cols)),shape=(n,n))
        y=1j*2*np.pi*f*(np.diag(patch.model.cap)+patch.g.T@splu(matrix.tocsc()).solve(patch.g.astype(complex)))
        rows.append(dict(frequency_hz=f,electrical_admittance_reciprocity_relative=float(np.linalg.norm(y-y.T)/np.linalg.norm(y)),
            minimum_passive_admittance_eigenvalue_s=float(np.linalg.eigvalsh((y+y.conj().T)/2).min())))
    save(output/'open-electrical-reciprocity.json',rows)


def sensitivities(output,component):
    cases=[('base',{}),('diameter-minus',dict(radius=.001188)),('diameter-plus',dict(radius=.001212)),
        ('depth-minus',dict(depth=.001188)),('depth-plus',dict(depth=.001212)),
        ('position-minus',dict(position=(.00798,.006))),('position-plus',dict(position=(.00802,.006)))]
    rows=[]
    for name,settings in cases:
        pair=[host(defective=d,**settings) for d in (False,True)]
        patches=[OpenCoupledPatch(CoupledDefectReference(h,component,CENTERS),cell_for(h.mesh)) for h in pair]
        for f in FREQUENCIES:
            frequencies=[f*.995,f,f*1.005] if name=='base' else [f]
            for frequency in frequencies:
                result=[p.solve(frequency,driven={0:1.}) for p in patches]
                rows.append(dict(case=name,center_frequency_hz=f,frequency_hz=frequency,settings=settings,
                    intact_voltage_v=result[0]['voltage_v'],defect_voltage_v=result[1]['voltage_v'],
                    defect_induced_voltage_v=result[1]['voltage_v']-result[0]['voltage_v']))
        print('Incremental sensitivity:',name,flush=True);save(output/'incremental-sensitivities.json',rows)


def multiple_defects(output,component):
    pairs={(a,b):join_hosts(host(a),host(b)) for a in (False,True) for b in (False,True)}
    centers=[(.003,.003),(.029,.009)];models={key:OpenCoupledPatch(CoupledDefectReference(h,component,centers),cell_for(h.mesh)) for key,h in pairs.items()}
    records=[]
    for f in FREQUENCIES:
        result={key:p.solve(f,driven={0:1.}) for key,p in models.items()}
        v={key:r['voltage_v'] for key,r in result.items()}
        interaction=v[True,True]-v[True,False]-v[False,True]+v[False,False]
        signal=v[True,True]-v[False,False]
        records.append(dict(frequency_hz=f,voltages={f'{a}-{b}':value for (a,b),value in v.items()},
            interaction_voltage_v=interaction,double_defect_signal_v=signal,
            interaction_relative_percent=float(100*np.linalg.norm(interaction)/max(np.linalg.norm(signal),1e-30)),
            maximum_power_balance_relative=max(r['power_balance_relative'] for r in result.values())))
    save(output/'two-defect-interaction.json',dict(records=records,
        scope='32x12 mm small periodic-y waveguide, two conformingly joined recess components, multiple scattering retained'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Use a new project outputs directory')
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('At least 2 GiB available RAM required')
    out.mkdir(parents=True);start=time.perf_counter()
    save(out/'configuration.json',dict(plate_m=[.016,.012,.003175],frequency_hz=FREQUENCIES,
        boundary='periodic y, discrete outgoing semi-infinite x waveguides, physical free z surfaces',
        pzt='synthetic 0.8 mm radius / 0.2 mm thickness NCE51, curved Q2 arcs, eight bodies in principal study',
        full_plate_simulations=0,runpod_operations=0,production_settings_modified=False))
    mat=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),mat,sectors=8)
    lead_checks(out)
    h=host();hi=host(False);results={}
    for name,modelhost in [('intact',hi),('defect',h)]:
        results[name],patch=study_case(name,modelhost,component,out)
        if name=='defect':reciprocity_checks(patch,out)
    for name,factors in [('nested-xy',(2,2,1)),('nested-z',(1,1,2))]:
        for suffix,base in [('intact',hi),('defect',h)]:
            refined=assemble_reference(nested_mesh(base.mesh,factors),MAT,10)
            results[name+'-'+suffix],_=study_case(name+'-'+suffix,refined,component,out)
    # Independently refine radial spacing while leaving circle polynomial fixed.
    for suffix,defective in [('intact',False),('defect',True)]:
        results['radial-'+suffix],_=study_case('radial-'+suffix,host(defective,radial=(2,3)),component,out,modal=False)
    interface_checks(out,component);bond_checks(out,component)
    sensitivities(out,component);multiple_defects(out,component)
    save(out/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,
        peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        full_plate_simulations=0,runpod_operations=0,production_validated=False,
        scope='Small periodic waveguide/component evidence, not isolated infinite-plate scattering validation'))
    print('Small accuracy study finished',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        import sys,traceback
        if '--output' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--output')+1]).resolve()
            if path.is_relative_to(ROOT/'outputs') and path.is_dir():save(path/'failure.json',dict(error=str(error),traceback=traceback.format_exc()))
        raise
