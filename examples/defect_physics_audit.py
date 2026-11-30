"""Accuracy-first SMALL defect/PZT audit. Never launches a full plate or RunPod.

Run: python -m examples.defect_physics_audit --output outputs/defect-physics-audit/run-001
Results are finite-component tests, not experimental or production validation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,csv,hashlib,json,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from traxis.config import Plate,CircularRecess,Material
from traxis.embedded_recess import make_embedded_recess_mesh
from traxis.recess_hex import make_recess_mesh
from traxis.mapped_tensor import build_system,local_action
from traxis.defect_accuracy import (assemble_reference,elastic_element,surface_interpolation,
    research_lamb_profile,incident_displacement,difference_metrics)
from traxis.defect_piezo_research import make_component,CoupledDefectReference,charge_diagnostics
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry

ROOT=Path(__file__).resolve().parents[1]
FREQUENCIES=[50000,100000,150000,200000,250000,300000]
PLATE=Plate(.024,.020,.003175)
MAT=Material()
CENTERS=[(.0035,.0035),(.012,.0035),(.0205,.0035),(.0035,.010),
         (.0205,.010),(.0035,.0165),(.012,.0165),(.0205,.0165)]


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,complex):return dict(real=value.real,imag=value.imag)
    if isinstance(value,(np.floating,np.integer,np.bool_)):return value.item()
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    return value


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(serial(value),indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)


def host(defective=True,*,quadrature=6,gll=False,radius=.003,depth=.0012,**refinement):
    settings=dict(geometry_order=2,angular_cells=1,radial_cells=(1,1),layers=(1,1),
        patch_bounds_m=(.006,.004,.018,.016),outer_cell_size_m=.02)
    settings.update(refinement)
    mesh=make_embedded_recess_mesh(PLATE,CircularRecess(.012,.010,radius,depth),2,
        defective=defective,**settings)
    return assemble_reference(mesh,MAT,quadrature,gll=gll)


def invariant_checks(h):
    mesh=h.mesh;ns=len(mesh.points_m);k=h.stiffness;m=h.mass;ones=np.ones(3*ns)
    rng=np.random.default_rng(883);x=rng.normal(size=3*ns)
    rigid=[]
    for axis in np.eye(3):
        for field in (np.broadcast_to(axis,(ns,3)),np.cross(axis,mesh.points_m-mesh.points_m.mean(axis=0))):
            u=field.T.ravel();rigid.append(float(np.linalg.norm(k@u)/max(np.linalg.norm(k.data)*np.linalg.norm(u),1e-300)))
    gradient=np.array([[.13,-.07,.02],[.04,.09,-.03],[-.05,.08,.11]])
    strain=(gradient+gradient.T)/2;lam,mu=MAT.lame;u=(mesh.points_m@gradient.T).T.ravel()
    expected=h.report['volume_m3']*(mu*np.sum(strain*strain)+lam*np.trace(strain)**2/2)
    top=surface_interpolation(mesh,np.array([[.004,.004],[.012,.01],[.02,.016]]))
    bottom_hole_rejected=False
    if mesh.defective:
        try:surface_interpolation(mesh,np.array([[.012,.010]]),'bottom')
        except ValueError:bottom_hole_rejected=True
    return dict(maximum_rigid_relative_residual=max(rigid),
        stiffness_symmetry_relative=float(sparse.linalg.norm(k-k.T)/sparse.linalg.norm(k)),
        mass_symmetry_relative=float(sparse.linalg.norm(m-m.T)/sparse.linalg.norm(m)),
        constant_translation_mass_relative_error=float(abs((ones@m@ones)/(3*MAT.density_kg_m3*h.report['volume_m3'])-1)),
        affine_energy_relative_error=float(abs(u@k@u/(2*expected)-1)),
        surface_affine_error_m=float(np.max(abs(top@mesh.points_m-np.array([[.004,.004,PLATE.thickness_m],[.012,.010,PLATE.thickness_m],[.02,.016,PLATE.thickness_m]])))),
        missing_bottom_contact_rejected=bottom_hole_rejected,
        random_elastic_energy_positive=bool(x@k@x>0),random_mass_positive=bool(x@m@x>0))


def element_checks(h):
    mesh=h.mesh;system=build_system(mesh,MAT);rows=[]
    for e in (0,len(mesh.element_nodes)//2,len(mesh.element_nodes)-1):
        k,m,_=elastic_element(mesh,e,MAT,6,gll=True);nl=len(m)
        old=np.vstack([local_action(np.eye(3*nl)[first:first+32],mesh.order,system.inverse_jacobians[e],system.volume_weights_m3[e],MAT)
                       for first in range(0,3*nl,32)])
        rows.append(dict(element=e,gll_stiffness_action_relative_error=float(np.linalg.norm(old-k.T)/np.linalg.norm(old)),
            gll_mass_diagonal_relative_error=float(np.linalg.norm(m-np.diag(MAT.density_kg_m3*system.volume_weights_m3[e]))/np.linalg.norm(m))))
    return rows


def lamb_checks():
    rows=[]
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            p=research_lamb_profile(f,PLATE.thickness_m,mode,MAT)
            rows.append(dict(frequency_hz=f,mode=mode,wavelength_m=2*np.pi/p.wavenumber_rad_m,
                surface_traction_normalized=float(np.linalg.norm(p.traction(np.array([-PLATE.thickness_m/2,PLATE.thickness_m/2])))/(MAT.young_pa*p.wavenumber_rad_m)),
                navier_relative_residual=p.navier_relative_residual(np.linspace(-PLATE.thickness_m/2,PLATE.thickness_m/2,31))))
        rows.append(dict(frequency_hz=f,mode='SH0',wavelength_m=MAT.bulk_speeds_m_s[1]/f,
            surface_traction_normalized=0.,navier_relative_residual=0.))
    return rows


def quadrature_checks():
    """Stiffness rational mapping integrands need convergence, not degree counting."""
    rows=[]
    for p in (2,3,4,5):
        mesh=make_recess_mesh(PLATE,CircularRecess(.012,.01,.003,.0012),p,geometry_order=min(p,3))
        # A curved annular cell; reference geometry fixed for each p.
        e=int(np.flatnonzero(mesh.cell_faces>=5)[0])
        truth_k,truth_m,_=elastic_element(mesh,e,MAT,12)
        for q in sorted({p+1,p+3,10}):
            k,m,_=elastic_element(mesh,e,MAT,q)
            rows.append(dict(order=p,geometry_order=mesh.geometry_order,element=e,rule='Gauss',points_per_axis=q,
                stiffness_relative_percent=float(100*np.linalg.norm(k-truth_k)/np.linalg.norm(truth_k)),
                mass_relative_percent=float(100*np.linalg.norm(m-truth_m)/np.linalg.norm(truth_m))))
        k,m,_=elastic_element(mesh,e,MAT,gll=True)
        rows.append(dict(order=p,geometry_order=mesh.geometry_order,element=e,rule='GLL',points_per_axis=p+1,
            stiffness_relative_percent=float(100*np.linalg.norm(k-truth_k)/np.linalg.norm(truth_k)),
            mass_relative_percent=float(100*np.linalg.norm(m-truth_m)/np.linalg.norm(truth_m))))
    return rows


def voltage_sweep(model,output,name,*,loads=None):
    records=[];values=[]
    for f in FREQUENCIES:
        tick=time.perf_counter();r=model.solve(f,driven={0:1.},loads=loads)
        if r['residual']>1e-8:raise ArithmeticError('Coupled harmonic solve residual too large')
        charges=[charge_diagnostics(model.component,t@r['displacement']) for t in model.maps]
        records.append(dict(frequency_hz=f,seconds=time.perf_counter()-tick,voltage_v=r['voltage_v'],
            generated_charge_c=r['generated_charge_c'],free_electrode_charge_c=r['free_electrode_charge_c'],
            residual=r['residual'],stored_elastic_energy_j=r['stored_elastic_energy_j'],kinetic_energy_j=r['kinetic_energy_j'],
            factor_storage_bytes=r['factor_storage_bytes'],charge=charges))
        values.append(r['voltage_v'])
        np.savez_compressed(output/f'{name}-{f//1000}khz.npz',displacement=r['displacement'],voltage_v=r['voltage_v'],
            generated_charge_c=r['generated_charge_c'],centers_xy_m=model.centers)
    save(output/f'{name}.json',dict(host=model.host.report,ports=len(model.cap),dofs=model.ndof,
        capacitance_f=model.cap,interface=model.interface_checks,records=records))
    return np.asarray(values),records


def mode_scattering(h,component,output):
    model=CoupledDefectReference(h,component,[CENTERS[0]])
    reference=CoupledDefectReference(host(False),component,[CENTERS[0]])
    rows=[];angles=np.linspace(0,2*np.pi,12,endpoint=False)
    target=np.c_[.012+.008*np.cos(angles),.010+.007*np.sin(angles)]
    probes=[surface_interpolation(m.host.mesh,target) for m in (model,reference)]
    for frequency in FREQUENCIES:
        for mode in ('S0','A0','SH0'):
            fields=[];voltages=[]
            for m in (model,reference):
                mesh=m.host.mesh;xyz=mesh.points_m;ns=len(xyz);tol=1e-12
                edge=np.flatnonzero((abs(xyz[:,0])<tol)|(abs(xyz[:,0]-PLATE.width_m)<tol)|
                    (abs(xyz[:,1])<tol)|(abs(xyz[:,1]-PLATE.height_m)<tol))
                u=incident_displacement(xyz,frequency,PLATE.thickness_m,mode,MAT)
                fixed=np.concatenate([edge+c*ns for c in range(3)])
                result=m.solve(frequency,prescribed=dict(zip(fixed,u[fixed])))
                if result['residual']>1e-8:raise ArithmeticError('Modal component solve residual too large')
                fields.append(result['displacement'][:3*ns].reshape(3,ns));voltages.append(result['voltage_v'][0])
            scattered=(probes[0]@fields[0].T-probes[1]@fields[1].T).T
            # These components are observations, NOT energy-normalized modal coefficients.
            radial=np.cos(angles)*scattered[0]+np.sin(angles)*scattered[1]
            tangential=-np.sin(angles)*scattered[0]+np.cos(angles)*scattered[1]
            rows.append(dict(frequency_hz=frequency,incident_mode=mode,receiver_voltage_v=voltages,
                defect_voltage_difference_v=voltages[0]-voltages[1],angular_radial_displacement_m=radial,
                angular_transverse_displacement_m=tangential,angular_normal_displacement_m=scattered[2]))
            print(f'Mode test {mode} {frequency//1000} kHz saved',flush=True)
    save(output/'finite-patch-modal-scattering.json',dict(angles_rad=angles,records=rows,
        warning='Finite reflecting driven patch. Displacement components are not separated modal S-matrix amplitudes.'))


def temporal_reference(component,output):
    """Clamped contact PZT: full-spectrum exact transient vs central difference.

    This isolates temporal/voltage error, NOT a validation of production LTS.
    """
    n=len(component.mesh.points_m);free=np.concatenate([component.free+c*n for c in range(3)])
    k=component.stiffness+np.outer(component.g,component.g)/component.capacitance_f
    m=sparse.block_diag([component.scalar_mass]*3).toarray()
    lam,v=eigh(k[np.ix_(free,free)],m[np.ix_(free,free)])
    if np.min(lam)<=0:raise ArithmeticError('Clamped PZT is not positive definite')
    omega=np.sqrt(lam);limit=2/omega.max();g=component.g[free];projection=v.T@g
    rows=[];duration=8e-6
    # Modal diagonalization is complete: no reduced modes or frequency filtering.
    for f in FREQUENCIES:
        w=2*np.pi*f
        for dt_requested in (4.7e-9,2.35e-9,1.175e-9):
            steps=int(np.ceil(duration/dt_requested));dt=duration/steps;t=np.arange(steps+1)*dt
            if dt>=limit:rows.append(dict(frequency_hz=f,dt_s=dt,stable=False));continue
            ratio=lam-w*w
            exact=projection[:,None]*(np.sin(w*t)[None,:]-(w/omega)[:,None]*np.sin(omega[:,None]*t))/ratio[:,None]
            q=np.zeros_like(exact);q[:,1]=projection*w*dt**3/6
            for j in range(1,steps):q[:,j+1]=2*q[:,j]-q[:,j-1]+dt*dt*(projection*np.sin(w*t[j])-lam*q[:,j])
            voltage=projection@q/component.capacitance_f;truth=projection@exact/component.capacitance_f
            energy=.5*np.sum(lam[:,None]*q*q,axis=0)
            rows.append(dict(frequency_hz=f,dt_s=dt,stable=True,steps=steps,
                voltage_relative_l2_percent=float(100*np.linalg.norm(voltage-truth)/np.linalg.norm(truth)),
                maximum_elastic_energy_j=float(energy.max()),global_central_difference_limit_s=float(limit)))
    save(output/'temporal-component-reference.json',dict(records=rows,scope='Clamped full-spectrum PZT, forced 8 us sine from rest, exact analytic solution. Not LTS.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--extended',action='store_true',help='Also small directional/geometry/incident-mode sweeps')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or out.exists():raise ValueError('Use a NEW project outputs directory')
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('At least 2 GiB currently available RAM required')
    out.mkdir(parents=True);started=time.perf_counter()
    save(out/'configuration.json',dict(plate=asdict(PLATE),material=asdict(MAT),frequencies_hz=FREQUENCIES,
        centers_xy_m=CENTERS,actuation='1 V ideal electrode source at port 0',receiver='open circuit',
        pzt='NCE51 nominal reference, radius 1.2 mm thickness 0.2 mm, FOUR-sided polygon Q2/rings1/layers1, NOT production or user hardware',
        damping='lossless',boundary='free finite component except explicitly prescribed incident-mode boundaries',
        purpose='numerical physics audit, deliberately coarse small models; not full-plate validation'))
    h=host();proofs=dict(invariants=invariant_checks(h),gll_existing_equivalence=element_checks(h),lamb=lamb_checks())
    print('Elastic invariants and exact S0/A0/SH0 profiles checked',flush=True)
    from examples.defect_native_reference import compare,compare_piezo
    small=make_recess_mesh(Plate(.012,.012,.003175),CircularRecess(.006,.006,.002,.0012),2,geometry_order=2)
    proofs['ngsolve']=compare(small,MAT,6);save(out/'verification.json',proofs)
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=make_component(DiskGeometry((0.,0.),.0012,.0002,'top',1),material,sectors=4)
    model=CoupledDefectReference(h,component,CENTERS)
    proofs['ngsolve_piezo']=compare_piezo(component)
    from examples.defect_electrical_checks import checks
    proofs['electrical']=checks(component,model)
    proofs['curved_quadrature']=quadrature_checks()
    save(out/'verification.json',proofs)
    base,records=voltage_sweep(model,out,'gauss6-defect')
    intact,_=voltage_sweep(CoupledDefectReference(host(False),component,CENTERS),out,'gauss6-intact')
    delta=base-intact;comparisons=[]
    cases=[('gauss4',dict(quadrature=4)),('gauss8',dict(quadrature=8)),
        ('gauss10',dict(quadrature=10)),('gauss12',dict(quadrature=12)),('gll',dict(gll=True))]
    if args.extended:
        cases.extend([('radial',dict(radial_cells=(2,2))),('circumferential',dict(angular_cells=2)),
            ('thickness',dict(layers=(2,2))),('exterior',dict(outer_cell_size_m=.003))])
    for name,settings in cases:
        print('Starting SMALL reference:',name,flush=True)
        hd=host(**settings);md=CoupledDefectReference(hd,component,CENTERS)
        if name in ('radial','circumferential','thickness','exterior') and hd.report['dofs']==h.report['dofs']:
            raise ArithmeticError('A requested spatial refinement did not actually change the mesh')
        vd,_=voltage_sweep(md,out,name+'-defect')
        vi,_=voltage_sweep(CoupledDefectReference(host(False,**settings),component,CENTERS),out,name+'-intact')
        for j,f in enumerate(FREQUENCIES):
            for port in range(1,len(CENTERS)):
                row=dict(configuration=name,frequency_hz=f,port=port,
                    voltage_absolute_difference_v=float(abs(vd[j,port]-base[j,port])),
                    voltage_relative_percent=float(100*abs(vd[j,port]-base[j,port])/max(abs(base[j,port]),1e-15)),
                    defect_difference_absolute_error_v=float(abs((vd[j,port]-vi[j,port])-delta[j,port])),
                    defect_difference_relative_percent=float(100*abs((vd[j,port]-vi[j,port])-delta[j,port])/max(abs(delta[j,port]),1e-15)),
                    phase_difference_deg=float(np.angle(vd[j,port]/base[j,port],deg=True)),
                    reference_defect_signal_v=float(abs(delta[j,port])),reference_voltage_v=float(abs(base[j,port])))
                comparisons.append(row)
        save(out/'comparisons.json',comparisons)
        save(out/'progress.json',dict(stage='harmonic numerical sensitivity',last_completed=name,
            elapsed_seconds=time.perf_counter()-started))
    # All passive bodies are retained in the main model. This diagnostic removes
    # seven bodies and compares its actuator dynamics, not a fake voltage probe.
    solo=CoupledDefectReference(h,component,[CENTERS[0]])
    passive=[]
    for f,record in zip(FREQUENCIES,records):
        r=solo.solve(f,driven={0:1.})
        passive.append(dict(frequency_hz=f,all_bodies_charge_c=record['generated_charge_c'][0],
            actuator_only_charge_c=r['generated_charge_c'][0],
            relative_charge_change_percent=float(100*abs(record['generated_charge_c'][0]-r['generated_charge_c'][0])/max(abs(r['generated_charge_c'][0]),1e-30))))
    save(out/'passive-body-effect.json',passive)
    loaded,_=voltage_sweep(model,out,'declared-1megohm-100pf',loads={j:(1e6,100e-12) for j in range(1,len(CENTERS))})
    save(out/'loading-sensitivity.json',dict(assumption='Illustrative 1 Mohm || 100 pF, not an identified instrument',
        voltage_relative_percent=100*abs(loaded-base)/np.maximum(abs(base),1e-15)))
    temporal_reference(component,out)
    if args.extended:
        mode_scattering(h,component,out)
        geometry=[]
        for radius in (.002,.003,.004):
            for depth in (.0006,.0012,.0025):
                hr=host(radius=radius,depth=depth);mr=CoupledDefectReference(hr,component,CENTERS)
                v,_=voltage_sweep(mr,out,f'r{radius*1e3:g}-d{depth*1e3:g}')
                control=CoupledDefectReference(host(False,radius=radius,depth=depth),component,CENTERS)
                vi,_=voltage_sweep(control,out,f'r{radius*1e3:g}-d{depth*1e3:g}-intact')
                geometry.append(dict(radius_m=radius,depth_m=depth,voltage_v=v,intact_voltage_v=vi,
                    defect_voltage_difference_v=v-vi,report=hr.report))
        save(out/'geometry-sensitivity.json',geometry)
    with (out/'comparisons.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot(np.array(FREQUENCIES)/1000,abs(base[:,1:]),marker='o')
    ax.set(xlabel='Frequency (kHz)',ylabel='Receiver voltage magnitude per 1 V drive (V)',title='Small finite defect model: open-circuit ports 1–7')
    fig.tight_layout();fig.savefig(out/'voltage-sensitivity.png',dpi=150);plt.close(fig)
    checks=[proofs['invariants']['maximum_rigid_relative_residual']<1e-12,
        proofs['invariants']['affine_energy_relative_error']<1e-10,
        proofs['ngsolve']['maximum_stiffness_relative_l2']<1e-10,
        proofs['ngsolve']['maximum_mass_relative_l2']<1e-10,
        proofs['ngsolve_piezo']['maximum_relative_error']<1e-10,
        max(r['voltage_relative_error'] for r in proofs['electrical']['uncondensed_vs_condensed'])<1e-8,
        max(r['relative_balance_error'] for r in proofs['electrical']['passive_power'])<1e-8,
        max(r['gll_stiffness_action_relative_error'] for r in proofs['gll_existing_equivalence'])<1e-10,
        max(r['charge_reconstruction_relative_error'] for row in records for r in row['charge'])<1e-9]
    report=dict(completed=True,verification_passed=all(checks),verification_checks=checks,
        total_seconds=time.perf_counter()-started,peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        production_validated=False,full_plate_simulations=0,runpod_operations=0)
    save(out/'summary.json',report);print(json.dumps(report,indent=2),flush=True)
    if not all(checks):raise ArithmeticError('Component verification failed; read saved evidence')


if __name__=='__main__':
    try:main()
    except Exception as error:
        import sys,traceback
        if '--output' in sys.argv:
            failed=Path(sys.argv[sys.argv.index('--output')+1]).resolve()
            if failed.is_relative_to(ROOT/'outputs') and failed.is_dir():
                save(failed/'failure.json',dict(error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc()))
        raise
