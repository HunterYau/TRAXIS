"""Isolate local aluminum contact resolution in small radiating defect cells.

All eight bodies retained. Reuse completed coarse references. No full plate,
shortened full plate, GPU job or RunPod operation is launched by this script.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,hashlib,time
from pathlib import Path
import numpy as np
import psutil
from traxis.defect_local_refinement_research import LocalContactHost,couple_local
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.defect_bond_research import curved_component
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,cell_for,CENTERS,MAT
from examples.defect_physics_audit import ROOT,FREQUENCIES,save

CASES=[dict(name=f'q2-both-{n}',order=2,region='both',subdivisions=n) for n in (2,4,6)]
CASES += [dict(name=f'q3-{region}-{n}',order=3,region=region,subdivisions=n)
          for region,n in [('source',2),('source',4),('receiver',2),('receiver',4),('both',2)]]


def region(case):
    if case['region']=='source':return [0.,0.,.006,.004],[CENTERS[0]]
    if case['region']=='receiver':return [.006,0.,.010,.004],[CENTERS[1]]
    return [0.,0.,.010,.004],[CENTERS[0],CENTERS[1]]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if (out.exists() and not args.resume) or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Use a new project outputs directory or explicit --resume')
    out.mkdir(parents=True,exist_ok=args.resume);start=time.perf_counter();bases={(p,d):host(d,order=p) for p in (2,3) for d in (False,True)}
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),material,sectors=8)
    body_dofs=3*len(component.free)*len(CENTERS);schedule=[]
    for case in CASES:
        bounds,centers=region(case)
        for defective in (False,True):
            screen=LocalContactHost(bases[case['order'],defective],MAT,bounds,centers,
                cells_per_width=case['subdivisions'],max_joint_dofs=13000-body_dofs,preflight=True).screen
            schedule.append({**case,**screen,'defective':defective,'joint_dofs':screen['host_vector_dofs']+body_dofs})
    save(out/'schedule.json',dict(cases=schedule,frequencies_hz=FREQUENCIES,component=component.report,
        source_voltage_v=1.,all_eight_transducers_present=True,receiver_ports=list(range(1,8)),
        geometry_and_materials_fixed=True,full_plate_simulations=0,runpod_operations=0,
        numerical_acceptance_thresholds_modified=False))
    print('Preflight:',len(CASES),'contact configurations; joint DOFs',min(r['joint_dofs'] for r in schedule),'to',max(r['joint_dofs'] for r in schedule),flush=True)
    if args.preflight_only:return
    cells={p:cell_for(bases[p,True].mesh) for p in (2,3)};rows=[];baselines=[]
    for p in (2,3):
        folder=ROOT/'outputs/defect-physics-phase2'/('run-001' if p==2 else 'order-001')
        for defective in (False,True):
            name=('defect' if defective else 'intact') if p==2 else f'q3-'+('defect' if defective else 'intact')
            for f in FREQUENCIES:
                path=folder/f'{name}-{f}-voltage.npz';data=np.load(path)
                baselines.append(dict(order=p,defective=defective,frequency_hz=f,voltage_v=data['voltage_v'],
                    source_path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save(out/'reused-baselines.json',baselines)
    for case in CASES:
        bounds,centers=region(case)
        for defective in (False,True):
            state='defect' if defective else 'intact';folder=out/f'{case["name"]}-{state}';folder.mkdir(exist_ok=args.resume)
            assembly=time.perf_counter();local=LocalContactHost(bases[case['order'],defective],MAT,bounds,centers,
                cells_per_width=case['subdivisions'],max_joint_dofs=13000-body_dofs)
            model=couple_local(local,component,CENTERS);patch=OpenCoupledPatch(model,cells[case['order']])
            initialization_seconds=time.perf_counter()-assembly
            save(folder/'configuration.json',dict(**case,defective=defective,host=local.report,component=component.report,
                joint_dofs=model.ndof,initialization_seconds=initialization_seconds))
            np.savez_compressed(folder/'host-mapping.npz',free_points_m=local.mesh.points_m,
                expanded_points_m=local.expanded_mesh.points_m,element_nodes=local.expanded_mesh.element_nodes,
                p_data=local.prolongation.data,p_indices=local.prolongation.indices,p_indptr=local.prolongation.indptr,p_shape=local.prolongation.shape)
            for f in FREQUENCIES:
                path=folder/f'{f}.npz';record=folder/f'{f}.json'
                if args.resume and path.exists() and record.exists():
                    import json
                    rows.append(json.loads(record.read_text()));print('Preserved completed',case['name'],state,f,flush=True);continue
                tick=time.perf_counter();r=patch.solve(f,driven={0:1.})
                if r['residual']>1e-8 or r['power_balance_relative']>1e-6:raise ArithmeticError('Local component fails algebraic or power check')
                np.savez_compressed(path,joint_displacement_m=r['displacement'],host_expanded_displacement_m=local.expand(r['displacement'][:3*local.n]),
                    voltage_v=r['voltage_v'],electrode_charge_c=r['free_electrode_charge_c'])
                entry=dict(configuration=case['name'],order=case['order'],region=case['region'],subdivisions=case['subdivisions'],
                    defective=defective,frequency_hz=f,voltage_v=r['voltage_v'],power_source_w=r['power_source_w'],
                    power_balance_relative=r['power_balance_relative'],linear_residual=r['residual'],
                    solve_seconds=time.perf_counter()-tick,initialization_seconds=initialization_seconds,joint_dofs=model.ndof,
                    peak_process_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss))
                save(record,entry);rows.append(entry)
                print(f'{case["name"]} {state}: {f//1000} kHz complete',flush=True)
            if defective and case['name'] in ('q2-both-6','q3-source-4'):
                save(folder/'element-spectral-bound.json',local.element_spectral_bound(MAT))
            save(out/'results.json',rows)
            del patch,model,local;gc.collect()
    save(out/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,
        peak_process_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        production_settings_modified=False,physically_validated=False))


if __name__=='__main__':
    try:main()
    except Exception as error:
        import sys,traceback
        if '--output' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--output')+1]).resolve()
            if out.is_relative_to(ROOT/'outputs') and out.is_dir():save(out/'failure.json',dict(error=str(error),traceback=traceback.format_exc()))
        raise
