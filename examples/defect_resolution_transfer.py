"""Reference-driven spatial audit; only bounded 6-mm harmonic components."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,hashlib,json,time,subprocess,sys
from copy import deepcopy
from pathlib import Path
import numpy as np
import psutil
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches,ContactCoupon
from traxis.defect_component_transfer_research import recessed_host,SparsePortDefectComponent,stacked_contact_mesh,five_angular_mesh
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_interface_mechanism import schedule,GRADING,DEPTHS
from examples.defect_physics_audit import ROOT,FREQUENCIES,save

OLD=ROOT/'outputs/defect-interface-mechanism/coupons-001'
REFERENCE_NAMES=['quarter-edge3-angular3-deep4','quarter-edge4-angular3-deep4',
    'quarter-edge3-angular4-deep4','quarter-edge3-angular3-deep8']
FLOOR=.00049375


def descriptor(case):
    return dict(host=dict(angular=case['host_h'],grading=case['grading'],
        z_m=np.sort(.003175-DEPTHS[case['z']]*.001).tolist()),
        pzt=dict(angular=case['pzt_h'],grading=case['grading'],z_m=case['pzt_z_m']))


def configurations():
    old={c['name']:c for c in schedule('all')};base=descriptor(old[REFERENCE_NAMES[0]])
    l2=deepcopy(base);l2['host']['grading']='edge2';l2['pzt']['grading']='edge2'
    l2['host']['z_m']=np.sort(.003175-np.r_[0,.01,.04,.12,.4,np.linspace(1.2,3.175,5)]*.001).tolist()
    l2['pzt']['z_m']=(np.array([0,.01,.04,.1,.2])*.001).tolist()
    l1=deepcopy(l2);l1['host']['grading']='edge1';l1['pzt']['grading']='edge1'
    l1['host']['z_m']=np.sort(.003175-np.r_[0,.04,.12,.4,np.linspace(1.2,3.175,5)]*.001).tolist()
    l1['pzt']['z_m']=(np.array([0,.04,.1,.2])*.001).tolist()
    cases={'balanced-10um':dict(**l2,method='nested'),'balanced-40um':dict(**l1,method='nested')}
    cases['aluminum-10um-pzt-reference']=dict(host=deepcopy(l2['host']),pzt=deepcopy(base['pzt']),method='nested')
    cases['aluminum-reference-pzt-10um']=dict(host=deepcopy(base['host']),pzt=deepcopy(l2['pzt']),method='nested')
    cases['legacy-aluminum-reference-pzt-10um']=dict(host=deepcopy(base['host']),pzt=deepcopy(l2['pzt']),method='legacy_nodal')
    pz=deepcopy(base);pz['pzt']['z_m']=l2['pzt']['z_m']
    cases['pzt-thickness-10um']=dict(**pz,method='nested')
    az=deepcopy(base);az['host']['z_m']=l2['host']['z_m']
    cases['aluminum-thickness-10um']=dict(**az,method='nested')
    angle=deepcopy(l2);angle['host']['angular']=2;angle['pzt']['angular']=2
    cases['balanced-angular2']=dict(**angle,method='nested')
    cases['reference-port']=dict(**base,method='nested')
    for name in REFERENCE_NAMES:cases[name]=dict(**descriptor(old[name]),method='raw-reference')
    # A defect creates a NEW floor/wall edge. Contact-only intact references
    # cannot certify its through-thickness resolution. These bounded controls
    # retain deep8 bulk resolution and grade at the physical defect floor.
    for spacing in (10,5):
        case=deepcopy(cases[REFERENCE_NAMES[3]]);case['method']='nested'
        case['host']['z_m']=np.sort(np.r_[case['host']['z_m'],FLOOR+np.array([-1,1])*spacing*1e-6]).tolist()
        cases[f'defect-floor{spacing}um']=case
    floor4=deepcopy(cases[REFERENCE_NAMES[0]]);floor4['method']='nested'
    floor4['host']['z_m']=np.sort(np.r_[floor4['host']['z_m'],FLOOR+np.array([-1,1])*10e-6]).tolist()
    cases['defect-floor10um-deep4']=floor4
    for bulk in (12,16):
        case=deepcopy(cases['defect-floor5um'])
        case['host']['z_m']=np.sort(np.r_[.003175-np.r_[0,.0025,.01,.04,.12,.4,np.linspace(1.2,3.175,bulk+1)]*.001,FLOOR+np.array([-1,1])*5e-6]).tolist()
        case['host']['stacked_component']=True
        cases[f'defect-floor5um-deep{bulk}']=case
    candidate=deepcopy(cases['balanced-10um'])
    candidate['host']['z_m']=np.sort(np.r_[.003175-np.r_[0,.01,.04,.12,.4,np.linspace(1.2,3.175,17)]*.001,FLOOR+np.array([-1,1])*5e-6]).tolist()
    candidate['host']['stacked_component']=True
    cases['balanced-defect-floor5um-deep16']=candidate
    accurate=deepcopy(cases['defect-floor5um-deep16'])
    accurate['host']['z_m']=[z for z in accurate['host']['z_m'] if abs(z-(.003175-2.5e-6))>1e-13]
    cases['aluminum-thickness10um-defect-floor5um-deep16']=accurate
    for bulk in (12,16):
        case=deepcopy(cases[f'defect-floor5um-deep{bulk}'])
        case['host']['z_m']=[z for z in case['host']['z_m'] if min(abs(z-(FLOOR+np.array([-1,1])*5e-6)))>1e-13]
        case['host']['z_m']=np.sort(np.r_[case['host']['z_m'],FLOOR+np.array([-1,1])*2.5e-6]).tolist()
        cases[f'defect-floor2p5um-deep{bulk}']=case
    angular=deepcopy(cases['defect-floor2p5um-deep12']);angular['host']['angular']=4;angular['pzt']['angular']=4
    cases['defect-floor2p5um-deep12-angular4']=angular
    for angular in (4,5):
        case=deepcopy(cases['defect-floor5um'])
        case['host']['z_m']=[z for z in case['host']['z_m'] if min(abs(z-(FLOOR+np.array([-1,1])*5e-6)))>1e-13]
        case['host']['z_m']=np.sort(np.r_[case['host']['z_m'],FLOOR+np.array([-1,1])*2.5e-6]).tolist()
        case['host']['angular']=angular;case['pzt']['angular']=angular;case['host']['stacked_component']=True
        cases[f'defect-floor2p5um-deep8-angular{angular}']=case
    for angular,bulk in ((4,16),(5,12)):
        case=deepcopy(cases[f'defect-floor2p5um-deep{bulk}'])
        case['host']['angular']=angular;case['pzt']['angular']=angular;case['host']['streamed_component']=True
        cases[f'defect-floor2p5um-deep{bulk}-angular{angular}']=case
    finest=deepcopy(cases['defect-floor2p5um-deep16-angular4']);finest['host']['angular']=5;finest['pzt']['angular']=5
    finest['host']['extended_memory']=True
    cases['defect-floor2p5um-deep16-angular5']=finest
    endpoint=deepcopy(cases['defect-floor2p5um-deep16-angular4']);endpoint['host']['extended_memory']=True
    endpoint['host']['z_m']=np.sort(np.r_[.003175-np.r_[0,.0025,.01,.04,.12,.4,np.linspace(1.2,3.175,21)]*.001,FLOOR+np.array([-1,1])*2.5e-6]).tolist()
    cases['defect-floor2p5um-deep20-angular4']=endpoint
    return cases


def meshes(case,patches,count,depth):
    def one(spec,p):
        if spec.get('stacked_component'):
            result=stacked_contact_mesh(p,spec['angular'],spec['z_m'],grading=GRADING[spec['grading']])
            result.streamed_component=spec.get('streamed_component',False)
            return result
        if spec['angular']==5:return five_angular_mesh(p,5,spec['z_m'],grading=GRADING[spec['grading']])
        return mesh_from_patches(p,spec['angular'],spec['z_m'],grading=GRADING[spec['grading']],half_y=True,quarter_voltage=True,max_vector_dofs=36000)
    return recessed_host(one(case['host'],patches),depth),one(case['pzt'],patches[:count])


def voltage_reference(name,f,mode):
    path=OLD/name/f'{f}.json';record=json.loads(path.read_text())
    z=next(r['voltage_v'] for r in record['results'] if r['mode']==mode)
    return complex(z['real'],z['imag'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--group',choices=['saved-residuals','candidates','defect-references','defect-candidates','odd-intact','odd-defect'],required=True)
    parser.add_argument('--cases',nargs='+');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--frequencies',nargs='+',type=int,default=FREQUENCIES)
    parser.add_argument('--isolate-frequencies',action='store_true',help='Release native factorization allocations by using one fresh worker per case/frequency')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or (out.exists() and not args.resume):raise ValueError('New project output or explicit resume required')
    out.mkdir(parents=True,exist_ok=args.resume);cases=configurations();frequencies=args.frequencies
    if len(set(frequencies))!=len(frequencies) or any(f not in FREQUENCIES for f in frequencies):raise ValueError('Only the six requested frequencies are permitted')
    names=args.cases or (REFERENCE_NAMES if args.group in ('saved-residuals','defect-references') else
        ['balanced-10um','reference-port'] if args.group in ('defect-candidates','odd-intact','odd-defect') else [n for n in cases if n not in REFERENCE_NAMES and n!='reference-port' and not n.startswith('defect-floor') and not n.endswith('deep16')])
    if args.isolate_frequencies:
        save(out/f'isolated-execution-{args.group}.json',dict(cases=names,frequencies_hz=frequencies,
            policy='Fresh process per frequency; completed records are reused; additional initialization is recorded'))
        for name in names:
            for f in frequencies:
                argv=['defect_resolution_transfer','--output',str(out),'--group',args.group,'--cases',name,'--frequencies',str(f),'--resume']
                code=f"import sys,runpy;sys.path.insert(0,{str(ROOT)!r});sys.argv={argv!r};runpy.run_module('examples.defect_resolution_transfer',run_name='__main__')"
                subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True)
        return
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,c=base_patches(pm)
    physical_fingerprint=dict(aluminum=vars(Material()),pzt_profile_sha256=hashlib.sha256((ROOT/'configs/pzt/nce51-noliac-ver1404.json').read_bytes()).hexdigest(),
        quadrature=6,precision='FP64/complex128',formulation='exact-existing-port-equations-v1')
    depth=FLOOR if args.group.startswith('defect-') or args.group=='odd-defect' else 0.
    parity='odd' if args.group.startswith('odd-') else 'even'
    save(out/f'plan-{args.group}.json',dict(cases={n:cases[n] for n in names},depth_m=depth,frequencies_hz=frequencies,
        modes=['S0','A0'],physical_domain_m=[.006,.006,.003175],pzt_radius_m=.0008,pzt_thickness_m=.0002,
        parity=parity,precision='FP64/complex128',full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    for name in names:
        case=cases[name];folder=out/args.group/name;folder.mkdir(parents=True,exist_ok=True)
        expected_method='shared' if args.group=='defect-references' else 'nested' if args.group=='saved-residuals' else case['method']
        previous_path=folder/'configuration.json'
        if previous_path.exists():
            previous_record=json.loads(previous_path.read_text())
            if previous_record['host']!=case['host'] or previous_record['pzt']!=case['pzt'] or previous_record['depth_m']!=depth:
                raise ValueError('Existing case has different mesh/geometry settings; use a new output instead of mixing cached arrays')
            if previous_record.get('coupling_method',previous_record['model']['method'])!=expected_method or previous_record.get('parity',parity)!=parity:
                raise ValueError('Existing case has a different coupling or parity formulation; use a new output')
            if previous_record.get('physical_fingerprint',physical_fingerprint)!=physical_fingerprint:
                raise ValueError('Existing case has different material/formulation settings; use a new output')
            if 'physical_fingerprint' not in previous_record:
                manifest=out.parent/'sources-before.json'
                baseline=json.loads(manifest.read_text()) if manifest.exists() else {}
                if any(baseline.get(p)!=hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ('traxis/config.py','configs/pzt/nce51-noliac-ver1404.json')):
                    raise ValueError('Legacy cache lacks a matching frozen material baseline; use a new output')
        if args.group!='saved-residuals' and any((folder/f'{f}.json').exists() and not (folder/f'{f}.npz').exists() for f in frequencies):
            raise IOError('A completed result is missing its field archive; preserve the folder and investigate before resuming')
        if all((folder/f'{f}.json').exists() for f in frequencies):print('Preserved',args.group,name,flush=True);continue
        available=psutil.virtual_memory().available
        if available<3*2**30:raise MemoryError('Need 3 GiB available RAM before component initialization')
        if case['host'].get('streamed_component') and available<3.5*2**30:raise MemoryError('Extended component estimated below 3 GiB peak; require 3.5 GiB available RAM')
        if case['host'].get('extended_memory') and available<4.*2**30:raise MemoryError('Combined finest reference estimated at 3.6 GiB peak; require 4 GiB available RAM')
        started=time.perf_counter();h,b=meshes(case,patches,count,depth)
        raw=args.group=='defect-references'
        method='nested' if args.group=='saved-residuals' else case['method']
        model=ContactCoupon(h,b,Material(),pm,patches,count,method='shared',factor_ordering='MMD_AT_PLUS_A') if raw else SparsePortDefectComponent(h,b,Material(),pm,method=method)
        config_path=folder/'configuration.json';previous=json.loads(config_path.read_text()) if config_path.exists() else None
        elapsed=time.perf_counter()-started
        attempts=(previous.get('initialization_attempts_seconds',[previous['initialization_seconds']]) if previous else [])+[elapsed]
        save(config_path,dict(name=name,host=case['host'],pzt=case['pzt'],depth_m=depth,
            implementation='previous raw shared-node reference' if raw else 'separate sparse lift of existing defect port equations',
            model=model.report,initialization_seconds=elapsed,initialization_attempts_seconds=attempts,
            physical_fingerprint=physical_fingerprint,coupling_method=expected_method,parity=parity,
            initialization_history_complete=previous.get('initialization_history_complete',False) if previous else True,
            available_ram_before_bytes=available))
        np.savez_compressed(folder/'mesh.npz',host_points_m=h.points_m,host_elements=h.element_nodes,pzt_points_m=b.points_m,pzt_elements=b.element_nodes)
        for f in frequencies:
            record=folder/f'{f}.json'
            if record.exists():continue
            tick=time.perf_counter()
            if args.group=='saved-residuals':
                path=OLD/name/f'{f}.npz';data=np.load(path);rows=[]
                for mode in ('S0','A0'):
                    phi=np.zeros(len(b.points_m),complex);unknown=data[f'{mode}_potential_v'];phi[model.inside]=unknown[:-1]
                    upper=np.flatnonzero(abs(b.points_m[:,2]-b.points_m[:,2].max())<1e-14);phi[upper]=unknown[-1]
                    check=model.saved_field_residual(f,data[f'{mode}_displacement_m'],phi,unknown[-1])
                    if not np.isfinite(list(check.values())).all() or max(check.values())>1e-9:raise ArithmeticError('Saved reference fails equivalent port equations')
                    rows.append(dict(mode=mode,voltage_v=unknown[-1],**check))
                save(record,dict(results=rows,source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mechanical_solve_performed=False))
            elif args.group=='defect-candidates' and name=='reference-port':
                # The reference already exists in the independent raw basis.
                # Verify the exact port equations instead of repeating its LU.
                path=out/'defect-references'/REFERENCE_NAMES[0]/f'{f}.npz';data=np.load(path);arrays={};rows=[]
                for mode in ('S0','A0'):
                    unknown=data[f'{mode}_potential_v'];phi=np.zeros(len(b.points_m),complex)
                    phi[model.inside]=unknown[:-1];phi[abs(b.points_m[:,2]-b.zknots[-1])<1e-14]=unknown[-1]
                    u=data[f'{mode}_displacement_m'];check=model.saved_field_residual(f,u,phi,unknown[-1])
                    if not np.isfinite(list(check.values())).all() or max(check.values())>1e-9:raise ArithmeticError('Recessed reference fails lifted port equations')
                    arrays.update({f'{mode}_{k}':v for k,v in dict(mechanical_displacement_m=u,
                        host_displacement_m=data[f'{mode}_host_displacement_m'],pzt_displacement_m=data[f'{mode}_pzt_displacement_m'],full_potential_v=phi).items()})
                    rows.append(dict(mode=mode,voltage_v=unknown[-1],**check,reference_comparisons=[]))
                np.savez_compressed(folder/f'{f}.npz',**arrays)
                save(record,dict(frequency_hz=f,results=rows,source=str(path.relative_to(ROOT)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),mechanical_solve_performed=False,solve_seconds=time.perf_counter()-tick))
            else:
                solved=model.solve(f) if raw else model.solve(f,parity=parity);arrays={};rows=[]
                for mode,result in solved.items():
                    voltage=result['voltage_v'];comparison=[]
                    if not depth and parity=='even':
                        for reference in REFERENCE_NAMES:
                            v=voltage_reference(reference,f,mode)
                            comparison.append(dict(reference=reference,relative_percent=float(100*abs(voltage-v)/abs(v))))
                    arrays.update({f'{mode}_{k}':v for k,v in result.items() if isinstance(v,np.ndarray)})
                    rows.append(dict(mode=mode,**{k:v for k,v in result.items() if not isinstance(v,np.ndarray)},reference_comparisons=comparison))
                np.savez_compressed(folder/f'{f}.npz',**arrays)
                save(record,dict(frequency_hz=f,results=rows,solve_seconds=time.perf_counter()-tick,
                    peak_process_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)))
            print(args.group,name,f//1000,'kHz complete',flush=True)
        del model,h,b;gc.collect()
    available_records={p.name:[f for f in FREQUENCIES if (p/f'{f}.json').exists()] for p in (out/args.group).iterdir() if p.is_dir()}
    save(out/f'completed-{args.group}.json',dict(completed=True,completion_scope='selected cases and selected frequencies only',
        selected_cases=names,selected_frequencies_hz=frequencies,depth_m=depth,records_by_case=available_records,
        complete_six_frequency_cases=[n for n,fs in available_records.items() if fs==FREQUENCIES]))


if __name__=='__main__':main()
