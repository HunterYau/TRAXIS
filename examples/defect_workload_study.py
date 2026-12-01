"""Small frozen-coupon thickness-subspace study; no full-plate runner."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import psutil
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_workload_research import ThicknessSubspace,RestrictedHarmonic
from traxis.pzt_contact_coupon_research import base_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_resolution_transfer import configurations,meshes,FLOOR
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


def candidates():
    result={'identity':dict(host=[],pzt=[]),'diagonal-voltage':dict(host=[],pzt=[])}
    for degree in (3,5,7,9,11):
        result[f'bulk-p{degree}']=dict(host=[dict(lo=FLOOR+2.5e-6,hi=.001975,degree=degree)],pzt=[])
    for degree in (5,7,9):
        result[f'slabs-p{degree}']=dict(host=[dict(lo=0.,hi=FLOOR-2.5e-6,degree=max(3,degree-2)),dict(lo=FLOOR+2.5e-6,hi=.001975,degree=degree)],pzt=[])
    for degree in (5,7,9,11):
        result[f'upper-p{degree}']=dict(host=[dict(lo=FLOOR+2.5e-6,hi=.003135,degree=degree)],pzt=[])
        result[f'combined-p{degree}']=dict(host=[dict(lo=0.,hi=FLOOR-2.5e-6,degree=3),dict(lo=FLOOR+2.5e-6,hi=.003135,degree=degree)],pzt=[dict(lo=1e-5,hi=.0002,degree=3)])
    for degree in (3,4,5):result[f'pzt-p{degree}']=dict(host=[],pzt=[dict(lo=1e-5,hi=.0002,degree=degree)])
    for degree in (3,5,7,9):
        result[f'core-p{degree}']=dict(host=[dict(lo=.000740625,hi=.001975,degree=degree)],pzt=[])
        result[f'corewide-p{degree}']=dict(host=[dict(lo=.000740625,hi=.003055,degree=degree)],pzt=[])
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',choices=candidates(),required=True);p.add_argument('--geometry',choices=['intact','recessed'],required=True)
    p.add_argument('--frequencies',nargs='+',type=int,default=FREQUENCIES)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or any(f not in FREQUENCIES for f in args.frequencies):raise ValueError('Bounded project outputs and six frequencies only')
    out.mkdir(parents=True,exist_ok=True);spec=candidates()[args.candidate]
    registry=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes())
    if hashlib.sha256((ROOT/registry['configuration_path']).read_bytes()).hexdigest()!=registry['configuration_sha256']:
        raise ValueError('Frozen physical configuration changed')
    fingerprint=hashlib.sha256(json.dumps(dict(spec=spec,geometry=args.geometry),sort_keys=True).encode())
    for relative in ('configs/pzt/nce51-noliac-ver1404.json','traxis/defect_component_optimized.py','traxis/defect_workload_research.py','traxis/defect_observable_symmetry.py','examples/defect_resolution_transfer.py'):
        fingerprint.update((ROOT/relative).read_bytes())
    fingerprint=fingerprint.hexdigest()
    if (out/'configuration.json').exists():
        old=json.loads((out/'configuration.json').read_bytes())
        if old['candidate']!=args.candidate or old['geometry']!=args.geometry or old['spec']!=spec:raise ValueError('Existing component configuration mismatch')
        if old.get('fingerprint_sha256')!=fingerprint:raise ValueError('Existing results have an unversioned/different operator fingerprint; use a new output folder')
        if all((out/f'{f}.json').exists() for f in args.frequencies):print('Completed records reused',args.candidate,args.geometry,flush=True);return
    available=psutil.virtual_memory().available
    if available<4*2**30:raise MemoryError('Need 4 GiB currently available for bounded projected coupon factorization')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    case='defect-floor2p5um-deep16-angular4';depth=FLOOR if args.geometry=='recessed' else 0.
    h,b=meshes(configurations()[case],patches,count,depth);tick=time.perf_counter();model=StructuredDefectComponent(h,b,Material(),pm)
    init=time.perf_counter()-tick;tick=time.perf_counter()
    if args.candidate=='diagonal-voltage':
        from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
        space=DiagonalVoltageSubspace(model)
    else:space=ThicknessSubspace(model,spec['host'],spec['pzt'])
    reduced=RestrictedHarmonic(model,space);preprocess=time.perf_counter()-tick
    save(out/'configuration.json',dict(candidate=args.candidate,geometry=args.geometry,spec=spec,
        fingerprint_sha256=fingerprint,
        baseline_case=case,baseline_commit='da2a85c',full_reference_initialization_s=init,preprocessing_s=preprocess,
        subspace=reduced.report,available_ram_before_bytes=available,production_settings_changed=False))
    print(args.candidate,args.geometry,'DOFs',model.nd,'->',reduced.nd,'free, preprocessing',round(preprocess,3),'s',flush=True)
    baseline=ROOT/'outputs/defect-resolution-transfer/run-001'/('defect-candidates' if depth else 'candidates')/case
    for f in args.frequencies:
        path=out/f'{f}.json'
        if path.exists():continue
        tick=time.perf_counter()
        try:
            results=reduced.solve(f);rows=[]
            original=json.loads((baseline/f'{f}.json').read_bytes())
            for mode,result in results.items():
                z=next(r['voltage_v'] for r in original['results'] if r['mode']==mode);reference=complex(z['real'],z['imag']);value=result['voltage_v']
                rows.append(dict(mode=mode,voltage_v=value,reference_voltage_v=reference,relative_error_percent=100*abs(value-reference)/abs(reference),
                    phase_difference_deg=float(np.angle(value/reference,deg=True)),projected_residual=result['projected_residual']))
            record=dict(frequency_hz=f,results=rows,total_s=time.perf_counter()-tick,
                factorization_s=next(iter(results.values()))['factorization_s'],rhs_solve_s=next(iter(results.values()))['rhs_solve_s'],
                factor_storage_estimate_bytes=next(iter(results.values()))['factor_storage_estimate_bytes'],
                reference_historical_s=original['solve_seconds'],peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
                reference_timing_paired=False,baseline_mechanical_solve_repeated=False)
            save(path,record);print(args.candidate,args.geometry,f//1000,'kHz',round(record['total_s'],3),'s',[(r['mode'],round(r['relative_error_percent'],6)) for r in rows],flush=True)
        except Exception as exc:
            save(out/f'{f}-failed.json',dict(error=repr(exc),elapsed_s=time.perf_counter()-tick));raise
    save(out/'scope.json',dict(full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
