"""Bounded component optimization measurements; never a full-plate runner."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,hashlib,json,time,subprocess
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.defect_extruded_optimization import ConsistentRegionMass,SeparatedDielectric,solve_real_factor,sparse_bytes
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import SparsePortDefectComponent,recessed_host
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,indent=2,default=lambda z:dict(real=z.real,imag=z.imag) if isinstance(z,complex) else z.item())+'\n').encode())


def error(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def timing(action,repeats=15):
    action();samples=[]
    for _ in range(3):
        started=time.perf_counter()
        for _ in range(repeats):action()
        samples.append((time.perf_counter()-started)/repeats)
    return dict(median_s=float(np.median(samples)),samples_s=samples)


def preservation(out,verify=False):
    def git(*args):return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),*args],cwd=ROOT).decode().strip()
    before=out/'before-sha256.json'
    if not verify:
        files=git('ls-files').splitlines();save(before,{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    snapshot=json.loads(before.read_bytes());mismatch=[p for p,h in snapshot.items() if not (ROOT/p).is_file() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    def tree(branch):
        return {line.split('\t',1)[1]:line.split()[2] for line in git('ls-tree','-r',branch).splitlines()}
    optimized=tree('research/spectral-solver-optimization');frozen=tree('f1cb82a')
    removed=[p for p in optimized if p not in frozen];altered=[p for p in optimized if p in frozen and optimized[p]!=frozen[p]]
    reference=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes());archives=[]
    for record in reference['reference_archives']:
        path=ROOT/record['path'];actual=hashlib.sha256(path.read_bytes()).hexdigest()
        archives.append(dict(path=record['path'],sha256=actual,matches=actual==record['sha256']))
    result=dict(branch=git('branch','--show-current'),spectral_branch=git('rev-parse','research/spectral-solver-optimization'),
        frozen_branch=git('rev-parse','research/defect-physics-accuracy'),frozen_expected_commit=git('rev-parse','f1cb82a'),
        prior_tracked_files=len(snapshot),byte_sha256_mismatches=mismatch,optimized_branch_files=len(optimized),
        prior_tracked_file_sha256=snapshot,
        removed_since_spectral=removed,altered_since_spectral=altered,archive_hashes=archives,
        git_diff_tracked=git('diff','--name-status','f1cb82a','--','traxis','configs'),
        scope=dict(full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    save(out/'preservation.json',result)
    if mismatch or any(not a['matches'] for a in archives):raise ArithmeticError('Frozen files changed')


def operators(model,out):
    """Separate action/solve tests: no time march or mechanical response solve."""
    rng=np.random.default_rng(530);columns=np.flatnonzero(model.components==0)
    nh,nb=model.nh,len(model.body.points_m)
    hm=model.hmap[:nh,:][:,columns];tm=model.t[:nb,:][:,columns]
    mass=model.m[columns][:,columns].tocsc();tick=time.perf_counter();reference=splu(mass,permc_spec='MMD_AT_PLUS_A');old_setup=time.perf_counter()-tick
    inverse=ConsistentRegionMass([(model.host_tensor,model.host_material.density_kg_m3,hm),(model.body_tensor,model.pzt_material.density_kg_m3,tm)],len(columns))
    rhs=rng.normal(size=(len(columns),3));expected=reference.solve(rhs);actual=inverse.solve(rhs)
    mass_error=error(actual,expected);mass_residual=error(mass@actual,rhs)
    if max(mass_error,mass_residual)>2e-10:raise ArithmeticError('Exact mass inverse mismatch')
    before=timing(lambda:reference.solve(rhs));after=timing(lambda:inverse.solve(rhs))
    factor_bytes=lambda f:sparse_bytes(f.L)+sparse_bytes(f.U)+f.perm_r.nbytes+f.perm_c.nbytes
    mass_result=dict(**inverse.report,reference_setup_s=old_setup,reference=before,optimized=after,
        speedup=before['median_s']/after['median_s'],relative_error=mass_error,residual=mass_residual,
        reference_factor_bytes=factor_bytes(reference),optimized_factor_bytes=factor_bytes(inverse.factor)+sum(factor_bytes(p.factor) for p in inverse.parts))
    del reference,inverse;gc.collect()
    c,e,eps=model.pzt_material.stress_charge;tick=time.perf_counter();separated=SeparatedDielectric(model.body_tensor,eps);setup=time.perf_counter()-tick
    tick=time.perf_counter();factor=splu(model.di,permc_spec='MMD_AT_PLUS_A');old_setup=time.perf_counter()-tick
    rhs=rng.normal(size=(len(model.inside),3));expected=factor.solve(rhs);actual=separated.solve(rhs)
    electrical_error=error(actual,expected)
    if electrical_error>2e-10:raise ArithmeticError('Exact electrical solve mismatch')
    before=timing(lambda:factor.solve(rhs));after=timing(lambda:separated.solve(rhs))
    electrical=dict(**separated.report,reference_setup_s=old_setup,optimized_setup_s=setup,
        reference=before,optimized=after,speedup=before['median_s']/after['median_s'],relative_error=electrical_error,
        reference_factor_bytes=factor_bytes(factor),optimized_factor_bytes=sum(factor_bytes(f) for f in separated.factors))
    # Test actual electrical coupling, open-port stiffness, work and energy.
    u=rng.normal(size=(model.nd,3));b=model.bi.T@u
    a=model.bi@factor.solve(b);y=model.bi@separated.solve(b)
    effective_error=error(y,a)
    full=model.k@u+y+model.g[:,None]*(model.g@u)[None,:]/model.cap
    original=model.k@u+a+model.g[:,None]*(model.g@u)[None,:]/model.cap
    work=abs(np.sum(u[:,0]*full[:,1])-np.sum(u[:,1]*full[:,0]))/max(abs(np.sum(u[:,0]*full[:,1])),1e-30)
    electrical.update(coupled_stiffness_relative_error=error(full,original),electric_feedback_relative_error=effective_error,mechanical_reciprocity_relative=float(work))
    save(out/'operators.json',dict(mass=mass_result,electrical=electrical,precision='FP64',selection='Opt-in, measured results determine benefit; no production default changed'))


def run(args):
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Component outputs must stay inside project outputs')
    out.mkdir(parents=True,exist_ok=True)
    available=psutil.virtual_memory().available
    allowance=4*2**30 if args.case=='frozen' else 600*2**20
    if available<allowance:raise MemoryError(f'Component plan needs {allowance/2**30:.2f} GiB free; have {available/2**30:.2f}')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    tick=time.perf_counter();patches,count,_=base_patches(pm)
    depth=.00049375 if args.geometry=='recessed' else 0.
    if args.case=='frozen':
        from examples.defect_resolution_transfer import configurations,meshes
        registry=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes())
        config=ROOT/registry['configuration_path']
        if hashlib.sha256(config.read_bytes()).hexdigest()!=registry['configuration_sha256']:raise ArithmeticError('Frozen configuration hash mismatch')
        h,b=meshes(configurations()[registry['case']],patches,count,depth)
        baseline=ROOT/'outputs/defect-resolution-transfer/run-001'/('defect-candidates' if depth else 'candidates')/registry['case']
    else:
        h=recessed_host(mesh_from_patches(patches,2,[0,.00049375,.0015,.0029,.003175],half_y=True,quarter_voltage=True),depth)
        b=mesh_from_patches(patches[:count],2,[0,.00002,.00008,.0002],half_y=True,quarter_voltage=True)
    mesh_s=time.perf_counter()-tick
    fingerprint=hashlib.sha256()
    for array in (h.points_m,h.hexahedra,b.points_m,b.hexahedra):fingerprint.update(np.ascontiguousarray(array).tobytes())
    fingerprint.update((ROOT/'configs/pzt/nce51-noliac-ver1404.json').read_bytes())
    fingerprint.update(json.dumps(vars(Material()),sort_keys=True).encode());fingerprint=fingerprint.hexdigest()
    if (out/'setup.json').exists():
        previous=json.loads((out/'setup.json').read_bytes())
        if previous.get('fingerprint_sha256')!=fingerprint or previous['case']!=args.case or previous['geometry']!=args.geometry:
            raise ValueError('Existing component output has a different or unversioned fingerprint; choose a new directory')
    tick=time.perf_counter();model=StructuredDefectComponent(h,b,Material(),pm);initialization=time.perf_counter()-tick
    save(out/'setup.json',dict(case=args.case,geometry=args.geometry,mesh_s=mesh_s,initialization_s=initialization,model=model.report,
        fingerprint_sha256=fingerprint,
        available_before_bytes=available,planned_host_allowance_bytes=allowance,
        original_implementation_unchanged=True,production_defaults_changed=False))
    print(args.case,args.geometry,'initialized',round(initialization,3),'s',model.nd,'mechanical DOFs',flush=True)
    if args.operators:operators(model,out)
    if args.case=='small':
        tick=time.perf_counter();reference=SparsePortDefectComponent(h,b,Material(),pm);old_s=time.perf_counter()-tick
        # Alternating warm constructors, component only. Separately retain cold timings.
        samples=[]
        for _ in range(3):
            times={}
            for label,cls in [('optimized',StructuredDefectComponent),('reference',SparsePortDefectComponent)]:
                started=time.perf_counter();obj=cls(h,b,Material(),pm);times[label]=time.perf_counter()-started;del obj;gc.collect()
            samples.append(times)
        save(out/'initialization.json',dict(reference_cold_s=old_s,optimized_cold_s=initialization,samples_s=samples,
            speedup=float(np.median([s['reference'] for s in samples])/np.median([s['optimized'] for s in samples]))))
    rows=[]
    for f in args.frequencies:
        path=out/f'{f}.json'
        if path.exists():rows.extend(json.loads(path.read_bytes())['results']);continue
        if args.case=='frozen':
            saved=np.load(baseline/f'{f}.npz');expected={mode:dict(voltage_v=next(r['voltage_v'] for r in json.loads((baseline/f'{f}.json').read_bytes())['results'] if r['mode']==mode)) for mode in ('S0','A0')}
            expected={m:dict(voltage_v=complex(v['voltage_v']['real'],v['voltage_v']['imag'])) for m,v in expected.items()}
        else:
            started=time.perf_counter();expected=reference.solve(f);ref_s=time.perf_counter()-started
        tick=time.perf_counter();solutions=model.solve(f);elapsed=time.perf_counter()-tick;results=[]
        for mode,result in solutions.items():
            voltage=result['voltage_v'];old=expected[mode]['voltage_v']
            row=dict(frequency_hz=f,mode=mode,voltage_v=voltage,reference_voltage_v=old,
                relative_voltage_error_percent=100*abs(voltage-old)/abs(old),solve_residual=result['residual'])
            if args.case=='frozen':
                u=saved[f'{mode}_mechanical_displacement_m'];phi=saved[f'{mode}_full_potential_v']
                row['saved_reference_residuals']=model.saved_field_residual(f,u,phi,old)
                row['displacement_relative_error']=error(result['mechanical_displacement_m'],u)
                row['potential_relative_error']=error(result['full_potential_v'],phi)
                row['reference_solve_s']=json.loads((baseline/f'{f}.json').read_bytes())['solve_seconds']
            else:row['reference_solve_s']=ref_s
            if row['relative_voltage_error_percent']>1e-5:raise ArithmeticError(('Exact voltage comparison failed',row))
            results.append(row)
        record=dict(results=results,solve_s=elapsed,factor_storage_estimate_bytes=next(iter(solutions.values()))['factor_storage_estimate_bytes'],
            peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss))
        save(path,record);rows.extend(results)
        print(args.case,args.geometry,f//1000,'kHz',round(elapsed,3),'s','max error',max(r['relative_voltage_error_percent'] for r in results),'%',flush=True)
    save(out/'summary.json',dict(case=args.case,geometry=args.geometry,initialization_s=initialization,results=rows,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=['small','frozen'],default='small');p.add_argument('--geometry',choices=['intact','recessed'],default='intact')
    p.add_argument('--frequencies',nargs='+',type=int,default=FREQUENCIES);p.add_argument('--operators',action='store_true')
    p.add_argument('--preservation',choices=['before','after'])
    args=p.parse_args()
    if any(f not in FREQUENCIES for f in args.frequencies):raise ValueError('Six research frequencies only')
    if args.preservation:preservation(args.output,verify=args.preservation=='after')
    else:run(args)


if __name__=='__main__':main()
