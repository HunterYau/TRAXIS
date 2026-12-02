"""Frozen 6-mm component checks only: no plate or RunPod entry points."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,hashlib,json,time,gc
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.config import Material
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_contact_coupon_research import base_patches
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.fine_pzt_reduction_research import FineCoupledCMS,SparseMassLiftBasis,ProjectedExactComponent
from traxis.defect_workload_research import prescribed_profile
from traxis.defect_extruded_optimization import SeparatedDielectric,solve_real_factor
from examples.defect_resolution_transfer import configurations,meshes,FLOOR
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error


def fixture(geometry,small=False):
    if small:
        from examples.defect_coupled_cms_study import coupon
        from traxis.defect_component_transfer_research import recessed_host
        h,b,pm=coupon();return StructuredDefectComponent(recessed_host(h,FLOOR if geometry=='recessed' else 0.),b,Material(),pm)
    registry=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes())
    if hashlib.sha256((ROOT/registry['configuration_path']).read_bytes()).hexdigest()!=registry['configuration_sha256']:raise ValueError('Frozen configuration changed')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    h,b=meshes(configurations()[registry['case']],patches,count,FLOOR if geometry=='recessed' else 0.)
    return StructuredDefectComponent(h,b,Material(),pm)


def harmonic(model,study,out,frequencies,geometry,small,voltage_symmetry=False):
    k,m=study.matrices();rng=np.random.default_rng(8);x=rng.normal(size=(study.n,2))
    action=study.mass.solve(x);mass_error=error(m@action,x);physical=study.r@x
    projection_mass_error=error(study.r.T@(model.m@physical),m@x)
    di=SeparatedDielectric(model.body_tensor,model.pzt_material.stress_charge[2]);eta=di.solve(model.bi.T@physical)
    physical_k=model.k@physical+model.bi@eta+model.g[:,None]*(model.g@physical)[None]/model.cap
    stiffness_error=error(k@x,study.r.T@physical_k)
    if max(mass_error,projection_mass_error,stiffness_error)>2e-9:raise ArithmeticError(('Fine Galerkin algebra failed',mass_error,projection_mass_error,stiffness_error))
    save(out/'algebra.json',dict(mass_residual=mass_error,mass_congruence_error=projection_mass_error,stiffness_congruence_error=stiffness_error))
    projection=study.r;symmetry=None;physical_perm=None
    if voltage_symmetry:
        q,symmetry=study.voltage_sector(k,m)
        k=(q.T@k@q).tocsc();m=(q.T@m@q).tocsc();projection=(projection@q).tocsr()
        domains=np.arange(model.nd)>=3*model.nh
        lookup={(int(d),int(c),*np.round(x,14)):j for j,(d,c,x) in enumerate(zip(domains,model.components,model.xyz))}
        physical_perm=np.array([lookup[(int(d),(1,0,2)[c],*np.round(x[[1,0,2]],14))] for d,c,x in zip(domains,model.components,model.xyz)])
        save(out/'voltage-symmetry.json',symmetry)
    registry=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes());baseline=ROOT/'outputs/defect-resolution-transfer/run-001'/('defect-candidates' if geometry=='recessed' else 'candidates')/registry['case']
    for f in frequencies:
        path=out/f'{f}.json'
        if path.exists():continue
        tick=time.perf_counter();a=(k-(2*np.pi*f)**2*m).tocsc()
        balance=1/np.sqrt(np.maximum(abs(a.diagonal()),np.max(abs(a.diagonal()))*1e-20))
        balanced=(sparse.diags(balance)@a@sparse.diags(balance)).tocsc()
        fac=splu(balanced,permc_spec='MMD_AT_PLUS_A');factor_s=time.perf_counter()-tick
        rhs=[];lifts=[]
        for mode in ('S0','A0'):
            lift=prescribed_profile(model,f,mode);lifts.append(lift)
            rhs.append(-projection.T@((model.k-(2*np.pi*f)**2*model.m)@lift+model.bi@di.solve(model.bi.T@lift)+model.g*(model.g@lift)/model.cap))
        rhs=np.column_stack(rhs);scaled_rhs=balance[:,None]*rhs
        sol=balance[:,None]*solve_real_factor(fac,scaled_rhs)
        for _ in range(3):sol+=balance[:,None]*solve_real_factor(fac,balance[:,None]*(rhs-a@sol))
        residual=error(balance[:,None]*(a@sol),scaled_rhs);unscaled_residual=error(a@sol,rhs)
        if residual>1e-9:raise ArithmeticError(('Original balanced harmonic residual threshold failed',residual,unscaled_residual))
        original=model.solve(f) if small else None
        stored=np.load(baseline/f'{f}.npz',allow_pickle=False) if not small else None
        reference=json.loads((baseline/f'{f}.json').read_bytes()) if not small else None;rows=[];arrays={}
        for j,mode in enumerate(('S0','A0')):
            lift=lifts[j] if physical_perm is None else .5*(lifts[j]+lifts[j][physical_perm])
            u=lift+projection@sol[:,j];v=model.g@u/model.cap
            record=original[mode] if small else next(r for r in reference['results'] if r['mode']==mode)
            z=record['voltage_v'];vref=z if small else complex(z['real'],z['imag'])
            uref=record['mechanical_displacement_m'] if small else stored[mode+'_mechanical_displacement_m']
            if physical_perm is not None:uref=.5*(uref+uref[physical_perm])
            contribution=model.g*u/model.cap;ref_contribution=model.g*uref/model.cap
            rows.append(dict(mode=mode,voltage_v=v,reference_voltage_v=vref,voltage_error_percent=100*abs(v-vref)/abs(vref),
                field_error_percent=100*error(u,uref),charge_contribution_l2_percent=100*error(contribution,ref_contribution),
                cancellation_ratio=float(np.sum(abs(contribution))/max(abs(v),1e-300)),projected_residual=residual,unscaled_coordinate_residual=unscaled_residual))
            arrays[mode+'_mechanical_displacement_m']=u
        if stored is not None:stored.close()
        np.savez_compressed(out/f'{f}.npz',**arrays)
        save(path,dict(frequency_hz=f,results=rows,factorization_s=factor_s,total_s=time.perf_counter()-tick,
            factor_storage_estimate_bytes=fac.nnz*20,peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
            baseline_repeated=small,reference='small direct' if small else 'frozen fine 03d712d archives',voltage_symmetry=symmetry))
        print('fine reference',geometry,f//1000,'kHz',[(r['mode'],r['voltage_error_percent']) for r in rows],round(time.perf_counter()-tick,2),'s',flush=True)
        del fac,a;gc.collect()


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=['basis','harmonic'],default='harmonic');p.add_argument('--geometry',choices=['intact','recessed'],required=True)
    p.add_argument('--degree',type=int,default=4);p.add_argument('--host-degree',type=int);p.add_argument('--host-hi',type=float,default=.001975);p.add_argument('--small',action='store_true')
    p.add_argument('--full-static',action='store_true');p.add_argument('--voltage-symmetry',action='store_true')
    p.add_argument('--frequencies',nargs='+',type=int,default=FREQUENCIES);p.add_argument('--basis-cache',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();cache=args.basis_cache.resolve()
    if not out.is_relative_to(ROOT/'outputs') or not cache.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    available=psutil.virtual_memory().available;planned=(1 if args.small else 4.2)*2**30
    if available<planned:raise MemoryError(f'Component plan needs {planned/2**30:.1f} GiB free, have {available/2**30:.2f}')
    out.mkdir(parents=True,exist_ok=True);tick=time.perf_counter();model=fixture(args.geometry,args.small);model_s=time.perf_counter()-tick
    print('component initialized',model.nd,'DOFs',round(model_s,2),'s; phase',args.phase,flush=True)
    if args.phase=='basis':
        basis=SparseMassLiftBasis(model,degree=args.degree,full_static=args.full_static,cache=cache)
        save(out/'basis.json',dict(model_s=model_s,basis=basis.report,peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None)))
        print('basis complete',basis.nb,basis.nr,basis.report['setup_s'],'s',flush=True);return
    study=FineCoupledCMS(model,degree=args.degree,host_degree=args.host_degree,host_hi=args.host_hi,full_static=args.full_static,cache=cache)
    fingerprint=hashlib.sha256((study.basis.fingerprint+str(args.host_degree)+str(args.host_hi)+str(args.voltage_symmetry)+args.geometry).encode()).hexdigest()
    if (out/'configuration.json').exists() and json.loads((out/'configuration.json').read_bytes())['fingerprint']!=fingerprint:raise ValueError('Use a new output folder for different numerical configuration')
    save(out/'configuration.json',dict(fingerprint=fingerprint,model=model.report,study=study.report,model_s=model_s,
        available_before_bytes=available,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    harmonic(model,study,out,args.frequencies,args.geometry,args.small,args.voltage_symmetry)


if __name__=='__main__':main()
