"""All-mode transient proxy with frozen z grids, coarse XY; never a plate run.

Independent reciprocal generalized eigensystem improves low-frequency relative
accuracy for the highly graded consistent mass. Every eigenmode is retained.
This complements, and does NOT replace, frozen fine-XY harmonic verification.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,json,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from examples.defect_coupled_cms_study import coupon,difference
from examples.defect_resolution_transfer import configurations,FLOOR
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.fine_pzt_reduction_research import FineCoupledCMS
from traxis.defect_workload_research import ThicknessSubspace,prescribed_profile
from traxis.defect_modal_validation import hann_coefficients
from traxis.stable_modal_norm_research import stable_compare
from traxis.config import Material


def coefficients(model,p):
    tick=time.perf_counter();n=p.shape[1]
    if n>4500:raise MemoryError('All-mode proxy limited to 4500 free mechanical DOFs')
    di=splu(model.di);b=(p.T@model.bi).toarray();g=np.asarray(p.T@model.g)
    k=(p.T@model.k@p).toarray()+b@di.solve(b.T)+np.outer(g,g)/model.cap
    mass=(p.T@model.m@p).toarray()
    mu,v=eigh(mass,(k+k.T)/2);order=np.argsort(1/mu)
    if mu.min()<=0:raise ArithmeticError('Reciprocal generalized spectrum not positive')
    w=np.sqrt(1/mu[order]);v=v[:,order]/np.sqrt(mu[order])[None,:];obs=v.T@g/model.cap
    # Independent sparse physical-operator residual on the low-frequency modes.
    sample=v[:,:8];u=p@sample
    original_k=model.k@u+model.bi@di.solve(model.bi.T@u)+model.g[:,None]*(model.g@u)[None]/model.cap
    res=p.T@original_k-(mass@sample)*w[:8][None,:]**2
    low_residual=float(np.linalg.norm(res)/np.linalg.norm(p.T@original_k));result={}
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            lift=prescribed_profile(model,f,mode);q=model.bi.T@lift
            force=model.k@lift+model.bi@(di.solve(q.real)+1j*di.solve(q.imag))+model.g*(model.g@lift)/model.cap
            f0=v.T@(-p.T@force);f2=v.T@(-p.T@(model.m@lift))
            result[f,mode]=hann_coefficients(w,obs,f0,f2,model.g@lift/model.cap,f)
    return result,dict(free_dofs=n,all_modes_retained=True,eigensystem='eigh(M,K), reciprocal spectrum',low_eight_physical_operator_residual=low_residual,setup_s=time.perf_counter()-tick)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['coefficients','norms'],required=True)
    p.add_argument('--variant',choices=['cms','hp7','wide9'],default='hp7');p.add_argument('--frequencies',nargs='+',type=int,default=FREQUENCIES)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True)
    if args.phase=='coefficients':
        _,_,pm=coupon();patches,count,_=base_patches(pm);cfg=configurations()['defect-floor2p5um-deep16-angular4']
        h=mesh_from_patches(patches,1,cfg['host']['z_m'],half_y=True,quarter_voltage=True)
        body=mesh_from_patches(patches[:count],1,cfg['pzt']['z_m'],half_y=True,quarter_voltage=True)
        for geometry,depth in (('intact',0.),('recessed',FLOOR)):
            model=StructuredDefectComponent(recessed_host(h,depth),body,Material(),pm)
            for name,degree,hi in (('reference',None,.001975),('cms',None,.001975),('hp7',7,.001975),('wide9',9,.003055)):
                target=out/f'{geometry}-{name}.npz'
                if target.exists():continue
                if name=='reference':projection=ThicknessSubspace(model).homogeneous()[0]
                else:projection=FineCoupledCMS(model,host_degree=degree,host_hi=hi,full_static=True,cache=out/'body-basis').r
                records,report=coefficients(model,projection);arrays={}
                for (f,mode),record in records.items():
                    for field in ('omega','sine','cosine','natural_omega','natural_sine','duration_s'):arrays[f'{f}_{mode}_{field}']=getattr(record,field)
                np.savez_compressed(target,**arrays);save(out/f'{geometry}-{name}.json',report)
                print('frozen-z proxy eigensystem',geometry,name,report,flush=True);del records,projection;gc.collect()
        return
    def load(geometry,name,f,mode):
        with np.load(out/f'{geometry}-{name}.npz',allow_pickle=False) as z:
            return SimpleNamespace(**{field:z[f'{f}_{mode}_{field}'].copy() for field in ('omega','sine','cosine','natural_omega','natural_sine','duration_s')})
    for f in args.frequencies:
        path=out/f'{args.variant}-{f}.json'
        if path.exists():continue
        rows=[]
        for mode in ('S0','A0'):
            a0,a1=load('intact','reference',f,mode),load('recessed','reference',f,mode)
            b0,b1=load('intact',args.variant,f,mode),load('recessed',args.variant,f,mode)
            row=dict(frequency_hz=f,mode=mode,defect_voltage=stable_compare(difference(a0,a1),difference(b0,b1),target=1e-5,cache=out/'norm-cache'),
                intact_voltage=stable_compare(a0,b0,target=1e-5,cache=out/'norm-cache'),recessed_voltage=stable_compare(a1,b1,target=1e-5,cache=out/'norm-cache'))
            rows.append(row);print('frozen-z proxy',args.variant,f,mode,row['defect_voltage']['upper_percent'],'%',flush=True)
        save(path,dict(rows=rows,reference_scope='Coarse XY but frozen fine thickness grids, all-mode 350-us verification',full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
