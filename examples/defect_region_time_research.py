"""Small consistent-mass regional LTS analysis; no propagated plate model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular,eigh,qr,lu_factor,lu_solve
from scipy.sparse.linalg import splu
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_workload_research import prescribed_profile
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from traxis.lts_configuration_research import stabilized_split_step
from traxis.fourth_lts_research import cheb4_step,multilevel_delta
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,timing


def phase_error(H,order,frequency,duration=350e-6):
    w=2*np.pi*frequency;x=(H*w)**2;b=x if order==2 else x-x*x/12
    if not 0<b<4:return None
    numerical=2*np.arcsin(np.sqrt(b)/2)/H;delta=(numerical-w)*duration
    value=delta*delta/3-delta**4/60+delta**6/2520 if abs(delta)<1e-3 else 2-2*np.sinc(delta/np.pi)
    return float(100*np.sqrt(max(value,0.)))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--fine-grid',action='store_true');args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    host=recessed_host(mesh_from_patches(patches,1,[0,.00049375,.003175],half_y=True,quarter_voltage=True),.00049375)
    body=mesh_from_patches(patches[:count],1,[0,.00004,.0002],half_y=True,quarter_voltage=True)
    model=StructuredDefectComponent(host,body,Material(),pm);fixed=model.boundary_indices()[-1];free=np.setdiff1d(np.arange(model.nd),fixed);n=len(free)
    if n>650:raise MemoryError('Dense regional verifier limited to <=650 free DOFs')
    fdi=splu(model.di);k=model.k.toarray()+model.bi@fdi.solve(model.bi.T.toarray())+np.outer(model.g,model.g)/model.cap
    mass=model.m.toarray();m=mass[np.ix_(free,free)];kk=k[np.ix_(free,free)];L=cholesky(m,lower=True)
    a=solve_triangular(L,kk,lower=True);a=solve_triangular(L,a.T,lower=True).T
    asym=float(np.linalg.norm(a-a.T)/np.linalg.norm(a))
    if asym>1e-11:raise ArithmeticError('Original normalized coupled stiffness lost symmetry')
    a=(a+a.T)/2;lam,u=eigh(a)
    if lam[0]<=0:raise ArithmeticError('Fixed coupon must have positive spectrum')
    root=(u*np.sqrt(lam/lam[-1]))@u.T;inverse_root=(u/np.sqrt(lam/lam[-1]))@u.T
    ordinary=2/np.sqrt(lam[-1]);xyz=model.xyz[free];radius=np.linalg.norm(xyz[:,:2],axis=1)
    pzt=(free>=3*model.nh)
    near=pzt|((xyz[:,2]>=.003175-.0004)&(radius<.0012))
    wide=near|((abs(xyz[:,2]-.00049375)<.0003)&(radius<.0012))
    def projector(mask):
        q,_=qr(L.T[:,mask],mode='economic');return q@q.T
    p2,p1=projector(near),projector(wide)
    naive=m*near[None,:]-near[:,None]*m
    preprocessing=time.perf_counter()-tick;obs=solve_triangular(L,model.g[free],lower=True)/model.cap
    references={}
    for f in FREQUENCIES:
        w=2*np.pi*f;forces=[];direct=[]
        for mode in ('S0','A0'):
            lift=prescribed_profile(model,f,mode);forces.append(solve_triangular(L,-(k[free]-w*w*mass[free])@lift,lower=True));direct.append(model.g@lift/model.cap)
        F=np.column_stack(forces);v=obs@np.linalg.solve(a-w*w*np.eye(n),F)+direct
        references[f]=(F,np.asarray(direct),v)
    methods=[('uniform-lf2','lf',1,1,np.zeros_like(p2)),('regional-lf2-p2','lf',2,1,p2),
        ('regional-lf2-p4','lf',4,1,p2),('regional-lf2-p8','lf',8,1,p2),('wide-lf2-p4','lf',4,1,p1),
        ('three-regions-2x2','multi',2,2,p1),('three-regions-2x4','multi',2,4,p1),
        ('plain4','fourth',2,1,np.zeros_like(p2)),('regional-cheb4-s3','fourth',3,1,p2)]
    results=[];I=np.eye(n);zero=np.zeros_like(I);rng=np.random.default_rng(92);v=rng.normal(size=n)
    for name,family,p0,pinner,P in methods:
        AP=a@P;AP2=a@p2
        for multiplier in ((.5,.75,.875,1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.) if args.fine_grid else (.5,1.,2.,4.,8.)):
            H=ordinary*multiplier;counter=dict(full=0,level1=0,level2=0)
            def full(x):counter['full']+=1;return a@x
            def local(x):counter['level1']+=1;return AP@x
            def local2(x):counter['level2']+=1;return AP2@x
            def step(prev,current,F,F2):
                if family=='lf':return stabilized_split_step(prev,current,H,p0,full,local,F,nu=.05)
                if family=='multi':return 2*current-prev+2*multilevel_delta(current,H,p0,pinner,full,local,local2,F,nu=.05)
                return cheb4_step(prev,current,H,p0,full,local,F,F2,nu=.05)
            B=2*I-step(zero,I,zero,zero);sym=float(np.linalg.norm(B-B.T)/max(np.linalg.norm(B),1e-300));C=root@B@inverse_root
            weighted=float(np.linalg.norm(C-C.T)/max(np.linalg.norm(C),1e-300));metric=B if sym<5e-9 else C
            verified=min(sym,weighted)<5e-9
            eigen=eigh((metric+metric.T)/2,eigvals_only=True) if verified else np.array([np.nan,np.nan])
            stable=bool(verified and eigen[0]>0 and eigen[-1]<3.8)
            row=dict(method=name,H_s=H,ratio=p0,inner_ratio=pinner,ordinary_cfl_multiplier=multiplier,
                symmetry_relative=sym,weighted_symmetry_relative=weighted,verified_selfadjoint_metric=verified,
                minimum_effective_eigenvalue=float(eigen[0]) if verified else None,maximum_effective_eigenvalue=float(eigen[-1]) if verified else None,passes_existing_stability_margin=stable)
            if stable:
                rows=[]
                for f,(F,direct,reference) in references.items():
                    w=2*np.pi*f;G=step(zero,zero,I,-w*w*I) if family=='fourth' else step(zero,zero,I,zero)
                    response=lu_solve(lu_factor(B-4*np.sin(w*H/2)**2*I),G@F)
                    voltage=obs@response+direct
                    for j,mode in enumerate(('S0','A0')):rows.append(dict(frequency_hz=f,mode=mode,voltage_relative_error_percent=float(100*abs(voltage[j]-reference[j])/abs(reference[j]))))
                row['voltage']=rows;row['worst_voltage_error_percent']=max(r['voltage_relative_error_percent'] for r in rows)
                phase=max(phase_error(H,4 if family=='fourth' else 2,f) for f in FREQUENCIES)
                row['coarse_scalar_350us_complex_waveform_error_percent']=phase
                counter.update(full=0,level1=0,level2=0);step(v,v,v,v);counts=counter.copy()
                row['actual_operator_evaluations_per_step']=counts
                wall=timing(lambda:step(v,v,v,v),repeats=12);row['cpu_step']=wall;row['cpu_ms_per_simulated_us']=wall['median_s']*1e-3/H
                row['meets_0p1_percent_component_and_scalar_phase_gate']=row['worst_voltage_error_percent']<.1 and phase<.1
            results.append(row)
    save(out/'regional.json',dict(free_mechanical_dofs=n,ordinary_cfl_s=ordinary,preprocessing_s=preprocessing,
        naive_coordinate_projector_mass_commutator_relative=float(np.linalg.norm(naive)/np.linalg.norm(m)),
        fine_fraction=float(near.mean()),medium_fraction=float(wide.mean()),mass_orthogonal_nesting_residual=float(np.linalg.norm(p1@p2-p2)),
        matrix_symmetry_residual=asym,results=results,production_integrator_changed=False,fine_time_grid=args.fine_grid,
        scope='Small dense coupon transfer/stability analysis and single-step microbenchmarks; scalar phase calculation is analytic',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    print('regional analysis complete',n,'DOFs,',sum(r['passes_existing_stability_margin'] for r in results),'stable candidates',flush=True)


if __name__=='__main__':main()
