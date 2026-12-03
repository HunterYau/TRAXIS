"""Complete-layout assembly and small component tests. NO plate transients."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.sparse.linalg import splu
from traxis.config import Material
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.defect_layout_mesh import tiled_layout
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_mass_orthogonal_lts import MassOrthogonalPartition,conservative_stability
from traxis.local_time import lf2_step
from examples.defect_optimization_check import save,error
ROOT=Path(__file__).resolve().parents[1]


def material():return PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))


def component(depth=.00049375):
    pm=material();h,b,c=tiled_layout(pm,tiles=(1,1),defect_tiles=((0,0),) if depth else (),depth=depth)
    p=CompleteDefectivePlate(h,b,Material(),pm,[dict(center_xy_m=c[0].tolist(),surface='top',driven=True)])
    return p


def small_checks(p,out):
    tick=time.perf_counter();n=p.n;rng=np.random.default_rng(923);fine=p.fine_columns();part=MassOrthogonalPartition(p,fine)
    a=rng.normal(size=(n,3));x=part.project(a);mass=p.m
    consistency=error(p.grouped_mass.solve(mass@a),a);projection=error(part.project(x),x)
    work=abs(a[:,0]@(mass@part.project(a[:,1]))-part.project(a[:,0])@(mass@a[:,1]))/max(np.linalg.norm(a[:,0])*np.linalg.norm(mass@a[:,1]),1e-300)
    coarse_inverse=error(part.solve_coarse(mass[part.coarse][:,part.coarse]@a[part.coarse]),a[part.coarse])
    bound=conservative_stability(p);H=.9*float(bound['safe_lts2_coarse_cutoff_s']);certificate=part.numerical_certificate(H)
    lam=eigvalsh(p.stiffness(np.eye(n)),mass.toarray());true_lambda=lam[-1]
    if bound['lambda_upper_s2']<true_lambda:raise ArithmeticError('Supposed upper stability bound underestimates actual spectrum')
    # Independent explicit block congruence. Used ONLY on this bounded coupon.
    T=part.lift(np.eye(n));Minv=splu((T.T@mass@T));K=T.T@p.stiffness(T);A=Minv.solve(K)
    physical_force=p.drive_force(np.array([1.]));load,closure=part.check_force(physical_force)
    transformed_load=Minv.solve(T.T@physical_force);source=lambda t:np.sin(2*np.pi*200000*t)
    u=rng.normal(size=n)*1e-12;old=rng.normal(size=n)*1e-12;v=part.unlift(u);vold=part.unlift(old)
    expected=T@lf2_step(vold,v,H,2,lambda z:A@z,lambda z:A@(z*fine),fine,transformed_load,source,3*H)
    actual=part.step(old,u,H,physical_force,source,3*H)
    increment_error=error(actual-2*u+old,expected-2*u+old)
    # Source-free discrete energy: actual effective B, not continuous energy.
    action=p.action(np.eye(n));B=H*H*action-H**4/16*action@part.project(action);Ke=mass@B/(H*H)
    old=u.copy();initial=.5*((u-old)@mass@(u-old)/(H*H)+old@Ke@u);energies=[]
    for step in range(256):
        uold=u.copy();u=part.step(old,u,H,np.zeros(n),lambda t:0.,0.);old=uold
        if step%32==31:energies.append(.5*((u-old)@mass@(u-old)/(H*H)+old@Ke@u))
    drift=max(abs(np.asarray(energies)-initial))/abs(initial)
    result=dict(n=n,partition=part.report,consistent_mass_relative_error=consistency,projection_idempotence=projection,
        mass_adjoint_work_relative=work,coarse_mass_inverse_error=coarse_inverse,source_closure=closure,
        independent_congruence_LF2_increment_error=increment_error,discrete_energy_relative_drift=drift,
        bound=bound,actual_max_lambda_s2=float(true_lambda),bound_conservatism=bound['lambda_upper_s2']/true_lambda,
        numerical_stability=certificate,elapsed_s=time.perf_counter()-tick)
    if max(consistency,projection,work,coarse_inverse,closure,increment_error,drift)>2e-8:raise ArithmeticError(result)
    save(out/'small-component.json',result);return result


def independent_reference(p,out):
    from traxis.pzt_contact_coupon_research import host_assembly
    from traxis.spectral_piezoelectric import assemble
    from traxis.defect_piezo_research import CoupledDefectReference,ResearchPiezo
    pm=p.pzt_material;mesh=p.body_mesh;n=len(mesh.points_m);z=mesh.points_m[:,2]
    a=assemble(mesh,pm,quadrature_order=6,max_workspace_mib=256)
    lo=np.flatnonzero(abs(z-z.min())<1e-14);hi=np.flatnonzero(abs(z-z.max())<1e-14);inside=np.setdiff1d(np.arange(n),np.r_[lo,hi])
    fac=splu(a.dielectric[inside][:,inside].tocsc());psi=np.zeros(n);psi[hi]=1.;psi[inside]=-fac.solve(a.dielectric[inside]@psi)
    bi=a.coupling[:,inside].toarray();k=a.stiffness.toarray()+bi@fac.solve(bi.T)
    body=ResearchPiezo(mesh,k,a.mass[:n,:n].tocsr(),np.asarray(a.coupling@psi),float(psi@a.dielectric@psi),psi,np.array([]),lo,np.setdiff1d(np.arange(n),lo),pm)
    ha=host_assembly(p.host_mesh,p.host_material)
    reference=CoupledDefectReference(SimpleNamespace(mesh=p.host_mesh,stiffness=ha.k,mass=ha.m),body,[port['center_xy_m'] for port in p.ports])
    x=np.random.default_rng(9).normal(size=(p.n,2));merr=error(p.m@x,reference.m@x)
    expected=reference.k@x
    for j in p.receivers:expected+=reference.g[:,j,None]*(reference.g[:,j]@x)[None,:]/reference.cap[j]
    kerr=error(p.stiffness(x),expected);rows=[]
    for f in range(50000,300001,50000):
        act=p.harmonic(f,driven={0:1.});ref=reference.solve(f,driven={0:1.})
        rows.append(dict(frequency_hz=f,voltage_error_percent=100*error(act['voltage_v'][1:],ref['voltage_v'][1:]),
            displacement_error_percent=100*error(act['displacement'],ref['displacement']),residual=act['residual']))
    result=dict(mass_error=merr,stiffness_error=kerr,rows=rows)
    if max(merr,kerr,max(r['voltage_error_percent']/100 for r in rows))>1e-8:raise ArithmeticError(result)
    save(out/'independent.json',result);return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--gpu',action='store_true');parser.add_argument('--local-cuda-root',type=Path)
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    out.mkdir(parents=True,exist_ok=True);pm=material();record={}
    p=component();record['small']=small_checks(p,out);p.close();del p;gc.collect()
    h,b,centers=tiled_layout(pm,tiles=(2,1),defect_tiles=((0,0),))
    ports=[dict(center_xy_m=c.tolist(),surface='top',driven=j==0) for j,c in enumerate(centers)]
    p=CompleteDefectivePlate(h,b,Material(),pm,ports);record['independent']=independent_reference(p,out);p.close();del p;gc.collect()
    # COMPLETE physical layout, ASSEMBLY/ACTIONS ONLY. No time stepping.
    h,b,centers=tiled_layout(pm,tiles=(3,2),defect_tiles=((0,0),))
    ports=[dict(center_xy_m=c.tolist(),surface='top',driven=j==0) for j,c in enumerate(centers)]
    ports.extend(dict(center_xy_m=centers[j].tolist(),surface='bottom',driven=False) for j in (4,5))
    tick=time.perf_counter();p=CompleteDefectivePlate(h,b,Material(),pm,ports);part=MassOrthogonalPartition(p,p.fine_columns())
    x=np.random.default_rng(7).normal(size=(p.n,2));record['complete_layout']=dict(assembly_s=time.perf_counter()-tick,
        report=p.report,partition=part.report,mass_error=error(p.grouped_mass.solve(p.m@x),x),projection_error=error(part.project(part.project(x)),part.project(x)))
    save(out/'complete-layout.json',record['complete_layout']);print('Eight-body assembly passed',p.n,'DOFs',flush=True)
    if args.gpu:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,out)
        from examples.defect_complete_gpu_check import run
        record['gpu']=run(p,part,out)
    p.close();save(out/'summary.json',dict(record,full_plate_transients=0,shortened_full_plate_transients=0,runpod_operations=0))


if __name__=='__main__':main()
