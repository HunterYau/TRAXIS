"""Two physical PZTs on a 6-mm defective coupon; independent FEM comparison."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from traxis.config import Material
from traxis.pzt_receiver import DiskGeometry
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches,host_assembly
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_piezo_research import make_component,CoupledDefectReference
from traxis.defect_plate_unified import UnifiedDefectivePlate
from traxis.defect_unified_solver import UnifiedDefectSolver
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error


def fixture(depth):
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    patches,_,_=base_patches(pm);mesh=recessed_host(mesh_from_patches(patches,1,[0.,.00049375,.003175]),depth)
    component=make_component(DiskGeometry((0.,0.),.0004,.0002,'top',1),pm,rings=1,sectors=4,layers=1)
    centers=np.array([[-.0012,0.],[.0012,0.]])
    return mesh,component,centers,pm


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--local-cuda-root',type=Path)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<1.5*2**30:raise MemoryError('Small two-body validation needs 1.5 GiB headroom')
    if args.gpu:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,out)
        import cupy as cp
        from examples.defect_optimization_gpu_check import measure,verify_replay
    records=[];geometries={}
    for name,depth in (('intact',0.),('recessed',.00049375)):
        mesh,component,centers,pm=fixture(depth);tick=time.perf_counter();ha=host_assembly(mesh,Material())
        host=SimpleNamespace(mesh=mesh,stiffness=ha.k,mass=ha.m,ns=len(mesh.points_m))
        reference=CoupledDefectReference(host,component,centers,max_dofs=7000);reference_setup=time.perf_counter()-tick
        tick=time.perf_counter();plate=UnifiedDefectivePlate(mesh,component.mesh,Material(),pm,centers,driven_ports=(0,),allow_unqualified_contact=True)
        solver=UnifiedDefectSolver.from_plate(plate);setup=time.perf_counter()-tick
        print('two physical PZTs',name,plate.n,'DOFs',flush=True);rows=[]
        for f in FREQUENCIES:
            old=reference.solve(f,driven={0:1.});new=plate.harmonic(f,driven={0:1.})
            verror=100*abs(new['voltage_v'][1]-old['voltage_v'][1])/max(abs(old['voltage_v'][1]),1e-300)
            uerror=error(new['displacement'],old['displacement'])
            if max(verror,uerror*100)>1e-5:raise ArithmeticError(('Independent multi-PZT discrepancy',name,f,verror,uerror))
            forward=plate.harmonic(f,driven={0:1.,1:0.});reverse=plate.harmonic(f,driven={0:0.,1:1.})
            a,b=forward['free_electrode_charge_c'][1],reverse['free_electrode_charge_c'][0]
            reciprocity=abs(a-b)/max(abs(a),abs(b),1e-300)
            if reciprocity>1e-8:raise ArithmeticError('Physical electrode reciprocity failed')
            row=dict(frequency_hz=f,voltage_v=new['voltage_v'].tolist(),reference_voltage_v=old['voltage_v'].tolist(),voltage_error_percent=float(verror),
                displacement_error_percent=100*uerror,electrode_charge_reciprocity_relative=float(reciprocity),balanced_residual=new['residual'],solve_s=new['solve_s'])
            rows.append(row);print(name,f,'voltage error',verror,'%',flush=True)
        record=dict(geometry=name,rows=rows,reference_setup_s=reference_setup,unified_setup_s=setup,solver=solver.report)
        if args.gpu:
            device=solver.device_operator();rng=np.random.default_rng(3);a=rng.normal(size=(solver.n,1));x=cp.asarray(a,order='F');y=cp.empty_like(x)
            device.apply(x,y);cp.cuda.Stream.null.synchronize();rel=error(cp.asnumpy(y),solver.action(a))
            if rel>2e-9:raise ArithmeticError('Multi-PZT GPU action failed')
            record['gpu']=dict(relative_error=rel,timing=measure(cp,lambda:device.apply(x,y),[device]),
                replay=verify_replay(cp,lambda:device.apply(x,y),[device],x,y),configuration=device.report)
        geometries[name]=rows;records.append(record);save(out/'checkpoint.json',dict(records=records));solver.close()
    differences=[]
    for a,b in zip(geometries['intact'],geometries['recessed']):
        def z(q):return q if isinstance(q,complex) else complex(q)
        dv=b['voltage_v'][1]-a['voltage_v'][1];rv=b['reference_voltage_v'][1]-a['reference_voltage_v'][1]
        differences.append(dict(frequency_hz=a['frequency_hz'],defect_voltage_v=dv,reference_defect_voltage_v=rv,error_percent=100*abs(dv-rv)/max(abs(rv),1e-300)))
    save(out/'summary.json',dict(records=records,defect_voltage=differences,scope='Two 0.4-mm-radius PZTs, 6-mm coupon, independent 3D FEM assembly, ideal electrodes',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
