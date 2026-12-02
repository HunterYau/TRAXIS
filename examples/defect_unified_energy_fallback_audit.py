"""Small source-free energy and ordinary-GPU fallback verification."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from examples.defect_fine_reduction_audit import fixture
from examples.defect_unified_multi_pzt_audit import fixture as multi_fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from traxis.defect_unified_solver import UnifiedDefectSolver,DefectOptions
from traxis.local_time import lf2_step
from traxis.defect_plate_unified import UnifiedDefectivePlate
from traxis.config import Material
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.local_cuda_root,out)
    import cupy as cp
    from traxis.gpu_defect_lts_runtime import ReferenceModalLF2
    model=fixture('recessed',True);s=UnifiedDefectSolver(model,DefectOptions(pzt_modes=True,dynamic_condensation=True),basis_cache=out/'body-basis')
    owner=s.device_operator();n=s.n;nh=s.nh;H=1e-10;rng=np.random.default_rng(42);fine=np.arange(n)>=nh
    initial=rng.normal(size=n)/np.sqrt(s.m.diagonal())*1e-15;mass=s.m.toarray();A=s.action(np.eye(n));rows=[]
    drive=cp.zeros((n,1),dtype=cp.float64,order='F');reference=ReferenceModalLF2(owner,nh,drive)
    for ratio in (2,4):
        certificate=s.component_certificate(H,fine,ratio)
        I=np.eye(n);B=I-lf2_step(I,I,H,ratio,lambda x:A@x,lambda x:A@(x*fine[:,None]),fine,0.,lambda t:0.,0.)
        effective=mass@B/(H*H)
        def energy(old,u):return .5*((u-old)@mass@(u-old)/(H*H)+old@effective@u)
        start=energy(initial,initial);states=[]
        for fused in (False,True):
            old=cp.asarray(initial[:,None],order='F');u=old.copy();new=cp.empty_like(u);samples=cp.zeros(ratio)
            stream=cp.cuda.Stream(non_blocking=True);owner.bind_stream(stream)
            def one():
                if fused:owner.fused_lf2(old,u,new,H,ratio,drive[nh:],samples)
                else:reference.apply(old,u,new,H,ratio,samples)
                cp.copyto(old,u);cp.copyto(u,new)
            with stream:
                one();stream.synchronize();cp.copyto(old,cp.asarray(initial[:,None],order='F'));cp.copyto(u,old);stream.synchronize()
                stream.begin_capture()
                for _ in range(16):one()
                graph=stream.end_capture();energies=[];tick=time.perf_counter()
                for checkpoint in range(16):
                    for _ in range(16):graph.launch(stream=stream)
                    stream.synchronize();o=cp.asnumpy(old)[:,0];v=cp.asnumpy(u)[:,0];energies.append(energy(o,v))
                elapsed=time.perf_counter()-tick
            owner.bind_stream(cp.cuda.Stream.null);states.append(v.copy());drift=max(abs(np.array(energies)-start))/start
            if drift>2e-7:raise ArithmeticError(('Source-free discrete energy growth',ratio,fused,drift))
            rows.append(dict(ratio=ratio,fused=fused,steps=4096,execution_s=elapsed,relative_discrete_energy_drift=float(drift),stability=certificate))
            print('source-free component energy',ratio,fused,drift,flush=True)
        rows[-1]['state_difference_from_selected_reference']=error(states[1],states[0])
        save(out/'energy-checkpoint.json',dict(energy=rows))
    force=np.zeros(n);force[-1]=1e-15;source=lambda t:np.sin(2*np.pi*200000*t)
    native_trace,_=s.component_trace_gpu(force,source,H,32,ratio=2)
    fallback=UnifiedDefectSolver(model,DefectOptions(pzt_modes=True,dynamic_condensation=True,native_gpu=False),basis_cache=out/'body-basis')
    fallback_trace,report=fallback.component_trace_gpu(force,source,H,32,ratio=2)
    difference=error(fallback_trace,native_trace)
    if difference>2e-8 or report['cuda_graphs_used']:raise ArithmeticError('Ordinary GPU fallback changed recurrence')
    result=dict(energy=rows,ordinary_gpu_trace_relative_error=difference,ordinary_gpu_report=report)
    s.close();fallback.close()
    # Off-axis permittivity deliberately disables exact separation. The full
    # sparse interior solve must remain available, in both GPU backends.
    mesh,body,centers,pm=multi_fixture(.00049375);c,e,eps=pm.stress_charge;eps=eps.copy();eps[0,2]=eps[2,0]=.03*np.sqrt(eps[0,0]*eps[2,2])
    material=SimpleNamespace(stress_charge=(c,e,eps),density_kg_m3=pm.density_kg_m3)
    plate=UnifiedDefectivePlate(mesh,body.mesh,Material(),material,centers,driven_ports=(0,),allow_unqualified_contact=True)
    if plate.electrical is not None:raise ArithmeticError('Off-axis full-potential fallback was not selected')
    xcpu=rng.normal(size=(plate.n,1));x=cp.asarray(xcpu,order='F');y=cp.empty_like(x);checks=[]
    for native in (False,True):
        device=plate.device_operator(native=native);device.apply(x,y);cp.cuda.Stream.null.synchronize();rel=error(cp.asnumpy(y),plate.action(xcpu))
        if rel>2e-9:raise ArithmeticError('Full interior dielectric fallback changed electromechanics')
        checks.append(dict(native=native,relative_error=rel,configuration=device.report));plate.close()
    result['full_interior_electrical_fallback']=checks
    result.update(full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    save(out/'summary.json',result)


if __name__=='__main__':main()
