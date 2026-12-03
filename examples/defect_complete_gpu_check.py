"""GPU complete-layout operator checks and bounded 6-mm transient regression."""
import time
import numpy as np
from traxis.gpu_defect_complete import DeviceCompletePlate,DeviceRieszPartition
from traxis.defect_fullplate_runtime import ExactPlateExecution,reconstruct_study
from traxis.defect_mass_orthogonal_lts import element_stability,MassOrthogonalPartition
from examples.defect_optimization_gpu_check import measure,verify_replay
from examples.defect_optimization_check import error,save


def run(plate,partition,out):
    import cupy as cp
    before=cp.get_default_memory_pool().used_bytes();tick=time.perf_counter();owner=DeviceCompletePlate(plate);proj=DeviceRieszPartition(partition)
    rng=np.random.default_rng(721);a=rng.normal(size=(plate.n,1));x=cp.asarray(a,order='F');y=cp.empty_like(x)
    owner.apply(x,y);cp.cuda.Stream.null.synchronize();action_error=error(cp.asnumpy(y),plate.action(a))
    replay=verify_replay(cp,lambda:owner.apply(x,y),[owner],x,y);timing=measure(cp,lambda:owner.apply(x,y),[owner])
    proj.apply(x,y);cp.cuda.Stream.null.synchronize();projection_error=error(cp.asnumpy(y),partition.project(a))
    projection_replay=verify_replay(cp,lambda:proj.apply(x,y),[proj],x,y)
    result=dict(complete_layout_operator_error=action_error,complete_layout_projection_error=projection_error,
        capture=replay,projection_capture=projection_replay,timing=timing,device_increment_bytes=int(cp.get_default_memory_pool().used_bytes()-before),
        device_setup_s=time.perf_counter()-tick,layout_transient_steps=0)
    save(out/'gpu-operators.json',result)
    owner.close();proj.close();del owner,proj
    # No propagation of the complete layout. Only the explicitly small coupon.
    from examples.defect_complete_integration_check import component
    small=component();part=MassOrthogonalPartition(small,small.fine_columns());bound=element_stability(small);H=.9*float(bound['safe_lts2_coarse_cutoff_s']);steps=256;ratio=2
    amp=np.ones(1);t=np.arange(steps*ratio+1)*H/ratio
    f=200000.;source=np.sin(2*np.pi*f*t)*np.sin(np.pi*t/(5/f))**2
    engine=ExactPlateExecution(small,part,H,source,amp,bound)
    voltage,report=engine.run(out/'small-direct',component_only=True,checkpoint_seconds=9999)
    u=np.zeros(small.n);old=u.copy();force=small.drive_force(amp);states=[]
    # One driven port means its measured voltage is prescribed; compare FULL
    # mechanical states, not that trivially identical known source voltage.
    source_fn=lambda ts:0. if ts<0 else np.interp(ts,t,source)
    for j in range(steps):new=part.step(old,u,H,force,source_fn,j*H);old,u=u,new
    mechanical=error(cp.asnumpy(engine.u)[:,0],u);engine.close()
    # Test resume after an intentional bounded component interruption.
    first=ExactPlateExecution(small,part,H,source,amp,bound);first.run(out/'small-resume',component_only=True,max_chunks=3);first.close()
    second=ExactPlateExecution(small,part,H,source,amp,bound);resumed,rreport=second.run(out/'small-resume',component_only=True)
    resume_error=error(cp.asnumpy(second.u)[:,0],u);second.close()
    # Exact discrete two-phase superposition, using mechanical observables on
    # the same component. Use the electrode strain voltage before overwriting
    # its prescribed drive to make this a nontrivial reconstruction check.
    kernels=[];mechanical_outputs=[];raw_obs=small.g.toarray()[:,0]/small.cap[0]
    for phase in range(ratio):
        impulse=np.zeros_like(source);impulse[phase+1]=1.
        e=ExactPlateExecution(small,part,H,impulse,amp,bound);_,r=e.run(out/f'phase-{phase}',component_only=True)
        kernels.append(cp.asnumpy(e.trace));e.close()
    e=ExactPlateExecution(small,part,H,source,amp,bound);_,r=e.run(out/'small-raw',component_only=True);raw=cp.asnumpy(e.trace);e.close()
    from traxis.local_time import polyphase_reconstruct
    reconstructed=polyphase_reconstruct(np.asarray(kernels),source);broadband_error=error(reconstructed,raw)
    result['component']=dict(dofs=small.n,H_s=H,steps=steps,mechanical_GPU_CPU_error=mechanical,resumed_state_error=resume_error,
        nontrivial_broadband_strain_voltage_error=broadband_error,execution=report,resume=rreport)
    if max(action_error,projection_error,mechanical,resume_error,broadband_error)>2e-8:raise ArithmeticError(result)
    small.close();save(out/'gpu-complete.json',result);return result
