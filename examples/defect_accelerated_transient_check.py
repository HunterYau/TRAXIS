"""Independent and combined changing-state component trajectories, no plate.

Hard independent-domain guard; all tests are local. Random displacement
initial states exercise every coordinate; they are not training signals or
experimental waveforms. Scientific journaling is checked separately.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save


def energy(p,u,old,H):
    v=(u-old)/H
    return float(.5*(v.T@(p.m@v))[0,0]+.5*(old.T@p.stiffness(u))[0,0])


def trajectory(engine,u,old,N):
    cp=engine.cp;H=engine.H
    if engine.plate.n>150000 or np.ptp(engine.plate.host_mesh.points_m[:,:2],axis=0).max()>.15000001 or N>8192:raise ValueError('Independent component trajectory guard')
    if N%16:raise ValueError('Test uses complete graph tiles')
    with engine.stream:
        engine.u[:]=cp.asarray(u);engine.old[:]=cp.asarray(old);engine.counter[:]=0
        engine._one();engine.stream.synchronize()  # Warm first-use kernels/library, then reset.
        engine.u[:]=cp.asarray(u);engine.old[:]=cp.asarray(old);engine.counter[:]=0;engine.trace.fill(0.)
        engine.stream.begin_capture()
        for _ in range(16):engine._one()
        graph=engine.stream.end_capture();engine.stream.synchronize();begin=time.perf_counter()
        for _ in range(N//16):graph.launch(stream=engine.stream)
        engine.stream.synchronize();elapsed=time.perf_counter()-begin
        x=cp.asnumpy(engine.u);previous=cp.asnumpy(engine.old);v=cp.asnumpy(engine.trace);probe=cp.asnumpy(engine.value)
    return x,previous,v,probe,elapsed


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--subdivisions',type=int,default=1);ap.add_argument('--steps',type=int,default=1024);ap.add_argument('--cuda-root',type=Path,required=True);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.cuda_root,args.output)
    import cupy as cp,psutil
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_scientific_recording import ScientificExecution
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    p,cfg,assembly=component(args.subdivisions);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,args.output/'stability-cache')
    H=2e-9
    if H>=cert['uniform_dt_cutoff_s']:raise ArithmeticError('Component test step fails actual certificate')
    source=np.zeros(args.steps+1);amp=np.array([1.,0.]);rng=np.random.default_rng(553);u=rng.normal(size=(p.n,1))*1e-11;old=u.copy();E=energy(p,u,old,H);rows={}
    combinations=[('reference',None,False,False),('sparse_observation',{},True,False),('fused_uniform',dict(reference_operator=True),False,True),
        ('combined',dict(compact=True,shared_mass=False,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16),True,True)]
    for name,features,readout,fusion in combinations:
        folder=args.output/name;tick=time.perf_counter()
        kw=dict(ratio=1,recording=cfg,record_directory=folder/'science')
        engine=ScientificExecution(p,part,H,source,amp,cert,**kw) if features is None else AcceleratedScientificExecution(p,part,H,source,amp,cert,features=features,sparse_readout=readout,fused_update=fusion,**kw)
        init=time.perf_counter()-tick;x,previous,v,probe,elapsed=trajectory(engine,u,old,args.steps)
        if name=='reference':x0=x.copy();v0=v.copy();probe0=probe.copy()
        errors=dict(state=relative(x,x0),receiver_voltage=relative(v[:,1],v0[:,1]),charge_observation=relative(probe[-2:],probe0[-2:]),energy_drift=abs(energy(p,x,previous,H)/E-1))
        if max(errors.values())>2e-8:raise ArithmeticError((name,errors))
        rows[name]=dict(errors=errors,elapsed_s=elapsed,step_s=elapsed/args.steps,initialization_s=init,active_pool_bytes=int(cp.get_default_memory_pool().used_bytes()),host_rss_bytes=psutil.Process().memory_info().rss,
            actual_backend=engine.operator.owner.report,features=features,readout=readout,fused_update=fusion)
        save(args.output/'transient-check.json',dict(rows=rows,n=p.n,pzt_nodes=len(p.body_mesh.points_m),steps=args.steps,H_s=H,scope='Random-initial-state 150x50-mm component, not full-plate signals',full_plate_simulations=0,runpod_operations=0))
        print(name,elapsed,errors,flush=True);engine.close();del engine;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    solver.close();p.close()


if __name__=='__main__':main()
