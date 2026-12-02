"""Direct complete component traces: retained exact vs combined unified solver.

Same physical nodal force, source, FP64 and global LF2 step. This is a 6-mm
coupon performance/accuracy experiment, never a shortened full-plate run.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from scipy.signal import hilbert
from examples.defect_unified_gpu_audit import refined_small
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error
from traxis.defect_unified_solver import UnifiedDefectSolver,DefectOptions
from traxis.gpu_defect_temporal_block import ComponentTemporalExecutor
from traxis.signal_comparison import waveform_metrics


def source(f):
    def value(t):
        return .5*(1-np.cos(2*np.pi*t/(5/f)))*np.sin(2*np.pi*f*t) if 0<=t<=5/f else 0.
    return value


def metrics(a,b):
    result=waveform_metrics(a,b);ea,eb=abs(hilbert(a)),abs(hilbert(b))
    result.update(envelope_relative_l2_percent=100*error(eb,ea),envelope_pearson=float(np.corrcoef(ea,eb)[0,1]))
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True)
    p.add_argument('--steps',type=int,default=32768);p.add_argument('--frequencies',nargs='+',type=int,default=FREQUENCIES)
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    out.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    H=1e-10;all_rows=[];signals={};timing_rows=[]
    for geometry in ('intact','recessed'):
        tick=time.perf_counter();model=refined_small(geometry);assembly_s=time.perf_counter()-tick
        physical=np.zeros(model.nd);top=(np.arange(model.nd)<3*model.nh)&(model.components==2)&(abs(model.xyz[:,2]-.003175)<1e-13)
        weights=np.exp(-np.sum(model.xyz[top,:2]**2,axis=1)/.0004**2);physical[top]=1e-12*weights/weights.sum()
        tick=time.perf_counter();baseline=UnifiedDefectSolver(model);baseline_setup=time.perf_counter()-tick
        tick=time.perf_counter();candidate=UnifiedDefectSolver(model,DefectOptions(pzt_modes=True,thickness_degree=7,dynamic_condensation=True),basis_cache=out/'small-basis');candidate_setup=time.perf_counter()-tick
        # Shared first-use cost is measured and charged to both configurations.
        tick=time.perf_counter();owner=baseline.device_operator();x=cp.zeros((baseline.n,1),dtype=cp.float64,order='F');y=cp.empty_like(x)
        owner.apply(x,y);cp.cuda.Stream.null.synchronize();common_first_use_s=time.perf_counter()-tick
        reference=ComponentTemporalExecutor(baseline,blocked=False)
        f0=np.asarray(baseline.projection.T@physical);f1=np.asarray(candidate.projection.T@physical)
        acceleration=baseline.inverse_mass(f0)[:,None];arrays={}
        for f in args.frequencies:
            func=source(f);samples=np.array([func(j*H) for j in range(args.steps)])[:,None]
            a,ta=reference.run(acceleration,samples,H)
            b,tb=candidate.component_trace_gpu(f1,func,H,args.steps,ratio=1,fused=True)
            if len(a)!=len(b):raise ArithmeticError('Mismatching physical recording grids')
            arrays[f'{f}_reference']=a;arrays[f'{f}_combined']=b;signals[geometry,f]=(a,b)
            row=dict(geometry=geometry,frequency_hz=f,metrics=metrics(a,b),reference=ta,combined=tb,
                direct_execution_speedup=ta['execution_s']/tb['execution_s'],reference_preprocessing_s=assembly_s+baseline_setup+common_first_use_s+reference.preprocessing_s,
                combined_preprocessing_s=assembly_s+candidate_setup+common_first_use_s,
                source='Same declared Gaussian nodal z-force beneath the PZT, 1e-12 N total, five-cycle Hann-sine',recording_s=args.steps*H)
            all_rows.append(row);timing_rows.append(row);print('direct complete trace',geometry,f,'speedup',row['direct_execution_speedup'],'voltage error',row['metrics']['raw_voltage_difference_percent'],'%',flush=True)
            save(out/'checkpoint.json',dict(rows=all_rows))
        # Genuine connected-component shared-state blocking is tested cheaply,
        # independently of the modal-substep method. Never applied to a plate.
        blocked=ComponentTemporalExecutor(baseline,blocked=True);nt=min(256,args.steps)
        samples=np.array([source(300000)(j*H) for j in range(nt)])[:,None]
        a,ta=reference.run(acceleration,samples,H);b,tb=blocked.run(acceleration,samples,H,tile=16)
        block_result=dict(reference=ta,blocked=tb,voltage_error_percent=100*error(b,a),execution_speedup=ta['execution_s']/tb['execution_s'])
        save(out/f'{geometry}-shared-block.json',block_result)
        # Exercise the existing exact broadband reconstruction through the
        # actual fused global-LF2 path, including the original source indexing.
        nt=64;impulse=lambda t:1. if abs(t-H)<H*1e-6 else 0.
        kernel,_=candidate.component_trace_gpu(f1,impulse,H,nt,ratio=1)
        fs=np.sin(np.arange(nt+1)*.17);fs[0]=0.
        def table(t):
            j=int(round(t/H));return fs[j] if 0<=j<len(fs) else 0.
        direct,_=candidate.component_trace_gpu(f1,table,H,nt,ratio=1)
        reconstructed=candidate.broadband_reconstruct(kernel[None,:,None],fs)[:,0]
        broadband=error(reconstructed,direct)
        if broadband>2e-9:raise ArithmeticError('Unified discrete broadband reconstruction failed')
        save(out/f'{geometry}-broadband.json',dict(relative_error=broadband,steps=nt,source_fitting=False))
        np.savez_compressed(out/f'{geometry}-traces.npz',**arrays,dt_s=H)
        baseline.close();candidate.close();del baseline,candidate,reference,blocked,model,owner,x,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    differences=[]
    for f in args.frequencies:
        ai,bi=signals['intact',f];ad,bd=signals['recessed',f];truth=ad-ai;value=bd-bi
        differences.append(dict(frequency_hz=f,metrics=metrics(truth,value),reference_defect_l2_v=float(np.linalg.norm(truth)),
            absolute_error_l2_v=float(np.linalg.norm(value-truth)),scope='Component benchmark recording, not the independent 350-us fine qualification'))
    save(out/'summary.json',dict(rows=all_rows,defect_voltage=differences,steps=args.steps,H_s=H,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        note='Direct whole-trace timings at same physical source and step; no individual speedups multiplied'))


if __name__=='__main__':main()
