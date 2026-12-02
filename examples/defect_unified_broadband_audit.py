"""Exercise the unified GPU polyphase scheduler on one small component."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from traxis.defect_unified_solver import UnifiedDefectSolver,DefectOptions


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.local_cuda_root,out)
    s=UnifiedDefectSolver(fixture('recessed',True),DefectOptions(pzt_modes=True,dynamic_condensation=True),basis_cache=out/'body-basis')
    force=np.zeros(s.n);force[-1]=1e-15;H=1e-10;steps=64;rows=[]
    for ratio in (1,2,4):
        fine_index=np.arange(steps*ratio+1);histories=np.array([np.sin(fine_index*.07),np.sin(fine_index*.23),np.sin(fine_index*.41)],dtype=float)
        reconstructed,report=s.component_broadband_gpu(force,histories,H,ratio=ratio)
        for j,history in enumerate(histories):
            def source(t):
                k=int(round(t/(H/ratio)));return history[k] if 0<=k<len(history) else 0.
            direct,_=s.component_trace_gpu(force,source,H,steps,ratio=ratio)
            rel=error(reconstructed[j],direct)
            if rel>2e-8:raise ArithmeticError(('Polyphase scheduler changed voltage',ratio,j,rel))
            rows.append(dict(ratio=ratio,input_case=j,relative_error=rel))
        print('unified broadband ratio',ratio,'three inputs from',report['kernel_propagations'],'phase kernels',flush=True)
    save(out/'summary.json',dict(rows=rows,scope='Exact discrete multirate superposition with unchanged operator, source, electrodes and load',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0));s.close()


if __name__=='__main__':main()
