"""Small ordinary CuPy fallback vs native graph execution, fixed inputs only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from examples.defect_optimization_gpu_check import verify_replay
from traxis.fine_pzt_reduction_research import ProjectedExactComponent,FineCoupledCMS
from traxis.grouped_component_mass_research import grouped_device_exact,attach_grouped_cms_mass


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    from traxis.gpu_defect_cms_research import DeviceCMS
    model=fixture('intact',True);exact=ProjectedExactComponent(model);cms=FineCoupledCMS(model,full_static=True);rows=[]
    for native in (False,True):
        for name,cpu in (('exact',exact),('cms',cms)):
            if name=='exact':device=grouped_device_exact(cpu,native=native)
            else:
                device=DeviceCMS(cpu,native=native);attach_grouped_cms_mass(device,cpu.mass)
            xcpu=np.asfortranarray(np.random.default_rng(39).normal(size=(cpu.n,1)));x=cp.asarray(xcpu,order='F');y=cp.empty_like(x)
            device.apply(x,y);cp.cuda.Stream.null.synchronize();relative=error(cp.asnumpy(y)[:,0],cpu.action(xcpu[:,0]))
            if relative>2e-9:raise ArithmeticError('Fallback/native numerical mismatch')
            record=dict(name=name,native=native,relative_error=relative,graph_capture_supported=device.cuda_graph_capture_supported)
            if native:record['replay']=verify_replay(cp,lambda:device.apply(x,y),[device],x,y)
            rows.append(record);device.close()
    save(out/'fallbacks.json',dict(results=rows,full_plate_simulations=0,runpod_operations=0));print(rows,flush=True)


if __name__=='__main__':main()
