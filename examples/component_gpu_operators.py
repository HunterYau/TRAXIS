"""Small/isolated component GPU geometry and CMS stiffness benchmarks only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,gc
from pathlib import Path
import numpy as np


def benchmark(cp,action):
    action();cp.cuda.get_current_stream().synchronize();stream=cp.cuda.Stream(non_blocking=True)
    with stream:
        action();stream.synchronize();stream.begin_capture()
        try:
            for _ in range(8):action()
        finally:graph=stream.end_capture()
        for _ in range(3):graph.launch(stream=stream)
        times=[]
        for _ in range(3):
            a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream)
            for _ in range(3):graph.launch(stream=stream)
            b.record(stream);b.synchronize();times.append(cp.cuda.get_elapsed_time(a,b)/24)
    return dict(median_ms=float(np.median(times)),samples_ms=times)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path);p.add_argument('--skip-geometry',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,args.output)
    import cupy as cp,psutil
    if min(psutil.virtual_memory().available,cp.cuda.runtime.memGetInfo()[0])<2*2**30:raise MemoryError('Need 2 GiB headroom')
    from traxis.spectral_partial import component,TensorReference
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.gpu_spectral_partial import DeviceTensor
    from traxis.gpu_compact_pzt_geometry import CompactDeviceTensor
    from traxis.pzt_component_research import body,CraigBampton
    from traxis.gpu_cached_lu import CachedLU
    from traxis.gpu_native_cusparse import NativeCachedLU
    from traxis.gpu_spectral_matrixfree import KERNELS
    from scipy.sparse.linalg import splu
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'));geometry=[]
    for rings in ([] if args.skip_geometry else (6,8)):
        d=component(DiskGeometry((.012,.012),.005,.0005,'top',1),mat,rings=rings,sectors=64,layers=1)
        reference=DeviceTensor(d.tensor);compact=CompactDeviceTensor(d.tensor);n=d.n;rng=np.random.default_rng(47)
        mechanical=cp.asarray(rng.normal(size=3*n));phi=cp.asarray(rng.normal(size=n));y=cp.empty(3*n);q=cp.empty(n);yc=cp.empty_like(y);qc=cp.empty_like(q);errors=[]
        for mode in (0,1,2,3):
            inp=mechanical if mode==0 else phi;reference.apply(inp,y,q,mode);compact.apply(inp,yc,qc,mode)
            for a,b in [(y,yc),(q,qc)]:
                err=float(cp.linalg.norm(a-b).get()/max(float(cp.linalg.norm(a).get()),1e-300));errors.append(err)
                if err>1e-11:raise ArithmeticError(('compact parity',rings,mode,err))
        old=benchmark(cp,lambda:reference.apply(mechanical,y,q,0));new=benchmark(cp,lambda:compact.apply(mechanical,yc,qc,0))
        geometry.append(dict(rings=rings,report=compact.report,maximum_action_error=max(errors),reference=old,compact=new,
            speedup=old['median_ms']/new['median_ms'],qualification='K_E and B-transpose tensor action only; not a complete PZT/LTS step'))
        print('compact',rings,geometry[-1],flush=True)
        del d,reference,compact;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    # Tiny standalone whole electromechanical stiffness versus projected CMS.
    c=body(root,rings=2,sides=16);tensor=DeviceTensor(TensorReference(c.mesh,c.material));n=c.n;inside=cp.asarray(c.inside,dtype=cp.int32)
    fact=NativeCachedLU(CachedLU(splu(c.assembly.dielectric[c.inside][:,c.inside].tocsc()),1))
    module=cp.RawModule(code=KERNELS,options=('--std=c++11','--fmad=false'))
    extract=module.get_function('extract');insert=module.get_function('insert');rank=module.get_function('rank_one')
    x=cp.asarray(np.random.default_rng(8).normal(size=3*n));y=cp.empty_like(x);bt=cp.empty(n);phi=cp.zeros(n);correction=cp.empty_like(x);dummy=cp.empty(n);g=cp.asarray(c.g);ni=len(c.inside)
    def full():
        tensor.apply(x,y,bt,0);extract(((ni+255)//256,),(256,),(inside,bt,fact.rhs,np.int32(ni)))
        val=fact.solve();phi.fill(0.);insert(((ni+255)//256,),(256,),(inside,val,phi,np.int32(ni)))
        tensor.apply(phi,correction,dummy,3);cp.add(y,correction,out=y)
        rank((1,),(256,),(g,x,y,np.int32(3*n),np.float64(c.C)))
    # The benchmark creates its own stream; use a tiny wrapper to bind once
    # before capture/execution, never mutating stream handles inside capture.
    def timed_full():
        stream=cp.cuda.Stream(non_blocking=True);fact.bind_stream(stream)
        with stream:
            full();stream.synchronize();stream.begin_capture()
            try:
                for _ in range(8):full()
            finally:graph=stream.end_capture()
            times=[]
            for _ in range(3):
                a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream)
                for _ in range(3):graph.launch(stream=stream)
                b.record(stream);b.synchronize();times.append(cp.cuda.get_elapsed_time(a,b)/24)
        return dict(median_ms=float(np.median(times)),samples_ms=times)
    reference=timed_full();actual=cp.asnumpy(y);expected=c.Kopen@cp.asnumpy(x)
    if np.linalg.norm(actual-expected)/np.linalg.norm(expected)>1e-11:raise ArithmeticError('Full tensor electrostatic action mismatch')
    old_tensor=tensor;tensor=CompactDeviceTensor(TensorReference(c.mesh,c.material));compact_small=timed_full()
    compact_error=float(np.linalg.norm(cp.asnumpy(y)-expected)/np.linalg.norm(expected))
    if compact_error>1e-11:raise ArithmeticError('Compact full electromechanical action mismatch')
    tensor=old_tensor
    cms=[]
    from traxis.gpu_pzt_body import DENSE_KERNEL
    dense_kernel=cp.RawKernel(DENSE_KERNEL,'local_matvec',options=('--std=c++11','--fmad=false'))
    for modes,degree,mass in [(24,None,False),(24,8,False),(24,8,True),(64,None,False)]:
        rom=CraigBampton(c,modes,electrical_attachment=True,inertia_degree=degree,mass_attachment=mass)
        K=cp.asarray(rom.Kopen,order='C');z=cp.asarray(np.random.default_rng(9).normal(size=len(K)));out=cp.empty_like(z)
        timing=benchmark(cp,lambda:dense_kernel((len(K),),(128,),(K,z,out,np.int32(len(K)))))
        error=np.linalg.norm(cp.asnumpy(out)-rom.Kopen@cp.asnumpy(z))/np.linalg.norm(cp.asnumpy(out))
        cms.append(dict(modes=modes,inertia_degree=degree,mass_attachment=mass,reduced_dofs=len(K),stiffness=timing,stiffness_only_speedup=reference['median_ms']/timing['median_ms'],gpu_relative_error=float(error),
            qualification='Existing FP64 CUDA dense matvec, reduced stiffness only; excludes coupled mass solve, interface mapping and basis setup'))
    fact.close();result=dict(geometry=geometry,small_full_electromechanical_stiffness=reference,
        compact_small_electromechanical_stiffness=compact_small,compact_small_action_relative_error=compact_error,cms=cms,full_plate_simulations=0)
    (args.output/'gpu-operators.json').write_text(json.dumps(result,indent=2));print(json.dumps(cms),flush=True)
if __name__=='__main__':main()
