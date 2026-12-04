"""Manual destination hardware/dependency/ABI preflight. Zero plate steps."""
import json,sys,argparse
import numpy as np


def main():
    import scipy,psutil,h5py,matplotlib,imageio,cupy as cp
    from scipy.sparse import csc_matrix
    from traxis.gpu_cached_lu import CachedLU
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--library-only',action='store_true');args=parser.parse_args()
    if sys.version_info[:2]!=(3,12):raise RuntimeError('Prepared dependency environment targets Python 3.12')
    info=cp.cuda.runtime.getDeviceProperties(0);free,total=cp.cuda.runtime.memGetInfo()
    if not args.library_only:
        if b'H100' not in info['name']:raise RuntimeError('Requested destination is an H100; inspect hardware before manual run')
        if total<80_000_000_000 or psutil.virtual_memory().total<240_000_000_000:raise MemoryError('Destination does not provide the intended 80-GB GPU / approximately 251-GB RAM allocation')
    from scipy.sparse.linalg import splu
    from traxis.gpu_native_cusparse import NativeLibrary,NativeCachedLU
    native=NativeLibrary()
    A=np.array([[2.,.2],[.2,3.]],dtype=np.float64);plan=NativeCachedLU(CachedLU(splu(csc_matrix(A))),native)
    stream=cp.cuda.Stream(non_blocking=True);plan.bind_stream(stream)
    with stream:
        plan.rhs[:]=cp.asarray([[1.],[2.]]);plan.solve();stream.synchronize()
        stream.begin_capture();plan.solve();graph=stream.end_capture()
        plan.rhs[:]=cp.asarray([[2.],[3.]]);graph.launch(stream=stream);stream.synchronize();result=cp.asnumpy(plan.result)[:,0]
    error=float(np.linalg.norm(result-np.linalg.solve(A,[2.,3.]))/np.linalg.norm(result));plan.close()
    if error>2e-12:raise ArithmeticError('Native FP64 SpSM graph changed-input equivalence failed')
    print(json.dumps(dict(gpu=info['name'].decode(),free_vram_bytes=free,total_vram_bytes=total,host_ram_bytes=psutil.virtual_memory().total,
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,cupy=cp.__version__,h5py=h5py.__version__,native_library=native.identity,
        time_steps=0,simulation_launched=False,native_graph_relative_error=error,hardware_allocation_verified=not args.library_only,full_model_fit_verified=False),indent=2))
if __name__=='__main__':main()
