"""I/O ordering and failure checks, arbitrary numeric buffers, no PDE."""
import argparse,json,time
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp
    from traxis.defect_async_snapshots import PinnedSnapshots
    from traxis.defect_fullplate_runtime import atomic_npz
    rows=[]
    for n in (8192,524288):
        for mode in ('synchronous','asynchronous'):
            folder=a.output/f'{n}-{mode}';folder.mkdir();stream=cp.cuda.Stream(non_blocking=True);u=cp.zeros((n,1),dtype=cp.float64,order='F');old=cp.zeros_like(u);stream.synchronize();sink=PinnedSnapshots(stream,n) if mode=='asynchronous' else None;t=time.perf_counter()
            for j in range(12):
                with stream:u.fill(j);old.fill(-j)
                if sink:sink(folder/f'{j}.npz',u,old,test_fixture=np.array(True))
                else:
                    stream.synchronize();atomic_npz(folder/f'{j}.npz',u_m=cp.asnumpy(u)[:,0],previous_u_m=cp.asnumpy(old)[:,0],test_fixture=np.array(True))
            if sink:sink.close()
            elapsed=time.perf_counter()-t
            for j in range(12):
                with np.load(folder/f'{j}.npz') as z:
                    if not np.all(z['u_m']==j) or not np.all(z['previous_u_m']==-j):raise ArithmeticError('Snapshot overwritten before commit')
            rows.append(dict(n=n,mode=mode,wall_s=elapsed,pipeline=sink.report if sink else None))
    stream=cp.cuda.Stream(non_blocking=True);pool=PinnedSnapshots(stream,8,slots=1);bad=a.output/'missing-folder'/'state.npz';x=cp.zeros((8,1));pool(bad,x,x);rejected=False
    try:pool.flush()
    except RuntimeError:rejected=True
    try:pool.close()
    except RuntimeError:pass
    if not rejected:raise ArithmeticError('Snapshot failure was hidden')
    result=dict(rows=rows,failure_propagation=True,bitwise_values=True,scope='Arbitrary numeric I/O fixture, not physical fields',full_plate_steps=0,component_steps=0);(a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
