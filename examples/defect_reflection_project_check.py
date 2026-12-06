"""Bounded planar mass factors, all sectors/RHS; zero time steps."""
import argparse,json,gc
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from traxis.defect_extruded_optimization import _line_forms
    from traxis.defect_reflection_mass import ReflectionFactor
    from traxis.gpu_batched_reflection import BatchedReflectionFactor,ProjectedReflectionFactor
    from examples.defect_targeted_controlled_check import timed
    rows=[]
    for n in (17,33,49):
        axis=np.linspace(-.0175,.0175,n);M=_line_forms(axis,6)[0];A=sparse.kron(sparse.csr_matrix(M),sparse.csr_matrix(M),format='csr');xy=np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1).reshape(-1,2);xyz=np.c_[xy,np.zeros(len(xy))]
        for rhs in (3,21):
            old=ReflectionFactor(A,xyz,[0.,0.],rhs);new=ProjectedReflectionFactor(A,xyz,[0.,0.],rhs);b=np.random.default_rng(31).normal(size=(len(xyz),rhs));old.rhs[:]=cp.asarray(b);new.rhs[:]=old.rhs;stream=cp.cuda.Stream(non_blocking=True);old.bind_stream(stream);new.bind_stream(stream)
            with stream:old.solve();new.solve()
            stream.synchronize();x=cp.asnumpy(new.result);y=cp.asnumpy(old.result);error=float(np.linalg.norm(x-y)/np.linalg.norm(y));residual=float(np.linalg.norm(A@x-b)/np.linalg.norm(b))
            if max(error,residual)>2e-12:raise ArithmeticError((error,residual))
            before=timed(cp,stream,old.solve,batch=8,repeats=7,launches=4);after=timed(cp,stream,new.solve,batch=8,repeats=7,launches=4);row=dict(n=len(xyz),nrhs=rhs,relative_error=error,residual=residual,old=before,new=after,speedup=before['seconds']/after['seconds'],old_bytes=old.bytes(),new_bytes=new.bytes(),report=new.report);rows.append(row);print(len(xyz),rhs,row['speedup'],error,flush=True);old.close();new.close();del old,new,b,x,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        (a.output/'qualification.json').write_text(json.dumps(dict(rows=rows,full_plate_steps=0,component_steps=0),indent=2)+'\n')

if __name__=='__main__':main()
