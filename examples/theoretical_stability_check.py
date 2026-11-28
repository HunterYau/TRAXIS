"""Tiny GPU checker validation; no production plate or time propagation."""
import argparse,json,os
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--local-cuda-root',type=Path);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        libraries=cuda_paths(args.local_cuda_root,args.output)
    import cupy as cp,psutil
    if min(cp.cuda.runtime.memGetInfo()[0],psutil.virtual_memory().available)<2*2**30:raise MemoryError('Need 2 GiB for small component check')
    from traxis.convergence_cutoff import weighted_cutoff_ritz,verify
    records=[]
    for high in (3.2,3.95,3.999999,4.001):
        B=cp.diag(cp.asarray([0.,.1,1.,high]));M=cp.diag(cp.asarray([1.,2.,3.,4.]))
        r=weighted_cutoff_ritz(cp,lambda x:B@x,lambda x:M@x,4,ncv=4,need_minimum=True)
        assert (r['decision']=='accepted')==(high<4.),r
        records.append(dict(test='GPU theoretical boundary',largest_exact_score=high,result=r))
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.spectral_partial import component
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.convergence_exact import build_system,assembled_upper
    from traxis.convergence_time import PolynomialAction
    from traxis.gpu_local_aluminum import fine_partition,HybridReusable
    from traxis.gpu_spectral_solver_optimized import FastReusable
    root=Path(__file__).resolve().parents[1];centers=[(.04,.04),(.12,.04)]
    layout=make_layout(Plate(.16,.08,.001),(16,8,1),2,max_dofs=150000)
    mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    def geo(center,surface):return DiskGeometry(center,.005,.0005,surface,1)
    data=component(geo(centers[0],'top'),material,rings=1,sectors=8,layers=1)
    bound=assembled_upper(layout,mesh,data.body_eigenvalue_bound);ports=[];masses=[];n=3*mesh.n
    for center,surface,kind in ((centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')):
        a=LocalAttachment(data,mesh,geo(center,surface),first_dof=n,electrical=kind);ports.append(a);n=a.next_dof
        masses.append(ConsistentMass(a,np.tile(mesh.diagonal,3)))
    force=np.zeros(n);force[ports[0].indices]=-ports[0].coupling
    for backend in ('reference','exact'):
        system=build_system(build_gpu_tensor(layout,Material()),mesh,ports,masses,backend=backend)
        try:
            fine=fine_partition(system,force);actions=(FastReusable if backend=='exact' else HybridReusable)(system,fine)
            for method in ('lts2','plain4','cheb4'):
                op=PolynomialAction(cp,actions,fine,n,4.7e-9,method);r=verify(system,op,bound)
                assert r['accepted'] and r['threshold']==4.,r
                records.append(dict(test='small bonded PZT AP/metric check',backend=backend,method=method,dofs=n,result=r))
        finally:system.close()
    result=dict(checks=records,full_plate_simulations=0,time_propagations=0,pod_operations=0)
    (args.output/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=len(records),full_plate_simulations=0,time_propagations=0)))


if __name__=='__main__':main()
