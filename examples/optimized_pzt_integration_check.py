"""Small bonded GPU integration checks only, never a production plate."""
import argparse,json,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path);p.add_argument('--reference-executor-only',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        libraries=cuda_paths(a.local_cuda_root,a.output)
    import cupy as cp,psutil
    if min(cp.cuda.runtime.memGetInfo()[0],psutil.virtual_memory().available)<2*2**30:raise MemoryError('Small integration test needs 2 GiB headroom')
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.spectral_partial import component
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.convergence_exact import build_system,assembled_upper
    from traxis.convergence_time import run_kernel,reconstruct
    from traxis.convergence_stability import verify
    from traxis.gpu_local_aluminum import fine_partition,HybridReusable
    from traxis.gpu_spectral_solver_optimized import FastReusable
    from traxis.convergence_time import PolynomialAction
    from traxis.gpu_enriched_verlet import sparse_probe_set
    from examples.pzt_local_time_study import excitation
    root=Path(__file__).resolve().parents[1];layout=make_layout(Plate(.16,.08,.001),(16,8,1),2,max_dofs=150000)
    material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'));centers=[(.04,.04),(.12,.04)]
    mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    def geo(center,surface):return DiskGeometry(center,.005,.0005,surface,1)
    data=component(geo(centers[0],'top'),material,rings=1,sectors=8,layers=1)
    masses=[];ports=[];n=3*mesh.n
    for center,surface,kind in ((centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')):
        body=LocalAttachment(data,mesh,geo(center,surface),first_dof=n,electrical=kind);ports.append(body)
        masses.append(ConsistentMass(body,np.tile(mesh.diagonal,3)));n=body.next_dof
    force=np.zeros(n);force[ports[0].indices]=-ports[0].coupling
    probes=sparse_probe_set([(body.indices,body.coupling/body.total_capacitance_f) for body in ports[1:]],n)
    bound=assembled_upper(layout,mesh,data.body_eigenvalue_bound);records=[];references={};H=4.7e-9;steps=256
    for backend in (('reference',) if a.reference_executor_only else ('reference','exact')):
        system=build_system(build_gpu_tensor(layout,Material()),mesh,ports,masses,backend=backend)
        try:
            fine=fine_partition(system,force)
            for method in (('lts2',) if a.reference_executor_only else ('lts2','plain4','cheb4')):
                actions=(FastReusable if backend=='exact' else HybridReusable)(system,fine)
                op=PolynomialAction(cp,actions,fine,n,H,method);screen=verify(system,op,bound)
                folder=a.output/backend/method
                t,k,d,stats=run_kernel(system,force,probes,fine,H,steps,method,folder=folder,identity=backend+'-'+method,
                    checkpoint_seconds=0.,use_graphs=True,max_device_bytes=6*2**30)
                with np.load(folder/'checkpoint.npz',allow_pickle=False) as q:state=q['current'].copy()
                fields={}
                for f in range(50000,300001,50000):
                    source=excitation(f,steps)[0](t).astype(np.float64);fields[f]=reconstruct(k,d,source)
                if backend=='reference':references[method]=(k,state,fields)
                else:
                    rk,ru,rf=references[method]
                    errors=dict(kernel=float(np.linalg.norm(k-rk)/max(np.linalg.norm(rk),1e-300)),
                        state=float(np.linalg.norm(state-ru)/max(np.linalg.norm(ru),1e-300)),
                        frequencies={str(f):float(np.linalg.norm(fields[f]-rf[f])/max(np.linalg.norm(rf[f]),1e-300)) for f in fields})
                    if max(errors['kernel'],errors['state'],*errors['frequencies'].values())>1e-8:raise ArithmeticError(('Combined GPU equivalence',method,errors))
                records.append(dict(backend=backend,method=method,screen=screen,statistics=stats,errors=errors if backend=='exact' else None,
                    operator_configuration=system.screen.get('convergence_exact')))
                (a.output/'integration.json').write_text(json.dumps(dict(cases=records,dofs=n,full_plate_simulations=0,scope='Independently small bonded model, not production geometry'),indent=2)+'\n')
                print(backend,method,'passed',flush=True)
                if a.reference_executor_only:
                    from traxis.gpu_local_aluminum import gpu_lts_simulate as legacy
                    from examples.pzt_broadband import interior_impulse
                    _,old,_=legacy(system,steps,H,probes,force,fine=fine,force=interior_impulse(H),source_sampling='coarse',screen_stability=False,use_graphs=True,max_workspace_mib=1024)
                    error=float(np.linalg.norm(old[1:]-k[:-1])/max(np.linalg.norm(k[:-1]),1e-300))
                    if error>1e-10:raise ArithmeticError(('Original executor mismatch',error))
                    records.append(dict(test='actual_original_lts_executor',relative_error=error))
            if backend=='exact':
                folder=a.output/'resume';identity='resume-equivalence';seen=[]
                def interrupt(**r):
                    seen.append(r['completed_steps'])
                    if r['completed_steps']>=32:raise KeyboardInterrupt('intentional component checkpoint test')
                try:run_kernel(system,force,probes,fine,H,steps,'plain4',folder=folder,identity=identity,progress=interrupt,max_device_bytes=6*2**30)
                except KeyboardInterrupt:pass
                t,k,d,stats=run_kernel(system,force,probes,fine,H,steps,'plain4',folder=folder,identity=identity,max_device_bytes=6*2**30)
                error=float(np.linalg.norm(k-references['plain4'][0])/max(np.linalg.norm(references['plain4'][0]),1e-300))
                if stats['resumed_step']!=32 or error>1e-8:raise ArithmeticError(('Resume failed',stats['resumed_step'],error))
                records.append(dict(test='interrupted/resumed',resumed_step=stats['resumed_step'],kernel_relative_error=error))
        finally:system.close()
    (a.output/'integration.json').write_text(json.dumps(dict(cases=records,dofs=n,scope='Independently small Q2 bonded model, 256 steps; no full plate or shortened production run',full_plate_simulations=0),indent=2)+'\n')

if __name__=='__main__':main()
