"""Two exact mass schedules on small regional support; no wave simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np


def timing(cp,apply,work,x,factors):
    stream=cp.cuda.Stream(non_blocking=True)
    for factor in factors:factor.bind_stream(stream)
    with stream:
        cp.copyto(work,x);apply(work);stream.synchronize();stream.begin_capture()
        try:
            for _ in range(8):cp.copyto(work,x);apply(work)
        finally:graph=stream.end_capture()
        for _ in range(3):graph.launch(stream=stream)
        samples=[]
        for _ in range(3):
            a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream)
            for _ in range(3):graph.launch(stream=stream)
            b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)/24)
    for factor in factors:factor.bind_stream()
    return dict(median_ms=float(np.median(samples)),samples_ms=samples)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path)
    p.add_argument('--rings',nargs='+',type=int,choices=[6,8],default=[6,8])
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        libs=cuda_paths(args.local_cuda_root,out)
    import cupy as cp,psutil
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.spectral_partial import component
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.gpu_spectral_solver_optimized import build_system
    from traxis.gpu_extruded_pzt import warp_mass_view
    from traxis.gpu_ragged_spectral_mass import RaggedCondensedMass
    from traxis.lamb_profiles import fundamental_profile
    from examples.advanced_wave_gpu_check import regional
    from examples.component_gpu_operators import benchmark
    root=Path(__file__).resolve().parents[1];material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    records=[]
    for rings in args.rings:
        if min(psutil.virtual_memory().available,cp.cuda.runtime.memGetInfo()[0])<2*2**30:raise MemoryError('Need 2 GiB component headroom')
        layout=make_layout(Plate(.08,.04,.001),(8,4,1),5,max_dofs=100000,max_device_mib=512)
        centers=[(.02,.02),(.06,.02)];mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
        geometry=lambda center,surface:DiskGeometry(center,.005,.0005,surface,1)
        data=component(geometry(centers[0],'top'),material,rings=rings,sectors=64,layers=1)
        attachments=[];masses=[];host=np.tile(mesh.diagonal,3);first=len(host)
        for center,surface,port in [(centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')]:
            a=LocalAttachment(data,mesh,geometry(center,surface),first_dof=first,electrical=port)
            attachments.append(a);masses.append(ConsistentMass(a,host,max_factor_mib=1024));first=a.next_dof
        system=build_system(build_gpu_tensor(layout,Material()),mesh,attachments,masses,native=True,condensed_mass=True)
        x=np.random.default_rng(911).normal(size=first);cpu=x/system.mass_diagonal
        for block in mesh.mass_blocks:
            ids=np.column_stack([block.ids+c*mesh.n for c in range(3)]);cpu[ids]=block.factor.solve(x[ids])
        for a,m in zip(attachments,masses):
            ids=a.indices[a.positions];cpu[ids]=m.factor.solve(x[ids])
        device=cp.asarray(x);work=cp.empty_like(device)
        for label in ('warp_padded','ragged'):
            start=time.perf_counter();op=warp_mass_view(system.condensed_mass) if label=='warp_padded' else RaggedCondensedMass(system,mesh,attachments)
            setup=time.perf_counter()-start;factors=[op.factor] if label=='warp_padded' else op.factors
            cp.copyto(work,device);op.apply(work);error=np.linalg.norm(cp.asnumpy(work)-cpu)/np.linalg.norm(cpu)
            measured=timing(cp,op.apply,work,device,factors);graph_error=np.linalg.norm(cp.asnumpy(work)-cpu)/np.linalg.norm(cpu)
            if max(error,graph_error)>1e-11:raise ArithmeticError(('mass equivalence',label,error,graph_error))
            fields=[];xyz=mesh.points()
            for f in range(50000,300001,50000):
                for mode in ('S0','A0'):
                    wave=fundamental_profile(f,.001,mode,Material());acc=np.zeros(first,complex)
                    acc[:3*mesh.n]=(-(2*np.pi*f)**2*1e-9*wave.fields(xyz[:,2]-.0005)[0]*np.exp(1j*wave.wavenumber_rad_m*xyz[:,0])[None]).ravel()
                    for a in attachments:
                        face=.0005 if a.geometry.surface=='top' else -.0005;xx=a.data.mesh.points_m[a.free_nodes,0]+a.geometry.center_xy_m[0]
                        acc[a.indices[a.positions[a.nh:]]]=(-(2*np.pi*f)**2*1e-9*wave.fields(np.array([face]))[0]*np.exp(1j*wave.wavenumber_rad_m*xx)[None]).T
                    force=system.mass_diagonal*acc
                    for block in mesh.mass_blocks:
                        ids=np.column_stack([block.ids+c*mesh.n for c in range(3)]);force[ids]=block.matrix@acc[ids]
                    for a,m in zip(attachments,masses):
                        ids=a.indices[a.positions];force[ids]=m.matrix@acc[ids]
                    parts=[]
                    for part in (force.real,force.imag):cp.copyto(work,cp.asarray(part));op.apply(work);parts.append(cp.asnumpy(work))
                    got=parts[0]+1j*parts[1];err=np.linalg.norm(got-acc)/np.linalg.norm(acc);port_errors=[]
                    for a in attachments:
                        va=a.coupling@acc[a.indices]/a.total_capacitance_f;vb=a.coupling@got[a.indices]/a.total_capacitance_f
                        port_errors.append(float(abs(va-vb)/max(abs(va),1e-300)))
                    fields.append(dict(frequency_hz=f,mode=mode,acceleration_relative_error=float(err),port_curvature_relative_errors=port_errors))
            record=dict(rings=rings,variant=label,timing=measured,cpu_relative_error=float(error),graph_relative_error=float(graph_error),
                setup_seconds=setup,report=op.report,fields=fields,
                qualification='Manufactured inertia M*a on bounded regional support; voltage curvature, not propagated voltage')
            records.append(record);print('mass',rings,label,measured['median_ms'],float(error),flush=True)
            (out/'gpu-mass.json').write_text(json.dumps(dict(cases=records,full_plate_simulations=0),indent=2))
            if label=='ragged':op.close()
            del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        system.close();del system,data,attachments,masses,device,work;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    regional(root,out,cp,material,benchmark,warp_mass_view)


if __name__=='__main__':main()
