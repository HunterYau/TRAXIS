"""Pure mass component GPU checks/benchmarks; no stiffness or time propagation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy.sparse.linalg import splu


def profile_action(op,apply,work):
    import cupy as cp
    events=[];restore=[]
    def wrap(label,fn):
        def action(*args,**kwargs):
            a=cp.cuda.Event();b=cp.cuda.Event();a.record();value=fn(*args,**kwargs);b.record();events.append((label,a,b));return value
        return action
    for target in (getattr(op,'ops',{}),getattr(getattr(op,'xy',None),'ops',{})):
        for name in list(target):
            restore.append((target,name,target[name]));target[name]=wrap(name,target[name])
    for name in ('gather','scatter','divide'):
        if hasattr(op,name):
            restore.append((op,name,getattr(op,name)));setattr(op,name,wrap(name,getattr(op,name)))
    restore.append((op.factor,'solve',op.factor.solve));op.factor.solve=wrap('native_triangular_pair',op.factor.solve)
    try:apply(work);cp.cuda.get_current_stream().synchronize()
    finally:
        for target,name,old in restore:
            if isinstance(target,dict):target[name]=old
            else:setattr(target,name,old)
    return [dict(operation=name,milliseconds=cp.cuda.get_elapsed_time(a,b)) for name,a,b in events]


def run(rings,out,only=None,profile=False,mode_checks=False):
    import cupy as cp
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.spectral_partial import component
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.gpu_local_aluminum import build_system
    from traxis.gpu_local_aluminum_batched import BatchedMass
    from traxis.gpu_condensed_spectral_mass import CondensedBatchedMass
    from traxis.gpu_gll_spectral_mass import GLLBatchedMass
    from traxis.gpu_spectral_mass_remedies import DirectionalMassInverse,WarpCondensedMass
    from traxis.spectral_mass_remedies import family,constrained_matrix
    if min(psutil.virtual_memory().available,cp.cuda.runtime.memGetInfo()[0])<2*2**30:raise MemoryError('Need 2 GiB host/GPU component headroom')
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    layout=make_layout(Plate(.08,.04,.001),(8,4,1),5,max_dofs=100000,max_device_mib=512)
    centers=[(.02,.02),(.06,.02)];mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    def geom(center,surface):return DiskGeometry(center,.005,.0005,surface,1)
    data=component(geom(centers[0],'top'),mat,rings=rings,sectors=64,layers=1);choices,_=family(data)
    host=np.tile(mesh.diagonal,3);attachments=[];masses=[];first=len(host)
    for center,surface,port in [(centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')]:
        a=LocalAttachment(data,mesh,geom(center,surface),first_dof=first,electrical=port)
        attachments.append(a);masses.append(ConsistentMass(a,host,max_factor_mib=1024));first=a.next_dof
    base=build_gpu_tensor(layout,Material());system=build_system(base,mesh,attachments,masses,native=True)
    x=np.random.default_rng(7912).normal(size=first);device=cp.asarray(x);work=cp.empty_like(device);rows=[]
    variant_names=['sequential','batched','condensed_lu','condensed_warp','gll_direct','xy_gll_z_consistent',
        'xy_quarter_consistent_z_consistent','xy_half_consistent_z_consistent','consistent_polynomial']
    if only:variant_names=[name for name in variant_names if name in only]
    try:
        for name in variant_names:
            tick=time.perf_counter();choice=choices['consistent' if name in ('sequential','batched','condensed_lu','condensed_warp','consistent_polynomial') else ('gll' if name=='gll_direct' else name)]
            if name=='sequential':op=None;apply=system.inverse_mass_inplace;factors=system.native_factors
            else:
                if name=='batched':op=BatchedMass(system,[b.factor for b in mesh.mass_blocks]+[m.factor for m in masses])
                elif name=='condensed_lu':op=CondensedBatchedMass(system,mesh,attachments)
                elif name=='condensed_warp':op=WarpCondensedMass(system,mesh,attachments)
                elif name=='gll_direct':op=GLLBatchedMass(system,mesh,attachments)
                else:op=DirectionalMassInverse(system,mesh,attachments,choice,tolerance=1e-13)
                apply=op.apply;factors=[op.factor]
            cpu=x/system.mass_diagonal
            for b in mesh.mass_blocks:
                ids=np.column_stack([b.ids+c*mesh.n for c in range(3)]);cpu[ids]=b.factor.solve(x[ids])
            cpu_factors=[]
            for a in attachments:
                ids=a.indices[a.positions];M=constrained_matrix(a,host,choice)
                factor=splu(M,permc_spec='MMD_AT_PLUS_A');cpu_factors.append(factor);cpu[ids]=factor.solve(x[ids])
            for f in factors:f.bind_stream()
            cp.copyto(work,device);apply(work);cp.cuda.get_current_stream().synchronize()
            err=float(np.linalg.norm(cp.asnumpy(work)-cpu)/np.linalg.norm(cpu))
            if err>5e-12:raise ArithmeticError((name,err))
            mode_rows=[]
            if mode_checks:
                from traxis.lamb_profiles import fundamental_profile
                xyz=mesh.points()
                for frequency in range(50000,300001,50000):
                    for mode in ('S0','A0'):
                        wave=fundamental_profile(frequency,.001,mode,Material());acc=np.zeros(first,dtype=complex)
                        acc[:3*mesh.n]=(-(2*np.pi*frequency)**2*1e-9*wave.fields(xyz[:,2]-.0005)[0]*np.exp(1j*wave.wavenumber_rad_m*xyz[:,0])[None]).ravel()
                        for a in attachments:
                            face=.0005 if a.geometry.surface=='top' else -.0005
                            xx=a.data.mesh.points_m[a.free_nodes,0]+a.geometry.center_xy_m[0]
                            aa=-(2*np.pi*frequency)**2*1e-9*wave.fields(np.array([face]))[0]*np.exp(1j*wave.wavenumber_rad_m*xx)[None]
                            acc[a.indices[a.positions[a.nh:]]]=aa.T
                        force=system.mass_diagonal*acc
                        for b in mesh.mass_blocks:
                            ids=np.column_stack([b.ids+c*mesh.n for c in range(3)]);force[ids]=b.matrix@acc[ids]
                        for a,m in zip(attachments,masses):
                            ids=a.indices[a.positions];force[ids]=m.matrix@acc[ids]
                        expected=force/system.mass_diagonal
                        for b in mesh.mass_blocks:
                            ids=np.column_stack([b.ids+c*mesh.n for c in range(3)]);expected[ids]=b.factor.solve(force[ids].real)+1j*b.factor.solve(force[ids].imag)
                        for a,factor in zip(attachments,cpu_factors):
                            ids=a.indices[a.positions];expected[ids]=factor.solve(force[ids].real)+1j*factor.solve(force[ids].imag)
                        values=[]
                        for part in (force.real,force.imag):cp.copyto(work,cp.asarray(part));apply(work);values.append(cp.asnumpy(work))
                        actual=values[0]+1j*values[1];error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
                        voltages=[]
                        for a in attachments:
                            vc=a.coupling@expected[a.indices]/a.total_capacitance_f;vg=a.coupling@actual[a.indices]/a.total_capacitance_f
                            voltages.append(dict(cpu_real_v_s2=float(vc.real),cpu_imag_v_s2=float(vc.imag),gpu_absolute_error_v_s2=float(abs(vg-vc)),gpu_relative_error=float(abs(vg-vc)/max(abs(vc),1e-300))))
                        if error>5e-12:raise ArithmeticError((name,frequency,mode,error))
                        mode_rows.append(dict(frequency_hz=frequency,mode=mode,inverse_relative_error=error,ports=voltages,
                            qualification='manufactured inertia force M_cons*a_Lamb, not a propagated receiver pulse'))
            stages=profile_action(op,apply,work) if profile and op is not None else []
            stream=cp.cuda.Stream(non_blocking=True)
            for f in factors:f.bind_stream(stream)
            with stream:
                cp.copyto(work,device);apply(work);stream.synchronize();stream.begin_capture()
                # Several actions per graph prevent Python submission gaps
                # dominating sub-millisecond kernel timings.
                try:
                    for _ in range(8):cp.copyto(work,device);apply(work)
                finally:graph=stream.end_capture()
                for _ in range(3):graph.launch(stream=stream)
                times=[]
                for _ in range(3):
                    begin=cp.cuda.Event();end=cp.cuda.Event();begin.record(stream)
                    for _ in range(3):graph.launch(stream=stream)
                    end.record(stream);end.synchronize();times.append(cp.cuda.get_elapsed_time(begin,end)/24)
            graph_error=float(np.linalg.norm(cp.asnumpy(work)-cpu)/np.linalg.norm(cpu))
            if graph_error>5e-12:raise ArithmeticError((name,'graph',graph_error))
            row=dict(rings=rings,variant=name,mass_inverse_ms=float(np.median(times)),samples_ms=times,cpu_relative_error=err,
                graph_relative_error=graph_error,setup_and_check_seconds=time.perf_counter()-tick,
                report={} if op is None else op.report,pool_used_mib=cp.get_default_memory_pool().used_bytes()/2**20)
            row['actions_per_graph']=8
            row['manufactured_modes']=mode_rows
            row['stages']=stages
            rows.append(row);print(rings,name,row['mass_inverse_ms'],err,flush=True)
            if op is not None:op.factor.close()
            del op,apply,graph;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            (out/f'gpu-mass-r{rings}.json').write_text(json.dumps(dict(rows=rows,full_plate_simulations=0),indent=2))
    finally:system.close()
    return rows

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path)
    p.add_argument('--rings',nargs='+',type=int,default=[6,8]);p.add_argument('--only',nargs='+');p.add_argument('--profile',action='store_true');p.add_argument('--mode-checks',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,args.output)
    for rings in args.rings:run(rings,args.output,args.only,args.profile,args.mode_checks);gc.collect()
if __name__=='__main__':main()
