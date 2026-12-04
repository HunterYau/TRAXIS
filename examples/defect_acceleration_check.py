"""Bounded current-geometry local qualification. Never launches a plate/cloud.

Independent 150x50-mm component, 30-mm recess and 7x0.2-mm NCE51 bodies;
different domain from the 500x500-mm plate. Hard component/memory guards.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,gc,copy,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def component(subdivisions=1,defective=True):
    from traxis.defect_launch_geometry import make_mesh
    from traxis.defect_complete_layout import CompleteDefectivePlate
    from traxis.config import Material
    from traxis.piezoelectric import PiezoMaterial,read_profile
    cfg=json.loads((ROOT/'configs/research/defect-h100-two-mesh.json').read_bytes());cfg=copy.deepcopy(cfg)
    cfg['geometry'].update(dimensions_m=[.15,.05],defect_center_xy_m=[.075,.025]);cfg['ports'][0]['center_xy_m']=[.025,.025];cfg['ports'][1]['center_xy_m']=[.125,.025]
    resolution=dict(cfg['meshes'][0],subdivisions=subdivisions)
    if subdivisions>4:raise MemoryError('Local component <=4 only; fine full layout is not a local benchmark')
    h,b=make_mesh(cfg,resolution)
    if not defective:
        # Use the same atlas and top mesh, restore removed lower recess cells
        # through the original mesh builder with an existing-plane zero recess.
        from traxis.defect_launch_geometry import make_mesh as make
        cfg['geometry']['defect_depth_m']=0.;h,b=make(cfg,resolution)
    if len(h.points_m)>60000:raise MemoryError('Current geometry component host-node guard')
    tick=time.perf_counter();p=CompleteDefectivePlate(h,b,Material(**cfg['host_material']),PiezoMaterial.from_profile(read_profile(ROOT/cfg['material_profile'])),cfg['ports'],host_budget_bytes=3_000_000_000)
    cfg['meshes']=[resolution];cfg['recording'].update(roi_grid=5,line_nodes=9,buffer_steps=256,full_state_interval_s=1e-6,animations=False)
    return p,cfg,time.perf_counter()-tick


def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def bench(cp,stream,fn,repeats=5,applications=32):
    with stream:
        fn();stream.synchronize();stream.begin_capture()
        fn();graph=stream.end_capture()
        values=[]
        for _ in range(repeats):
            start=cp.cuda.Event();end=cp.cuda.Event();start.record(stream)
            for _ in range(applications):graph.launch(stream=stream)
            end.record(stream);end.synchronize();values.append(cp.cuda.get_elapsed_time(start,end)/1000/applications)
    return dict(seconds=float(np.median(values)),samples=values,cuda_graph=True)


def main():
    a=argparse.ArgumentParser(__doc__);a.add_argument('--output',type=Path,required=True);a.add_argument('--subdivisions',type=int,default=1);a.add_argument('--cuda-root',type=Path,required=True);args=a.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.cuda_root,args.output)
    import cupy as cp,psutil
    if cp.cuda.runtime.memGetInfo()[0]<2*2**30 or psutil.virtual_memory().available<3*2**30:raise MemoryError('Insufficient actual local memory for bounded qualification')
    from traxis.gpu_defect_complete import DeviceCompletePlate
    from traxis.defect_accelerated_gpu import AcceleratedPlate,TensorMechanical,SharedCartesianMass,CompactElectrical
    from traxis.defect_polynomial_mass import PolynomialSharedMass
    from traxis.defect_substructured_mass import SubstructuredSharedMass
    p,cfg,assembly=component(args.subdivisions);rng=np.random.default_rng(477);u=rng.normal(size=(p.n,1));force=rng.normal(size=(p.n,1));stream=cp.cuda.Stream(non_blocking=True)
    x=cp.asarray(u,order='F');f=cp.asarray(force,order='F');out=cp.empty_like(x);tmp=cp.empty_like(x)
    reference=DeviceCompletePlate(p);reference.bind_stream(stream)
    with stream:reference.apply(x,out);stream.synchronize();exact=cp.asnumpy(out)
    cpu=p.action(u);errors={'reference_CPU':relative(exact,cpu)};rows={};parts={}
    rows['reference']=bench(cp,stream,lambda:reference.apply(x,out))
    parts['reference_mass']=bench(cp,stream,lambda:reference.mass.apply(f,tmp));parts['reference_stiffness']=bench(cp,stream,lambda:reference.stiffness(x,out))
    k=p.k@u;mass=p.grouped_mass.solve(force)
    for name,factory,call,wanted in (
        ('tensor_mechanical',lambda:TensorMechanical(p),lambda op:op.apply(x,out),k),
        ('shared_mass',lambda:SharedCartesianMass(p),lambda op:op.apply(f,out),mass),
        ('polynomial_mass',lambda:PolynomialSharedMass(p),lambda op:op.apply(f,out),mass),
        ('dense_planar_mass',lambda:SubstructuredSharedMass(p,substructure=False),lambda op:op.apply(f,out),mass),
        ('substructured_mass',lambda:SubstructuredSharedMass(p,target=256),lambda op:op.apply(f,out),mass),
        ('compact_electrical',lambda:CompactElectrical(p),lambda op:(out.fill(0.),op.add(x,out)),p.stiffness(u)-k)):
        tick=time.perf_counter();op=factory();op.bind_stream(stream);initialization=time.perf_counter()-tick
        with stream:call(op);stream.synchronize();actual=cp.asnumpy(out)
        error=relative(actual,wanted);errors[name]=error
        if error>5e-11:raise ArithmeticError((name,error))
        parts[name]=dict(bench(cp,stream,lambda:call(op)),error=error,report=op.report,initialization_s=initialization)
        op.close();del op;gc.collect()
    for name,options in [('compact',dict(compact=True,shared_mass=False,tensor=False)),('shared',dict(compact=False,shared_mass=True,tensor=False)),('tensor',dict(compact=False,shared_mass=False,tensor=True)),('combined',dict(compact=True,shared_mass=True,tensor=True))]:
        tick=time.perf_counter();op=AcceleratedPlate(p,**options);init=time.perf_counter()-tick;op.bind_stream(stream)
        with stream:op.apply(x,out);stream.synchronize();actual=cp.asnumpy(out)
        error=relative(actual,exact);errors[name]=error
        if error>5e-11:raise ArithmeticError((name,error))
        # Changed-input graph replay must not freeze the captured input.
        rows[name]=dict(bench(cp,stream,lambda:op.apply(x,out)),error=error,initialization_s=init,report=op.report,active_pool_bytes=int(cp.get_default_memory_pool().used_bytes()))
        with stream:x*=.73;op.apply(x,out);stream.synchronize();changed=cp.asnumpy(out)
        rows[name]['changed_input_error']=relative(changed,.73*exact);x[:]=cp.asarray(u)
        op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        save(args.output/'operator-check.json',dict(rows=rows,parts=parts,errors=errors,n=p.n,pzt_nodes=len(p.body_mesh.points_m),assembly_s=assembly,scope='Independent 150x50-mm component with current physical body/recess geometry; no plate transients',full_plate_simulations=0,runpod_operations=0))
        print(name,rows[name]['seconds'],'speed',rows['reference']['seconds']/rows[name]['seconds'],'error',error,flush=True)
    reference.close();p.close()


if __name__=='__main__':main()
