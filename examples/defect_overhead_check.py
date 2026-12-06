"""Sequential small assembly and numerical-I/O benchmarks; no propagation."""
import argparse,copy,gc,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def assembly(output,levels=(1,2,3)):
    from traxis.defect_setup_reuse import build
    from traxis.defect_launch_geometry import build as original
    from traxis.defect_capacitance_mass import from_plate
    cfg=json.loads((ROOT/'configs/research/defect-h100-regional-two-mesh.json').read_bytes());cfg=copy.deepcopy(cfg)
    cfg['geometry'].update(dimensions_m=[.15,.05],defect_center_xy_m=[.075,.025]);cfg['ports'][0]['center_xy_m']=[.025,.025];cfg['ports'][1]['center_xy_m']=[.125,.025]
    rows=[]
    for n in levels:
        mesh=dict(cfg['meshes'][0],subdivisions=n);t=time.perf_counter();ref=original(cfg,mesh);baseline=time.perf_counter()-t
        if ref.n>100000:raise MemoryError('Small component only')
        row=dict(subdivisions=n,mechanical_dofs=ref.n,original_build_s=baseline,full_plate=False)
        for mode in ('cold','warm'):
            t=time.perf_counter();p=build(cfg,mesh,cache_directory=output/f'setup-{n}');elapsed=time.perf_counter()-t
            rng=np.random.default_rng(77);u=rng.normal(size=(ref.n,2));b=rng.normal(size=(len(ref.columns[0]),2))
            errors=dict(stiffness_matrix=float(np.linalg.norm((p.k-ref.k).data)/np.linalg.norm(ref.k.data)),mass_matrix=float(np.linalg.norm((p.m-ref.m).data)/np.linalg.norm(ref.m.data)),capacitance=rel(p.cap,ref.cap),electrical_g=float(np.linalg.norm((p.g-ref.g).data)/np.linalg.norm(ref.g.data)),mass_inverse=rel(p.mass[0].solve(b),ref.mass[0].solve(b)),all_axes_mass=rel(p.grouped_mass.solve(u),ref.grouped_mass.solve(u)),electromechanical_stiffness=rel(p.stiffness(u),ref.stiffness(u)),voltage=rel(p.voltage(u[:,0],np.array([2.,0.])),ref.voltage(u[:,0],np.array([2.,0.]))))
            if max(errors.values())>2e-12:raise ArithmeticError(errors)
            row[mode]=dict(build_s=elapsed,speedup=baseline/elapsed,errors=errors,mass_factory=p.report['exact_initial_mass_reuse'],cache=p.setup_cache.report)
            t=time.perf_counter();cap=from_plate(p,cfg,mesh);row[mode]['capacitance_setup_s']=time.perf_counter()-t
            t=time.perf_counter();warm=from_plate(p,cfg,mesh);row[mode]['repeat_capacitance_setup_s']=time.perf_counter()-t
            row[mode]['cached_lift_error']=max(rel(a.T,b.T) for a,b in zip(cap.parts,warm.parts));row[mode]['cached_port_error']=rel(cap.H,warm.H)
            p.close();del p,cap,warm;gc.collect()
        ref.close();del ref;gc.collect();rows.append(row);print(json.dumps(row),flush=True)
    return rows


def numerical_io(output,count=8193,nodes=33):
    import h5py
    from traxis.defect_accelerated_time import reconstructed_fields as original
    from traxis.defect_shared_fft_post import reconstructed_fields as optimized
    directory=output/f'io-{count}-{nodes}';phase=directory/'phase-0/science';phase.mkdir(parents=True,exist_ok=True)
    H=350e-6/58800;freqs=range(50000,300001,50000);t=np.arange(count)*H
    # Deliberately numerical test data, not claimed as ultrasonic measurements
    # or a component/plate prediction. Tests convolution of arbitrary inputs.
    rng=np.random.default_rng(11);data=rng.normal(size=(count,3*nodes+2));data[0]=0
    with h5py.File(phase/'linear-kernels.h5','w') as f:f.create_dataset('linear_kernels',data=data,chunks=(min(256,count),min(32,data.shape[1])))
    (phase/'probe-metadata.json').write_text(json.dumps(dict(H_s=H,host_node_ids=list(range(nodes)),coordinates_m=np.zeros((nodes,3)).tolist(),fixture='Arbitrary numeric I/O fixture; not a physical result')))
    del data;physical={f:np.sin(2*np.pi*f*t)*np.exp(-t/10e-6) for f in freqs};corrected={f:s*(1+(f*H)**2) for f,s in physical.items()};args=(directory,physical,corrected,np.array([2.,0.]),np.array([1.2e-9,1.2e-9]),[0],125e-9)
    start=time.perf_counter();old=original(*args);old_time=time.perf_counter()-start;old.rename(directory/'reference-fields.h5')
    start=time.perf_counter();new=optimized(*args);new_time=time.perf_counter()-start;errors={}
    with h5py.File(directory/'reference-fields.h5') as a,h5py.File(new) as b:
        np.testing.assert_array_equal(a['time_s'][:],b['time_s'][:]);np.testing.assert_array_equal(a['coordinates_m'][:],b['coordinates_m'][:])
        for f in physical:
            for field in ('displacement_m','velocity_m_s','electrode_charge_c'):
                x=a[str(f)][field][:];y=b[str(f)][field][:];errors[f'{f}/{field}']=rel(y,x)
        cost=json.loads(b.attrs['performance_json'])
    if max(errors.values())>2e-12:raise ArithmeticError(errors)
    return dict(fixture='Arbitrary numerical I/O, NOT a simulation',count=count,nodes=nodes,source_frequencies_hz=list(freqs),original_s=old_time,optimized_s=new_time,speedup=old_time/new_time,errors=errors,profile=cost,original_bytes=(directory/'reference-fields.h5').stat().st_size,optimized_bytes=new.stat().st_size)


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--io',action='store_true');ap.add_argument('--assembly',action='store_true');ap.add_argument('--count',type=int,default=8193);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import psutil
    if psutil.virtual_memory().available<1.5*2**30:raise MemoryError('Insufficient local headroom')
    result=dict(full_plate_transients=0,RunPod_operations=0,available_memory_bytes=psutil.virtual_memory().available)
    if a.assembly:result['assembly']=assembly(a.output)
    if a.io:result['io']=numerical_io(a.output,a.count)
    info=psutil.Process().memory_info();result['peak_rss_bytes']=getattr(info,'peak_wset',info.rss);result['peak_rss_scope']='Windows process peak working set; current RSS on platforms lacking that field'
    (a.output/('io-benchmark.json' if a.io else 'assembly-benchmark.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
