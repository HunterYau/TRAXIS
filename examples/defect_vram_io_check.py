"""Arbitrary numeric scientific-I/O fixture; NEVER simulated plate results."""
import argparse,json,time
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--count',type=int,default=8193);ap.add_argument('--nodes',type=int,default=33);ap.add_argument('--columns',type=int,default=64);ap.add_argument('--fft-library-dir',type=Path);ap.add_argument('--reuse-from',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    if a.fft_library_dir is not None:
        import ctypes,os,sys
        if sys.platform!='win32':raise ValueError('DLL directory is Windows-only; use installed CUDA libraries on Linux')
        fft_directory=os.add_dll_directory(str(a.fft_library_dir.resolve()))
        fft_dll=ctypes.WinDLL(str((a.fft_library_dir/'cufft64_11.dll').resolve()))
    import cupy as cp,h5py,psutil
    from traxis.defect_scientific_recording import JournalH5
    from traxis.defect_shared_fft_post import reconstructed_fields as cpu
    from traxis.defect_gpu_fft_post import reconstructed_fields as gpu
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Numeric I/O headroom')
    H=350e-6/58800;phase=a.output/'phase-0/science';phase.mkdir(parents=True,exist_ok=True);width=3*a.nodes+2
    (phase/'probe-metadata.json').write_text(json.dumps(dict(H_s=H,host_node_ids=list(range(a.nodes)),coordinates_m=np.zeros((a.nodes,3)).tolist(),fixture=__doc__)))
    if a.reuse_from:
        import os
        old_record=json.loads((a.reuse_from/'qualification.json').read_bytes())
        if old_record['count']!=a.count or old_record['nodes']!=a.nodes:raise ValueError('Numeric fixture dimensions differ')
        source_phase=a.reuse_from/'phase-0/science'
        for original in source_phase.rglob('*'):
            target=phase/original.relative_to(source_phase)
            if original.is_file() and not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);os.link(original,target)
    else:
        rng=np.random.default_rng(123);writer=JournalH5(phase/'linear-kernels.h5',width)
        try:
            for start in range(1,a.count,4096):writer.put(start,rng.normal(size=(min(4096,a.count-start),width)))
            writer.flush()
        finally:writer.close()
    t=np.arange(a.count)*H;physical={f:np.sin(2*np.pi*f*t)*np.exp(-t/10e-6) for f in range(50000,300001,50000)};corrected={f:s*(1+(f*H)**2) for f,s in physical.items()};args=(a.output,physical,corrected,[2.,0.],[1.2e-9]*2,[0],125e-9)
    if a.reuse_from:old_time=old_record['cpu_s'];cpu_path=a.reuse_from/'cpu-fields.h5'
    else:
        tick=time.perf_counter();p=cpu(*args);old_time=time.perf_counter()-tick;cpu_path=a.output/'cpu-fields.h5';p.rename(cpu_path)
    tick=time.perf_counter();p=gpu(*args,block_columns=a.columns);new_time=time.perf_counter()-tick;errors={}
    with h5py.File(cpu_path) as old,h5py.File(p) as new:
        np.testing.assert_array_equal(old['time_s'][:],new['time_s'][:]);np.testing.assert_array_equal(old['coordinates_m'][:],new['coordinates_m'][:])
        for f in physical:
            for key in ('displacement_m','velocity_m_s','electrode_charge_c'):
                x=old[str(f)][key][:];y=new[str(f)][key][:];errors[f'{f}/{key}']=float(np.linalg.norm(y-x)/max(np.linalg.norm(x),1e-300))
        profile=json.loads(new.attrs['performance_json'])
    result=dict(scope=__doc__,count=a.count,nodes=a.nodes,cpu_s=old_time,cpu_timing_reused=bool(a.reuse_from),gpu_s=new_time,speedup=old_time/new_time,errors=errors,profile=profile,host_rss_bytes=psutil.Process().memory_info().rss,full_plate_steps=0,RunPod_operations=0)
    (a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
    if max(errors.values())>2e-11:raise ArithmeticError('GPU postprocessing differs from scientific CPU reference')

if __name__=='__main__':main()
