"""Production-sized NUMERIC I/O fixture; no physical solver or plate state."""
import argparse,json,time
from pathlib import Path
import numpy as np


def main():
    import h5py,psutil
    from traxis.defect_scientific_recording import JournalH5
    from traxis.defect_shared_fft_post import reconstructed_fields
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();phase=a.output/'phase-0/science';phase.mkdir(parents=True,exist_ok=True)
    count=58801;nodes=826;width=3*nodes+2;H=350e-6/58800
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('I/O fixture needs 2 GiB headroom')
    note='ARBITRARY NUMERIC I/O FIXTURE, NOT a simulated plate or experimental measurement'
    (phase/'probe-metadata.json').write_text(json.dumps(dict(H_s=H,host_node_ids=list(range(nodes)),coordinates_m=np.zeros((nodes,3)).tolist(),fixture=note)))
    rng=np.random.default_rng(777);writer=JournalH5(phase/'linear-kernels.h5',width);t=time.perf_counter()
    try:
        for start in range(1,count,4096):writer.put(start,rng.normal(size=(min(4096,count-start),width)))
        writer.flush()
    finally:writer.close()
    write=time.perf_counter()-t;tgrid=np.arange(count)*H;physical={f:np.sin(2*np.pi*f*tgrid)*np.exp(-tgrid/10e-6) for f in range(50000,300001,50000)};corrected={f:s*(1+(f*H)**2) for f,s in physical.items()};t=time.perf_counter();path=reconstructed_fields(a.output,physical,corrected,[2.,0.],[1.2e-9]*2,[0],125e-9);reconstruction=time.perf_counter()-t
    with h5py.File(path) as f:profile=json.loads(f.attrs['performance_json'])
    result=dict(scope=note,count=count,nodes=nodes,width=width,uncompressed_kernel_bytes=count*width*8,writing_wall_s=write,writer_s=writer.write_s,writer_wait_s=writer.wait_s,reconstruction_s=reconstruction,profile=profile,total_stored_bytes=sum(p.stat().st_size for p in a.output.rglob('*') if p.is_file()),host_rss_bytes=psutil.Process().memory_info().rss,full_plate_transients=0,component_transients=0,RunPod_operations=0)
    (a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
