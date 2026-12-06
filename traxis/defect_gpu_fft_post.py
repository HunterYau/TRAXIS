"""Optional memory-budgeted FP64 GPU scientific reconstruction.

Same linear convolution, gradient, Kaiser-5 FIR, charge convention and output
datasets as defect_shared_fft_post. Full-rate voltages remain unchanged.
All transfers are postprocessing; this never advances a physical time state.
"""
import json,os,time,uuid
from pathlib import Path
import numpy as np
from scipy.fft import next_fast_len


def reconstructed_fields(directory,physical,corrected,amplitudes,caps,driven,interval,*,block_columns=64,budget_bytes=4*2**30):
    import cupy as cp,h5py,psutil
    from cupyx.scipy.signal import resample_poly
    from .defect_scientific_recording import validate_journal
    directory=Path(directory);folder=directory/'phase-0/science';validate_journal(folder/'linear-kernels.h5')
    metadata=json.loads((folder/'probe-metadata.json').read_bytes());H=metadata['H_s'];nodes=len(metadata['host_node_ids'])
    if set(physical)!=set(corrected) or H<=0 or interval<=0 or block_columns<1 or budget_bytes<=0:raise ValueError('Matching source banks and positive recording/budget required')
    dest=directory/'reconstructed-fields.h5';temp=dest.with_name(dest.stem+'.'+uuid.uuid4().hex+'.partial.h5');tick=time.perf_counter();cost={k:0. for k in ('kernel_read_s','kernel_fft_s','inverse_fft_s','filter_s','write_s')}
    start_free=cp.cuda.runtime.memGetInfo()[0];minimum_free=start_free;max_live=0;max_pool=0
    with h5py.File(folder/'linear-kernels.h5','r') as source:
        dataset=source['linear_kernels'];count,width=dataset.shape
        if width!=3*nodes+len(caps) or count<3:raise ValueError('Scientific kernel layout mismatch')
        down=max(1,round(interval/H));times=np.arange(0,count,down)*H;length=next_fast_len(2*count-2,real=True)
        # Plan workspaces and allocator caches are additional to arrays. Cap
        # block scratch to 40% of currently free VRAM and 20% of host headroom.
        available=min(budget_bytes,.4*cp.cuda.runtime.memGetInfo()[0])
        bytes_column=length*128
        columns=min(int(block_columns),int(available/bytes_column),int(.2*psutil.virtual_memory().available/(count*16)))
        if columns<1:raise MemoryError('GPU reconstruction scratch exceeds available headroom')
        spectra={};physical_gpu={};corrected_gpu={}
        for f,s in corrected.items():
            s=np.asarray(s);p=np.asarray(physical[f])
            if s.shape!=(count,) or p.shape!=(count,) or s[0]!=0 or p[0]!=0 or not np.isfinite(s).all() or not np.isfinite(p).all():raise ValueError('Finite zero-start sources on the actual grid required')
            corrected_gpu[f]=cp.asarray(s);physical_gpu[f]=cp.asarray(p);spectra[f]=cp.fft.rfft(corrected_gpu[f][1:],n=length)
        def visual(a):return resample_poly(a,1,down,axis=0)[:len(times)] if down>1 else a
        def sync():cp.cuda.get_current_stream().synchronize()
        with h5py.File(temp,'w') as output:
            output.attrs['complete']=False;output.attrs['source']=metadata.get('fixture','Simulated electrode burst fields, exact discrete convolution before visualization resampling')
            output.attrs['visual_resampling']=f'FP64 polyphase FIR antialias, Kaiser 5, down={down}; quantitative voltage metrics use full rate'
            output.create_dataset('time_s',data=times);output.create_dataset('coordinates_m',data=metadata['coordinates_m'])
            for f in physical:
                group=output.create_group(str(f));chunk=(min(256,len(times)),min(columns,nodes),1)
                for key in ('displacement_m','velocity_m_s'):group.create_dataset(key,shape=(len(times),nodes,3),dtype='f8',chunks=chunk,compression='lzf')
                group.create_dataset('electrode_charge_c',shape=(len(times),len(caps)),dtype='f8',chunks=(min(256,len(times)),1),compression='lzf')
            for lo,hi,axis in [(a*nodes,(a+1)*nodes,a) for a in range(3)]+[(3*nodes,width,3)]:
                for start in range(lo,hi,columns):
                    stop=min(start+columns,hi);t=time.perf_counter();kernel=dataset[:,start:stop];cost['kernel_read_s']+=time.perf_counter()-t
                    if not np.isfinite(kernel).all() or np.any(kernel[0]!=0):raise ValueError('Finite zero-state kernels required')
                    t=time.perf_counter();spectrum=cp.fft.rfft(cp.asarray(kernel),n=length,axis=0);sync();cost['kernel_fft_s']+=time.perf_counter()-t
                    for f in physical:
                        t=time.perf_counter();response=cp.fft.irfft(spectrum*spectra[f][:,None],n=length,axis=0)[:count];sync();cost['inverse_fft_s']+=time.perf_counter()-t;t=time.perf_counter()
                        if axis<3:visible=visual(response);velocity=visual(cp.gradient(response,H,axis=0,edge_order=2))
                        else:
                            charge=cp.zeros_like(response)
                            for local,col in enumerate(range(start,stop)):
                                port=col-3*nodes
                                if port in driven:charge[:,local]=caps[port]*amplitudes[port]*corrected_gpu[f]-response[:,local]
                            visible=visual(charge)
                            for local,col in enumerate(range(start,stop)):
                                port=col-3*nodes
                                if port in driven:visible[:,local]+=visual(caps[port]*amplitudes[port]*(physical_gpu[f]-corrected_gpu[f]))
                        sync();cost['filter_s']+=time.perf_counter()-t;t=time.perf_counter();group=output[str(f)]
                        if axis<3:
                            group['displacement_m'][:,start-lo:stop-lo,axis]=cp.asnumpy(visible)
                            group['velocity_m_s'][:,start-lo:stop-lo,axis]=cp.asnumpy(velocity)
                        else:group['electrode_charge_c'][:,start-lo:stop-lo]=cp.asnumpy(visible)
                        cost['write_s']+=time.perf_counter()-t
                        minimum_free=min(minimum_free,cp.cuda.runtime.memGetInfo()[0]);max_live=max(max_live,cp.get_default_memory_pool().used_bytes());max_pool=max(max_pool,cp.get_default_memory_pool().total_bytes())
            cost.update(total_s=time.perf_counter()-tick,nfft=length,block_columns=columns,estimated_scratch_bytes=bytes_column*columns,device_live_bytes=cp.get_default_memory_pool().used_bytes(),sampled_peak_live_bytes=max_live,sampled_peak_pool_reserved_bytes=max_pool,sampled_added_device_bytes=max(0,start_free-minimum_free),sampling='After each frequency/block; native transient workspace peaks may be higher',kernel_forward_ffts_reused_across_sources=True,GPU_FP64=True)
            output.attrs['time_integration']='Fourth-order polynomial, factorized O(H^6) forcing; direct charge uses actual electrode voltage'
            output.attrs['fourth_direct_charge_corrected']=True;output.attrs['performance_json']=json.dumps(cost);output.attrs['postprocessing_s']=cost['total_s'];output.attrs['complete']=True
    os.replace(temp,dest);return dest
