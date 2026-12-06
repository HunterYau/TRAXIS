"""Exact uniform-grid reconstruction with shared kernel FFTs and block I/O.

Scientific transforms, FP64, source correction, timestamps, antialias filter,
and all fields match the retained column-wise postprocessor. No PDE solves.
"""
import json,os,time,uuid
from pathlib import Path
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len
from scipy.signal import resample_poly


def reconstructed_fields(directory,physical,corrected,amplitudes,caps,driven,interval,*,block_columns=32):
    import h5py,psutil
    from .defect_scientific_recording import validate_journal
    directory=Path(directory);folder=directory/'phase-0/science';validate_journal(folder/'linear-kernels.h5')
    metadata=json.loads((folder/'probe-metadata.json').read_bytes());H=metadata['H_s'];nodes=len(metadata['host_node_ids'])
    if set(physical)!=set(corrected) or H<=0 or interval<=0:raise ValueError('Matching physical and corrected sources, positive sampling')
    dest=directory/'reconstructed-fields.h5';temp=dest.with_name(dest.stem+'.'+uuid.uuid4().hex+'.partial.h5');tick=time.perf_counter();cost=dict(kernel_read_s=0.,kernel_fft_s=0.,inverse_fft_s=0.,filter_s=0.,write_s=0.)
    with h5py.File(folder/'linear-kernels.h5','r') as source:
        dataset=source['linear_kernels'];count,width=dataset.shape
        if width!=3*nodes+len(caps) or count<3:raise ValueError('Uniform-grid scientific probe layout mismatch')
        down=max(1,round(interval/H));times=np.arange(0,count,down)*H;length=next_fast_len(2*count-2,real=True)
        # Conservative scratch forecast includes FFTs, derivatives and FIRs.
        columns=min(int(block_columns),32,int(.2*psutil.virtual_memory().available/(length*96)))
        if columns<1:raise MemoryError('No bounded FP64 reconstruction scratch available')
        spectra={}
        for f,s in corrected.items():
            s=np.asarray(s);p=np.asarray(physical[f])
            if s.shape!=(count,) or p.shape!=(count,) or s[0]!=0 or p[0]!=0 or not np.isfinite(s).all() or not np.isfinite(p).all():raise ValueError('Finite zero-start source on the actual uniform grid required')
            spectra[f]=rfft(s[1:],n=length)
        def visual(a):return resample_poly(a,1,down,axis=0)[:len(times)] if down>1 else a
        with h5py.File(temp,'w') as output:
            output.attrs['complete']=False
            output.attrs['source']=metadata.get('fixture','Simulated electrode burst fields, exact discrete convolution before visualization resampling')
            output.attrs['visual_resampling']=f'FP64 polyphase FIR antialias, Kaiser 5, down={down}; quantitative voltage metrics use full rate'
            output.create_dataset('time_s',data=times);output.create_dataset('coordinates_m',data=metadata['coordinates_m'])
            for f in physical:
                group=output.create_group(str(f));chunk=(min(256,len(times)),min(columns,nodes),1)
                group.create_dataset('displacement_m',shape=(len(times),nodes,3),dtype='f8',chunks=chunk,compression='lzf')
                group.create_dataset('velocity_m_s',shape=(len(times),nodes,3),dtype='f8',chunks=chunk,compression='lzf')
                group.create_dataset('electrode_charge_c',shape=(len(times),len(caps)),dtype='f8',chunks=(min(256,len(times)),1),compression='lzf')
            # Split at component boundaries; each write covers contiguous nodes
            # in one component instead of revisiting HDF5 auto-chunks per node.
            sections=[(a*nodes,(a+1)*nodes,a) for a in range(3)]+[(3*nodes,width,3)]
            for lo,hi,axis in sections:
                for start in range(lo,hi,columns):
                    stop=min(start+columns,hi);t=time.perf_counter();kernel=dataset[:,start:stop];cost['kernel_read_s']+=time.perf_counter()-t
                    if not np.isfinite(kernel).all() or np.any(kernel[0]!=0):raise ValueError('Finite zero-state kernels required')
                    t=time.perf_counter();spectrum=rfft(kernel,n=length,axis=0);cost['kernel_fft_s']+=time.perf_counter()-t
                    for f in physical:
                        t=time.perf_counter();response=irfft(spectrum*spectra[f][:,None],n=length,axis=0)[:count];cost['inverse_fft_s']+=time.perf_counter()-t
                        t=time.perf_counter()
                        if axis<3:
                            visible=visual(response);velocity=visual(np.gradient(response,H,axis=0,edge_order=2))
                        else:
                            # Preserve reference's two separate FIR applications
                            # and fourth-order direct-electrode correction.
                            charge=np.zeros_like(response)
                            for local,col in enumerate(range(start,stop)):
                                port=col-3*nodes
                                if port in driven:charge[:,local]=caps[port]*amplitudes[port]*corrected[f]-response[:,local]
                            visible=visual(charge)
                            for local,col in enumerate(range(start,stop)):
                                port=col-3*nodes
                                if port in driven:visible[:,local]+=visual(caps[port]*amplitudes[port]*(physical[f]-corrected[f]))
                        cost['filter_s']+=time.perf_counter()-t;t=time.perf_counter();group=output[str(f)]
                        if axis<3:
                            group['displacement_m'][:,start-lo:stop-lo,axis]=visible
                            group['velocity_m_s'][:,start-lo:stop-lo,axis]=velocity
                        else:group['electrode_charge_c'][:,start-lo:stop-lo]=visible
                        cost['write_s']+=time.perf_counter()-t
            output.attrs['time_integration']='Fourth-order polynomial, factorized O(H^6) forcing; direct charge uses actual electrode voltage'
            output.attrs['fourth_direct_charge_corrected']=True
            cost.update(total_s=time.perf_counter()-tick,nfft=length,block_columns=columns,estimated_scratch_bytes=length*96*columns,kernel_forward_ffts_reused_across_sources=True)
            output.attrs['performance_json']=json.dumps(cost);output.attrs['postprocessing_s']=cost['total_s'];output.attrs['complete']=True
    os.replace(temp,dest)
    return dest
