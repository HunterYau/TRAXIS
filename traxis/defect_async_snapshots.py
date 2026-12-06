"""Bounded pinned asynchronous state snapshots; no physical updates.

Producer stream copies into an owned device slot, copy stream waits on its
event, and the CPU writer waits for D2H completion before atomic publication.
Slots remain owned until the file is committed. Checkpoints drain the queue.
"""
import queue,threading,time
import numpy as np
from .defect_fullplate_runtime import atomic_npz


class PinnedSnapshots:
    def __init__(self,stream,n,slots=2):
        import cupy as cp,psutil
        size=n*8*2*slots
        if slots<1 or size>min(.15*cp.cuda.runtime.memGetInfo()[0],.15*psutil.virtual_memory().available):raise MemoryError('Pinned snapshot pool exceeds memory headroom')
        self.cp=cp;self.stream=stream;self.copy=cp.cuda.Stream(non_blocking=True);self.device_id=cp.cuda.Device().id;self.slots=[];self.free=queue.Queue(slots);self.jobs=queue.Queue(slots);self.error=None;self.closed=False
        self.report=dict(slots=slots,device_bytes=size,pinned_host_bytes=size,submitted=0,completed=0,wait_s=0.,writer_s=0.,source='FP64 actual simulation state; no downsampling')
        for j in range(slots):
            device=[cp.empty((n,1),dtype=cp.float64,order='F') for _ in range(2)];memory=[cp.cuda.alloc_pinned_memory(n*8) for _ in range(2)];host=[np.frombuffer(a,np.float64,count=n).reshape(n,1,order='F') for a in memory]
            self.slots.append(dict(device=device,memory=memory,host=host,ready=cp.cuda.Event(),done=cp.cuda.Event()));self.free.put(j)
        self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
    def _write(self):
        self.cp.cuda.Device(self.device_id).use()
        while True:
            job=self.jobs.get()
            try:
                if job is None:return
                slot,path,metadata=job;s=self.slots[slot];s['done'].synchronize()
                if self.error is None:
                    t=time.perf_counter();atomic_npz(path,u_m=s['host'][0][:,0],previous_u_m=s['host'][1][:,0],**metadata);self.report['writer_s']+=time.perf_counter()-t;self.report['completed']+=1
            except BaseException as e:self.error=e
            finally:
                if job is not None:self.free.put(job[0])
                self.jobs.task_done()
    def __call__(self,path,u,old,**metadata):
        if self.closed:raise RuntimeError('Snapshot pool closed')
        if self.error:raise RuntimeError('Snapshot writer failed') from self.error
        t=time.perf_counter();slot=self.free.get();self.report['wait_s']+=time.perf_counter()-t;s=self.slots[slot]
        with self.stream:
            self.cp.copyto(s['device'][0],u);self.cp.copyto(s['device'][1],old);s['ready'].record(self.stream)
        with self.copy:
            self.copy.wait_event(s['ready'])
            for device,host in zip(s['device'],s['host']):device.get(out=host,stream=self.copy,blocking=False)
            s['done'].record(self.copy)
        self.jobs.put((slot,path,metadata));self.report['submitted']+=1
    def flush(self):
        self.jobs.join()
        if self.error:raise RuntimeError('Snapshot writer failed; pending checkpoint not committed') from self.error
    def close(self):
        if self.closed:return
        try:self.flush()
        finally:self.jobs.put(None);self.jobs.join();self.thread.join();self.copy.synchronize();self.closed=True
