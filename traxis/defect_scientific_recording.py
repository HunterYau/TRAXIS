"""Buffered genuine linear-observable kernels and actual-state snapshots.

No fitted signals, physics changes, lossy precision conversion, or cloud calls.
Frequency-specific probe fields use exact discrete broadband reconstruction.
Full-state snapshots are impulse-kernel fields, NOT six reconstructed bursts.
"""
import json,time,queue,threading,hashlib,os
from pathlib import Path
import numpy as np
from scipy import sparse
from .defect_fullplate_runtime import ExactPlateExecution,atomic_npz


class BufferedH5:
    def __init__(self,path,width,completed=0,capacity=2):
        import h5py
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.width=width
        self.queue=queue.Queue(capacity);self.error=None;self.wait_s=0.;self.write_s=0.;self.closed=False
        with h5py.File(path,'a') as f:
            if 'linear_kernels' not in f:f.create_dataset('linear_kernels',shape=(1,width),maxshape=(None,width),dtype='f8',chunks=(1024,min(width,32)),compression='lzf',shuffle=True,fletcher32=True)
            d=f['linear_kernels']
            if d.shape[0]<completed+1:raise ValueError('Recording is shorter than checkpoint; cannot silently resume')
            d.resize(completed+1,axis=0)
        self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
    def _write(self):
        import h5py
        while True:
            item=self.queue.get()
            try:
                if item is None:return
                if self.error is not None:continue
                start,a=item;tick=time.perf_counter()
                with h5py.File(self.path,'a') as f:
                    d=f['linear_kernels'];d.resize(max(d.shape[0],start+len(a)),axis=0);d[start:start+len(a)]=a;f.flush()
                self.write_s+=time.perf_counter()-tick
            except BaseException as exc:self.error=exc
            finally:self.queue.task_done()
    def check(self):
        if self.error is not None:raise RuntimeError('Scientific recorder failed; simulation must not continue without required data') from self.error
    def put(self,start,array):
        if self.closed:raise RuntimeError('Scientific recorder is closed')
        if not np.isfinite(array).all():raise ArithmeticError('Nonfinite recorded physical observables')
        self.check();tick=time.perf_counter();self.queue.put((start,np.array(array,copy=True)));self.wait_s+=time.perf_counter()-tick;self.check()
    def flush(self):self.queue.join();self.check()
    def close(self):
        if self.closed:return
        try:self.flush()
        finally:
            self.queue.put(None);self.queue.join();self.thread.join();self.closed=True
        self.check()


class JournalH5(BufferedH5):
    """Atomic immutable HDF5 blocks + portable virtual dataset read view.

    An interrupted block/index publication cannot damage earlier blocks.
    Resume clips the index to the solver checkpoint; old bytes are retained.
    """
    def __init__(self,path,width,completed=0,capacity=2):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.width=width
        self.blocks=self.path.parent/'linear-kernel-blocks';self.blocks.mkdir(exist_ok=True);self.index=self.blocks/'index.json'
        self.queue=queue.Queue(capacity);self.error=None;self.wait_s=0.;self.write_s=0.;self.entries=[];self.length=1;self.closed=False
        if self.index.exists():
            previous=json.loads(self.index.read_bytes())
            if previous['width']!=width:raise ValueError('Journal observation width changed')
            for entry in previous['entries']:
                if entry['start']>=completed+1:break
                entry=dict(entry,count=min(entry['count'],completed+1-entry['start']))
                if entry['start']!=self.length or not (self.path.parent/entry['file']).is_file():raise ValueError('Recording journal gap or missing committed block')
                self.entries.append(entry);self.length+=entry['count']
        if self.length!=completed+1:raise ValueError('Journal shorter than solver checkpoint')
        self._index();self._publish();self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
    def _index(self):
        temporary=self.index.with_suffix('.json.tmp');temporary.write_text(json.dumps(dict(width=self.width,length=self.length,entries=self.entries),indent=2)+'\n');os.replace(temporary,self.index)
    def _write(self):
        import h5py
        while True:
            item=self.queue.get()
            try:
                if item is None:return
                if self.error is not None:continue
                start,a=item
                if start!=self.length:raise ValueError('Noncontiguous recording journal')
                tick=time.perf_counter();file=self.blocks/f'{start:09d}-{time.time_ns()}.h5';temporary=file.with_suffix('.h5.tmp')
                with h5py.File(temporary,'w') as f:f.create_dataset('data',data=a,dtype='f8',chunks=(min(len(a),1024),min(self.width,32)),compression='lzf',shuffle=True,fletcher32=True)
                os.replace(temporary,file)
                self.entries.append(dict(start=start,count=len(a),stored_count=len(a),file=file.relative_to(self.path.parent).as_posix()))
                self.length+=len(a);self._index();self.write_s+=time.perf_counter()-tick
            except BaseException as exc:self.error=exc
            finally:self.queue.task_done()
    def _publish(self):
        import h5py
        layout=h5py.VirtualLayout(shape=(self.length,self.width),dtype='f8')
        for e in self.entries:
            source=h5py.VirtualSource(e['file'],'data',shape=(e['stored_count'],self.width))
            layout[e['start']:e['start']+e['count'],:]=source[:e['count'],:]
        temp=self.path.with_suffix('.h5.tmp')
        with h5py.File(temp,'w',libver='latest') as f:
            f.create_virtual_dataset('linear_kernels',layout,fillvalue=0.)
            f.attrs['archive_contract']='Keep linear-kernel-blocks beside this portable relative-path virtual dataset'
        os.replace(temp,self.path)
    def flush(self):self.queue.join();self.check();self._publish()


def validate_journal(path):
    """Missing VDS sources must fail, never silently turn into zero fields."""
    import h5py
    path=Path(path);root=path.parent.resolve();index=root/'linear-kernel-blocks/index.json'
    with h5py.File(path,'r') as f:
        dataset=f['linear_kernels'];shape=dataset.shape
        if len(shape)!=2 or dataset.dtype!=np.float64:raise ValueError('Scientific journal must be a two-dimensional FP64 dataset')
        if not dataset.is_virtual and 'archive_contract' not in f.attrs:return shape  # Retained monolithic reference.
        views=dataset.virtual_sources() if dataset.is_virtual else []
        mappings=[(os.fsdecode(v.file_name),os.fsdecode(v.dset_name),v.vspace.get_select_bounds(),v.src_space.get_select_bounds(),v.vspace.get_select_npoints(),v.src_space.get_select_npoints()) for v in views]
    if not index.exists():raise ValueError('Virtual recording is missing its block index')
    data=json.loads(index.read_bytes());expected=1
    if len(mappings)!=len(data['entries']):raise ValueError('Recording view has different source blocks than its index')
    for entry,mapping in zip(data['entries'],mappings):
        file=(root/entry['file']).resolve()
        if not file.is_relative_to(root) or not file.is_file() or entry['start']!=expected:raise ValueError('Missing/out-of-order physical recording block')
        if any(type(entry[k]) is not int or entry[k]<1 for k in ('start','count','stored_count')) or entry['count']>entry['stored_count']:raise ValueError('Invalid recording block extent')
        source,dataset_name,view_bounds,source_bounds,view_count,source_count=mapping
        begin=entry['start'];count=entry['count'];width=data['width']
        if (root/source).resolve()!=file or dataset_name.lstrip('/')!='data' or view_bounds!=((begin,0),(begin+count-1,width-1)) or source_bounds!=((0,0),(count-1,width-1)) or view_count!=count*width or source_count!=count*width:
            raise ValueError('Recording read view does not match its committed block index')
        with h5py.File(file) as f:
            if f['data'].shape!=(entry['stored_count'],data['width']) or f['data'].dtype!=np.float64:raise ValueError('Recording block shape/FP64 precision mismatch')
        expected+=entry['count']
    if shape!=(expected,data['width']) or expected!=data['length']:raise ValueError('Recording read view/index differ; recover from checkpoint first')
    return shape


def probe_plan(plate,config):
    from scipy.spatial import cKDTree
    xyz=plate.host_mesh.points_m;zmax=xyz[:,2].max();top=np.flatnonzero(abs(xyz[:,2]-zmax)<1e-13)
    g=config['geometry'];c=np.asarray(g['defect_center_xy_m']);span=config['recording']['roi_halfwidth_m'];count=config['recording']['roi_grid']
    axes=[np.linspace(v-span,v+span,count) for v in c];target=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2)
    ids=np.unique(top[cKDTree(xyz[top,:2]).query(target)[1]])
    # Values are sampled at ACTUAL nodes. Nearest-node choice is disclosed;
    # coordinates, not nominal grid targets, are used for plotting and export.
    sources=np.array([p['center_xy_m'] for p in config['ports']]);line=np.c_[np.linspace(sources[:,0].min(),sources[:,0].max(),config['recording']['line_nodes']),np.full(config['recording']['line_nodes'],sources[0,1])]
    ids=np.unique(np.r_[ids,top[cKDTree(xyz[top,:2]).query(line)[1]]])
    rows=np.concatenate([ids+a*len(xyz) for a in range(3)])
    nodal=sparse.coo_matrix((np.ones(len(rows)),(np.arange(len(rows)),rows)),shape=(len(rows),plate.n)).tocsr()
    R=sparse.vstack([nodal,plate.g.T],format='csr')
    metadata=dict(host_node_ids=ids.tolist(),coordinates_m=xyz[ids].tolist(),displacement_columns=[0,len(rows)],
        charge_coupling_columns=[len(rows),R.shape[0]],units=['m']*len(rows)+['C']*len(plate.maps),
        nearest_actual_node_selection=True,spatial_interpolation=False,layout='component-major displacement, then g.T*u at every electrode',
        strain_stress='Recovered from saved actual Q2 full-state snapshots; not invented from a surface displacement map')
    optional=config['recording'].get('modal_histories',{})
    if optional.get('enabled',False):
        from .modal_recording import append_modal_observations
        return append_modal_observations(plate,R,metadata,optional)
    return R,metadata


WRITE_CODE=r'''
extern "C" __global__ void store_probe(const double* y,double* b,const int* step,int width,int block){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<width){int i=(step[0]-1)%block;b[(long long)i*width+j]=y[j];}}
'''


class ScientificExecution(ExactPlateExecution):
    """Observation-only subclass. Every physical update is inherited unchanged."""
    def __init__(self,*args,recording,record_directory,**kwargs):
        construction_started=time.perf_counter()
        super().__init__(*args,**kwargs)
        from .gpu_defect_cms_research import _CouponDevice
        self.directory=Path(record_directory);self.directory.mkdir(parents=True,exist_ok=True);self.record_config=recording
        R,self.probe_metadata=probe_plan(self.plate,recording);self.width=R.shape[0];self.block=recording['recording']['buffer_steps']
        self.fingerprint=hashlib.sha256((self.fingerprint+json.dumps(recording,sort_keys=True)).encode()+Path(__file__).read_bytes()).hexdigest()
        identity=self.directory/'recording-identity.json'
        if identity.exists() and json.loads(identity.read_bytes())['fingerprint']!=self.fingerprint:raise ValueError('Recording settings changed; choose a new run folder')
        identity.write_text(json.dumps(dict(fingerprint=self.fingerprint))+'\n')
        atomic_npz(self.directory/'state-layout.npz',free_indices=self.plate.free,physical_dofs=np.array(self.plate.physical_dofs))
        if self.block%self.tile:raise ValueError('Recording buffer must align with graph tile')
        self.observer=_CouponDevice();self.observer.setup(self.plate.n,[R],self.native)
        if self.native:self.observer.bind_stream(self.stream)
        self.value=self.cp.empty((self.width,1),dtype=self.cp.float64,order='F');self.record_buffer=self.cp.empty((self.block,self.width),dtype=self.cp.float64)
        self.store=self.cp.RawKernel(WRITE_CODE,'store_probe',options=('--std=c++11','--fmad=false'));self.store.compile()
        self.writer=None;self.flushed=0;self.copy_s=0.;self.snapshot_s=0.;self.snapshot_ids=[]
        self.snapshot_stride=max(1,int(round(recording['recording']['full_state_interval_s']/self.H)))
        (self.directory/'probe-metadata.json').write_text(json.dumps(dict(self.probe_metadata,H_s=self.H,precision='FP64',source='Discrete unit-electrode phase kernel',
            snapshot_interval_s=self.snapshot_stride*self.H,snapshot_fields_are_not_frequency_reconstructed=True),indent=2)+'\n')
        self.scientific_constructor_s=time.perf_counter()-construction_started;self.capture_s=0.
    def _one(self):
        super()._one();self.observer.multiply(0,self.u,self.value)
        self.store(((self.width+255)//256,),(256,),(self.value,self.record_buffer,self.counter,np.int32(self.width),np.int32(self.block)))
    def _flush(self,completed):
        if completed<=self.flushed:return
        if completed-self.flushed>self.block:raise ArithmeticError('Recorder buffer overrun; no silent data loss')
        self.stream.synchronize();tick=time.perf_counter();start=self.flushed%self.block;count=completed-self.flushed
        if start+count>self.block:raise ArithmeticError('Unflushed buffer crossed its boundary')
        values=self.cp.asnumpy(self.record_buffer[start:start+count]);self.copy_s+=time.perf_counter()-tick
        self.writer.put(self.flushed+1,values);self.flushed=completed
    def _save(self,path,elapsed):
        if getattr(self,'snapshot_callback',None) is not None:self.snapshot_callback.flush()
        # SIGINT/SIGTERM can land between graph submission and the CPU step
        # counter update. Synchronize and use the actual DEVICE step count.
        self.stream.synchronize();self.completed=int(self.cp.asnumpy(self.counter)[0])
        self._flush(self.completed);self.writer.flush();super()._save(path,elapsed)
    def run(self,directory,**kwargs):
        # Observation/checkpoint loop only. _one() delegates the physical
        # update to the existing ExactPlateExecution, without algebra edits.
        if kwargs.get('component_only'):
            if self.plate.n>20000 or np.ptp(self.plate.host_mesh.points_m[:,:2],axis=0).max()>.0060000001:raise ValueError('Small component only')
        elif kwargs.get('execute_full_plate') is not True:raise PermissionError('Explicit manual full-plate execution required')
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);state=directory/'checkpoint.npz';completed=0;cp=self.cp
        if state.exists():
            with np.load(state,allow_pickle=False) as z:
                from .defect_run_integrity import checkpoint_data
                saved=checkpoint_data(z,fingerprint=self.fingerprint,n=self.plate.n,steps=self.steps,ports=len(self.plate.maps))
                completed=self.completed=int(saved['completed']);self.elapsed_s=float(saved['elapsed_s'])
                self.u[:]=cp.asarray(saved['u']);self.old[:]=cp.asarray(saved['old']);self.trace[:]=cp.asarray(saved['trace']);self.counter[:]=completed
        self.flushed=completed;self.writer=JournalH5(self.directory/'linear-kernels.h5',self.width,completed)
        max_chunks=kwargs.get('max_chunks');chunks=0;begin=time.perf_counter();last_save=last_print=begin
        checkpoint_seconds=kwargs.get('checkpoint_seconds',180.);label=kwargs.get('label','');sizes=set()
        initial_elapsed=self.elapsed_s
        try:
            cp.cuda.Stream.null.synchronize()
            with self.stream:
                while self.completed<self.steps:
                    completed=self.completed;next_snapshot=(completed//self.snapshot_stride+1)*self.snapshot_stride
                    end=min(self.steps,(completed//self.block+1)*self.block,next_snapshot);size=min(self.tile,end-completed)
                    if self.native:
                        if size not in self.graphs:
                            capture_started=time.perf_counter()
                            self.stream.begin_capture()
                            for _ in range(size):self._one()
                            self.graphs[size]=self.stream.end_capture()
                            self.capture_s+=time.perf_counter()-capture_started
                        self.graphs[size].launch(stream=self.stream)
                    else:
                        for _ in range(size):self._one()
                    self.completed+=size;chunks+=1;completed=self.completed
                    if chunks%8==0 or completed==end:self.stream.synchronize()
                    if completed%self.block==0 or completed==end:self._flush(completed)
                    if completed%self.snapshot_stride==0 or completed==self.steps:
                        tick=time.perf_counter()
                        if getattr(self,'snapshot_callback',None) is not None:
                            self.snapshot_callback(self.directory/f'state-{completed:09d}.npz',self.u,self.old,time_s=np.array(completed*self.H),H_s=np.array(self.H),source_phase_fingerprint=np.array(self.fingerprint))
                        else:
                            self.stream.synchronize()
                            atomic_npz(self.directory/f'state-{completed:09d}.npz',u_m=cp.asnumpy(self.u)[:,0],previous_u_m=cp.asnumpy(self.old)[:,0],
                                time_s=np.array(completed*self.H),H_s=np.array(self.H),source_phase_fingerprint=np.array(self.fingerprint))
                        self.snapshot_s+=time.perf_counter()-tick
                    now=time.perf_counter();elapsed=initial_elapsed+now-begin
                    if now-last_print>=5 or completed==self.steps:
                        self.stream.synchronize();rate=completed/max(elapsed,1e-30)
                        print(f'{label} {completed}/{self.steps} {100*completed/self.steps:.2f}% stopwatch {elapsed:.1f}s ETA {(self.steps-completed)/rate:.1f}s',flush=True);last_print=now
                    if now-last_save>=checkpoint_seconds:self._save(state,elapsed);last_save=now
                    if max_chunks is not None and chunks>=max_chunks:break
                self.stream.synchronize();self.elapsed_s=initial_elapsed+time.perf_counter()-begin;self._save(state,self.elapsed_s)
            wave=cp.asnumpy(self.trace)
            if not np.isfinite(wave).all():raise ArithmeticError('Nonfinite voltage')
            wave[:,self.plate.driven]=self.source[::self.ratio,None]*self.amplitudes[list(self.plate.driven)][None,:]
            execution=dict(complete=self.completed==self.steps,steps=self.steps,completed_steps=self.completed,elapsed_execution_s=self.elapsed_s,
                H_s=self.H,ratio=self.ratio,fingerprint=self.fingerprint,full_plate_transient=not kwargs.get('component_only',False),
                automatic_pod_actions=False,device_pool_active_bytes=int(cp.get_default_memory_pool().used_bytes()),
                device_preparation_s=self.scientific_constructor_s,graph_capture_s=self.capture_s,
                execution_wall_time_includes_recording_and_capture=True)
            if execution['complete']:atomic_npz(directory/'waveforms.npz',waveform_v=wave,time_s=np.arange(len(wave))*self.H,fingerprint=np.array(self.fingerprint))
            (directory/'status.json').write_text(json.dumps(execution,indent=2)+'\n')
            report=dict(complete=self.completed==self.steps,recorded_samples=self.flushed+1,recorded_width=self.width,
                H_s=self.H,copy_s=self.copy_s,writer_s=self.writer.write_s,writer_backpressure_s=self.writer.wait_s,
                snapshot_s=self.snapshot_s,run_including_recording_s=time.perf_counter()-begin,
                precision='FP64',source='Discrete electrode impulse response, not an experiment',
                frequency_fields='Exact linear probe convolution only; full-state snapshots remain phase-kernel fields',
                snapshot_velocity='(u-current_previous)/H at half-step timestamp',unsupported_modal_separation=False)
            (self.directory/'recording-status.json').write_text(json.dumps(report,indent=2)+'\n')
            return wave,execution
        except BaseException:
            if cp.cuda.runtime.streamIsCapturing(self.stream.ptr):self.stream.end_capture()
            self.stream.synchronize();self._save(state,initial_elapsed+time.perf_counter()-begin);raise
        finally:self.writer.close();self.writer=None
    def close(self):
        try:
            if getattr(self,'snapshot_callback',None) is not None:self.snapshot_callback.close()
        finally:
            if hasattr(self,'observer'):self.observer.close()
            super().close()
