"""Opt-in exact GPU LF2 workflow, checkpoints and polyphase reconstruction.

Import/preparation never advances a state. Full-domain execution requires an
explicit execution token; component qualification is separately size guarded.
No cloud, credentials, pod lifecycle or remote-transfer operations exist here.
"""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
from .local_time import polyphase_reconstruct


OBS_CODE=r'''
extern "C" __global__ void observe_ports(const double* c,const double* u,double* v,int* step,int n,int ports){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 for(int p=warp;p<ports;p+=8){double sum=0.;for(int j=lane;j<n;j+=32)sum+=c[p*n+j]*u[j];
 for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);if(lane==0)v[(step[0]+1)*ports+p]=sum;}
 __syncthreads();if(threadIdx.x==0)step[0]++;
}
'''


class ExactPlateExecution:
    def __init__(self,plate,partition,H,fine_source,amplitudes,stability,*,ratio=2,native=True,tile=16,budget_bytes=None,operator=None):
        construction_started=time.perf_counter()
        from .gpu_defect_complete import DeviceSpatialLF2
        from .gpu_defect_lts_runtime import CODE
        if ratio not in (1,2) or not 1<=tile<=64:raise ValueError('Qualified ratios 1/2; tile 1..64')
        if not 0<H<float(stability['safe_lts2_coarse_cutoff_s']):raise ArithmeticError('Step is at/above sufficient stability cutoff; execution blocked')
        if np.iscomplexobj(fine_source) or np.iscomplexobj(amplitudes):raise ValueError('Transient electrode sources must be real; phasor inputs cannot be silently cast')
        source=np.asarray(fine_source,dtype=float);amplitudes=np.asarray(amplitudes,dtype=float)
        if source.ndim!=1 or len(source)<ratio*2+1 or (len(source)-1)%ratio or source[0]!=0 or not np.isfinite(source).all():raise ValueError('Finite zero-start source on complete fine grid required')
        force=plate.drive_force(amplitudes);self.owns_operator=operator is None
        if operator is not None and (operator.plate is not plate or operator.partition is not partition or operator.closed or operator.owner.native!=native or not np.array_equal(operator.physical_force,force)):
            raise ValueError('Reusable GPU operator has different equations, partition, backend or excitation port')
        self.operator=DeviceSpatialLF2(plate,partition,force,native=native,budget_bytes=budget_bytes,ratio=ratio) if operator is None else operator
        if ratio==2 and self.operator.projector is None:raise ValueError('The reused owner was initialized for uniform stepping only')
        self.cp=cp=self.operator.cp;self.plate=plate;self.H=float(H);self.ratio=ratio;self.steps=(len(source)-1)//ratio;self.tile=tile
        self.source=source.copy();self.amplitudes=amplitudes.copy();self.stability=stability;self.native=native
        h=hashlib.sha256()
        for a in (plate.host_mesh.points_m,plate.host_mesh.hexahedra,plate.body_mesh.points_m,plate.body_mesh.hexahedra,
                  *plate.pzt_material.stress_charge,np.array([plate.host_material.young_pa,plate.host_material.poisson,plate.host_material.density_kg_m3,plate.pzt_material.density_kg_m3]),
                  plate.free,partition.fine,np.array([H,ratio,plate.host_tensor.quadrature]),source,amplitudes):h.update(np.ascontiguousarray(a).tobytes())
        h.update(json.dumps(plate.ports,sort_keys=True).encode())
        for name in ('defect_fullplate_runtime.py','gpu_defect_complete.py','defect_complete_solver.py','defect_complete_layout.py','defect_scalable_assembly.py',
                     'defect_plate_unified.py','defect_extruded_optimization.py','defect_mass_orthogonal_lts.py','local_time.py'):
            h.update(Path(__file__).with_name(name).read_bytes())
        self.fingerprint=h.hexdigest();self.counter=cp.zeros(1,dtype=cp.int32)
        if self.steps>np.iinfo(np.int32).max:raise MemoryError('Step counter range exceeded')
        n=plate.n;self.old=cp.zeros((n,1),dtype=cp.float64,order='F');self.u=cp.zeros_like(self.old);self.out=cp.empty_like(self.old)
        self.trace=cp.zeros((self.steps+1,len(plate.maps)));self.obs=cp.asarray((plate.g@sparse_inverse_cap(plate.cap)).T.toarray(),order='C')
        j=np.arange(self.steps)*ratio
        data=source[j,None] if ratio==1 else np.column_stack([source[j],source[np.minimum(j+1,len(source)-1)]+np.where(j>0,source[np.maximum(j-1,0)],0.)])
        self.samples=cp.empty(ratio);self.data=cp.asarray(data)
        self.take=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false')).get_function('take_samples')
        self.observe=cp.RawKernel(OBS_CODE,'observe_ports',options=('--std=c++11','--fmad=false'));self.observe.compile()
        # ElementwiseKernel has no public compile() in the pinned CuPy. Warm
        # only this arithmetic kernel, never a physical time step.
        self.samples.fill(0.);self.operator.subtract(self.operator.drive,self.operator.drive,self.samples,self.operator.work[0])
        self.stream=cp.cuda.Stream(non_blocking=True) if native else cp.cuda.Stream.null
        cp.cuda.Stream.null.synchronize()
        if native:self.operator.bind_stream(self.stream)
        self.graphs={};self.completed=0;self.elapsed_s=0.;self.closed=False
        self.constructor_s=time.perf_counter()-construction_started

    def _one(self):
        cp=self.cp;self.take((1,),(32,),(self.data,self.counter,self.samples,np.int32(self.ratio)))
        self.operator.apply(self.old,self.u,self.out,self.H,self.ratio,self.samples)
        cp.copyto(self.old,self.u);cp.copyto(self.u,self.out)
        self.observe((1,),(256,),(self.obs,self.u,self.trace,self.counter,np.int32(self.plate.n),np.int32(len(self.plate.maps))))

    def run(self,directory,*,execute_full_plate=False,component_only=False,checkpoint_seconds=180.,progress_seconds=5.,max_chunks=None,label=''):
        """Run only on a later explicit user-authorized launch; atomic recovery."""
        if component_only:
            if self.plate.n>1800 or np.ptp(self.plate.host_mesh.points_m[:,:2],axis=0).max()>.0060000001:raise ValueError('Component transient guard')
        elif execute_full_plate is not True:raise PermissionError('Full-plate propagation requires an explicit execution request')
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);cp=self.cp
        state=directory/'checkpoint.npz';result_path=directory/'waveforms.npz';tick=time.perf_counter()
        if state.exists():
            with np.load(state,allow_pickle=False) as z:
                from .defect_run_integrity import checkpoint_data
                saved=checkpoint_data(z,fingerprint=self.fingerprint,n=self.plate.n,steps=self.steps,ports=len(self.plate.maps))
                self.completed=int(saved['completed']);self.elapsed_s=float(saved['elapsed_s']);self.u[:]=cp.asarray(saved['u']);self.old[:]=cp.asarray(saved['old']);self.trace[:]=cp.asarray(saved['trace']);self.counter[:]=self.completed
        cp.cuda.Stream.null.synchronize()
        with self.stream:
            if self.native and self.completed<self.steps:
                for size in sorted({self.tile,self.steps%self.tile}-{0}):
                    self.stream.begin_capture()
                    for _ in range(size):self._one()
                    self.graphs[size]=self.stream.end_capture()
            setup=time.perf_counter()-tick;started=time.perf_counter();last_save=started;last_print=started;chunks=0
            try:
                while self.completed<self.steps:
                    size=min(self.tile,self.steps-self.completed)
                    if size not in self.graphs and self.native:
                        self.stream.begin_capture()
                        for _ in range(size):self._one()
                        self.graphs[size]=self.stream.end_capture()
                    if self.native:self.graphs[size].launch(stream=self.stream)
                    else:
                        for _ in range(size):self._one()
                    self.completed+=size;chunks+=1;now=time.perf_counter()
                    # Bound queued work so elapsed time/percentage describe
                    # GPU progress, rather than merely CPU graph submission.
                    # No per-step CPU copy or host-side sparse calculation.
                    if chunks%8==0 or self.completed==self.steps:self.stream.synchronize();now=time.perf_counter()
                    if now-last_print>=progress_seconds:
                        self.stream.synchronize();elapsed=self.elapsed_s+now-started;rate=(self.completed-int(0))/max(elapsed,1e-300)
                        print(f'{label} LF2({self.ratio}) step {self.completed}/{self.steps} {100*self.completed/self.steps:.2f}% elapsed {elapsed:.1f}s ETA {(self.steps-self.completed)/rate:.1f}s',flush=True);last_print=now
                    if now-last_save>=checkpoint_seconds:self._save(state,self.elapsed_s+now-started);last_save=now
                    if max_chunks is not None and chunks>=max_chunks:break
                self.stream.synchronize();self.elapsed_s+=time.perf_counter()-started;self._save(state,self.elapsed_s)
            except BaseException:
                self.stream.synchronize();self._save(state,self.elapsed_s+time.perf_counter()-started);raise
        complete=self.completed==self.steps;wave=cp.asnumpy(self.trace)
        if not np.isfinite(wave).all():raise ArithmeticError('Nonfinite voltage; checkpoint retained for diagnosis')
        wave[:,self.plate.driven]=self.source[::self.ratio,None]*self.amplitudes[list(self.plate.driven)][None,:]
        report=dict(complete=complete,steps=self.steps,completed_steps=self.completed,H_s=self.H,ratio=self.ratio,elapsed_execution_s=self.elapsed_s,
            preparation_and_capture_s=setup,stability=self.stability,fp64=True,consistent_mass=True,cuda_graphs=self.native,
            fingerprint=self.fingerprint,device_pool_active_bytes=int(cp.get_default_memory_pool().used_bytes()),
            component_only=component_only,full_plate_transient=not component_only,automatic_pod_actions=False,label=label,
            constructor_s=self.constructor_s,maximum_queued_graph_chunks=8)
        if complete:atomic_npz(result_path,waveform_v=wave,time_s=np.arange(len(wave))*self.H,fingerprint=np.array(self.fingerprint))
        report['total_run_call_s']=time.perf_counter()-tick
        (directory/'status.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        return wave,report

    def _save(self,path,elapsed):
        from .defect_run_integrity import checkpoint_data
        self.stream.synchronize();values=dict(u=self.cp.asnumpy(self.u),old=self.cp.asnumpy(self.old),trace=self.cp.asnumpy(self.trace),
            fingerprint=np.array(self.fingerprint),completed=np.array(self.completed),elapsed_s=np.array(elapsed))
        checkpoint_data(values,fingerprint=self.fingerprint,n=self.plate.n,steps=self.steps,ports=len(self.plate.maps))
        atomic_npz(path,**values)

    def close(self):
        if not self.closed:
            self.stream.synchronize();self.graphs.clear()
            if self.owns_operator:self.operator.close()
            elif self.native:self.operator.bind_stream(self.cp.cuda.Stream.null)
            self.closed=True


def sparse_inverse_cap(cap):
    from scipy import sparse
    return sparse.diags(1/cap)


def atomic_npz(path,**arrays):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream:np.savez(stream,**arrays)
    os.replace(temporary,path)


def reconstruct_study(kernels,sources,amplitudes,driven):
    result={}
    for frequency,source in sources.items():
        voltage=polyphase_reconstruct(kernels,source)
        voltage[:,list(driven)]=np.asarray(source)[::len(kernels),None]*np.asarray(amplitudes)[list(driven)][None,:]
        result[frequency]=voltage
    return result
