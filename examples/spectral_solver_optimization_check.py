"""Small regional bonded operators only; never a full-plate benchmark."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--local-cuda-root',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--rings',type=int,default=1)
    parser.add_argument('--sectors',type=int,default=8);parser.add_argument('--include-gll',action='store_true')
    parser.add_argument('--mass-factor-budget-mib',type=int,default=1024)
    parser.add_argument('--variants',nargs='+',choices=['reference','batched_mass','mapped_host','grouped_electrical','condensed_mass','gll_mass'])
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,args.output)
    import cupy as cp,psutil
    from traxis.config import Plate,Material
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.spectral_partial import component
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.gpu_enriched_verlet import sparse_probe_set
    from traxis import gpu_local_aluminum as reference
    from traxis import gpu_spectral_solver_optimized as optimized
    root=Path(__file__).resolve().parents[1]
    if psutil.virtual_memory().available<1.5*2**30 or cp.cuda.runtime.memGetInfo()[0]<1.5*2**30:
        raise MemoryError('Need 1.5 GiB free host/GPU headroom for regional component checks')
    material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    layout=make_layout(Plate(.08,.04,.001),(8,4,1),5,max_dofs=100000,max_device_mib=512)
    centers=[(.02,.02),(.06,.02)];mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    def geometry(center,surface):return DiskGeometry(center,.005,.0005,surface,1)
    data=component(geometry(centers[0],'top'),material,rings=args.rings,sectors=args.sectors,layers=1)
    attachments=[];masses=[];first=3*mesh.n
    for center,surface,port in [(centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')]:
        a=LocalAttachment(data,mesh,geometry(center,surface),first_dof=first,electrical=port)
        m=ConsistentMass(a,np.tile(mesh.diagonal,3),max_factor_mib=args.mass_factor_budget_mib)
        attachments.append(a);masses.append(m);first=a.next_dof
    n=first;expected=None;records=[];errors={};rng=np.random.default_rng(19);x=cp.asarray(rng.normal(size=n))
    spectral_fields=[]
    from traxis.lamb_profiles import fundamental_profile
    for frequency in range(50000,300001,50000):
        for mode in ('S0','A0'):
            profile=fundamental_profile(frequency,.001,mode,Material());xyz=mesh.points()
            field=np.zeros(n,dtype=complex)
            field[:3*mesh.n]=(profile.fields(xyz[:,2]-.0005)[0]*np.exp(1j*profile.wavenumber_rad_m*xyz[:,0])[None]*1e-9).ravel()
            for body in attachments:
                face=.0005 if body.geometry.surface=='top' else -.0005
                xy=body.data.mesh.points_m[body.free_nodes,0]+body.geometry.center_xy_m[0]
                v=1e-9*profile.fields(np.array([face]))[0]*np.exp(1j*profile.wavenumber_rad_m*xy)[None]
                field[body.indices[body.positions[body.nh:]]]=v.T
            spectral_fields.append((frequency,mode,field))
    spectral_reference=[];spectral_rows=[]
    variants=[('reference',False,False,False),('batched_mass',False,False,True),
        ('mapped_host',True,False,True),('grouped_electrical',True,True,True)]
    variants.append(('condensed_mass',True,True,False))
    if args.include_gll:variants.append(('gll_mass',True,True,False))
    if args.variants:
        variants=[v for v in variants if v[0] in args.variants]
        if not variants or variants[0][0]!='reference':raise ValueError('Always include reference for independent checks')
    for label,mapped,grouped,batched in variants:
        tick=time.perf_counter();base=build_gpu_tensor(layout,Material())
        system=(reference.build_system(base,mesh,attachments,masses,native=True) if label=='reference' else
            optimized.build_system(base,mesh,attachments,masses,native=True,mapped_host=mapped,group_electrical=grouped,
                batched_mass=batched,condensed_mass=label=='condensed_mass',gll_mass=label=='gll_mass'))
        load=np.zeros(n);load[attachments[0].indices]=-attachments[0].coupling
        fine=reference.fine_partition(system,load)
        actions=(reference.HybridReusable if label=='reference' else optimized.FastReusable)(system,fine)
        a=cp.empty_like(x);b=cp.empty_like(x);projected=cp.where(cp.asarray(fine),x,0.)
        actions.full_into(x,a);actions.local_into(projected,b);cp.cuda.get_current_stream().synchronize()
        actual=(cp.asnumpy(a),cp.asnumpy(b))
        if expected is None:expected=actual
        elif label!='gll_mass':
            for name,y,z in zip(('full','local'),actual,expected):
                errors[label+'/'+name]=float(np.linalg.norm(y-z)/np.linalg.norm(z))
                if errors[label+'/'+name]>2e-11:raise ArithmeticError(errors)
        # Compare the approximate GPU inverse to its OWN explicitly constrained
        # CPU mass. A GLL-vs-consistent random inverse discrepancy is not a
        # waveform accuracy score; harmonic studies supply that evidence.
        y=cp.asnumpy(x);cpu_inverse=y.copy()/system.mass_diagonal
        for block in mesh.mass_blocks:
            ids=np.column_stack([block.ids+c*mesh.n for c in range(3)])
            cpu_inverse[ids]=block.factor.solve(y[ids])
        if label=='gll_mass':
            from traxis.spectral_mass_research import constrained_gll_mass
            mass_checks=[constrained_gll_mass(a,np.tile(mesh.diagonal,3),material.density_kg_m3) for a in attachments]
        else:mass_checks=masses
        for body,m in zip(attachments,mass_checks):
            ids=body.indices[body.positions];cpu_inverse[ids]=m.factor.solve(y[ids])
        actual_inverse=x.copy();system.inverse_mass_inplace(actual_inverse)
        errors[label+'/mass_cpu']=float(np.linalg.norm(cp.asnumpy(actual_inverse)-cpu_inverse)/np.linalg.norm(cpu_inverse))
        if errors[label+'/mass_cpu']>2e-11:raise ArithmeticError(errors)
        energy=float(np.sum(y*y*system.mass_diagonal))
        for block in mesh.mass_blocks:
            ids=np.column_stack([block.ids+c*mesh.n for c in range(3)]);v=y[ids]
            energy+=float(np.sum(v*(block.matrix@v)-system.mass_diagonal[ids]*v*v))
        for body,m in zip(attachments,mass_checks):
            ids=body.indices[body.positions];v=y[ids]
            energy+=float(np.sum(v*(m.matrix@v)-system.mass_diagonal[ids]*v*v))
        errors[label+'/kinetic_quadratic']=abs(float(system.mass_quadratic(x).get())-energy)/abs(energy)
        if errors[label+'/kinetic_quadratic']>2e-11:raise ArithmeticError(errors)
        diagnostic=(reference.HybridActions if label=='reference' else optimized.FastActions)(system,fine)
        errors[label+'/integrator_mass_quadratic']=abs(float(cp.sum(x*diagnostic.mass_action(x)).get())-energy)/abs(energy)
        if errors[label+'/integrator_mass_quadratic']>2e-11:raise ArithmeticError(errors)
        # Six-frequency S0/A0 manufactured Lamb fields exercise each real/imag
        # stiffness/electrical action. These are parity tests, not propagating
        # wave or full-system response predictions.
        for index,(frequency,mode,field) in enumerate(spectral_fields):
            parts=[]
            for part in (field.real,field.imag):
                inp=cp.asarray(part);out=cp.empty_like(inp);system.stiffness.storage._launch(inp,out,1.,0.)
                parts.append(cp.asnumpy(out))
            value=parts[0]+1j*parts[1]
            if label=='reference':spectral_reference.append(value)
            er=float(np.linalg.norm(value-spectral_reference[index])/max(np.linalg.norm(spectral_reference[index]),1e-300))
            spectral_rows.append(dict(variant=label,frequency_hz=frequency,mode=mode,stiffness_relative_error=er,
                port_voltages=[dict(real_v=float((body.coupling@field[body.indices]/body.total_capacitance_f).real),
                    imag_v=float((body.coupling@field[body.indices]/body.total_capacitance_f).imag)) for body in attachments]))
            if er>2e-11:raise ArithmeticError(spectral_rows[-1])
        # Independent random operator actions; no time propagation in this benchmark.
        stream=cp.cuda.Stream(non_blocking=True)
        for f in system.native_factors:f.bind_stream(stream)
        with stream:
            actions.full_into(x,a);actions.local_into(projected,b);stream.synchronize()
            stream.begin_capture()
            try:actions.full_into(x,a);actions.local_into(projected,b)
            finally:graph=stream.end_capture()
            for _ in range(3):graph.launch(stream=stream)
            timings=[]
            for _ in range(3):
                start=cp.cuda.Event();end=cp.cuda.Event();start.record(stream)
                for _ in range(8):graph.launch(stream=stream)
                end.record(stream);end.synchronize();timings.append(cp.cuda.get_elapsed_time(start,end)/8)
        graph_actual=(cp.asnumpy(a),cp.asnumpy(b))
        for name,v,w in zip(('full','local'),graph_actual,actual):
            errors[label+'/graph_'+name]=float(np.linalg.norm(v-w)/np.linalg.norm(w))
            if errors[label+'/graph_'+name]>2e-11:raise ArithmeticError(errors)
        # Separate mass action timing, GPU events and fixed buffers, including
        # input reset; never time data downloads or lazy analysis/compilation.
        mass_input=x.copy()
        for f in system.native_factors:f.bind_stream()
        start=cp.cuda.Event();end=cp.cuda.Event();start.record()
        for _ in range(12):cp.copyto(mass_input,x);system.inverse_mass_inplace(mass_input)
        end.record();end.synchronize();mass_ms=cp.cuda.get_elapsed_time(start,end)/12
        probes=sparse_probe_set([(body.indices,body.coupling/body.total_capacitance_f) for body in attachments],n)
        # A sixteen-step SMALL regional coupled check, with a collocated readout
        # so parity is not based on a still-zero distant receiver signal.
        if label=='reference':common_H=min(1e-10,.01*system.stable_dt_s)
        H=common_H
        if H>.05*system.stable_dt_s:raise ArithmeticError('Choose one smaller common component timestep')
        sim=reference.gpu_lts_simulate if label=='reference' else optimized.gpu_lts_simulate
        times,trace,stats=sim(system,16,H,probes,load,fine=fine,force=lambda t:np.sin(2*np.pi*150000*t),
            source_sampling='coarse',screen_stability=False,use_graphs=True,energy_stride=16)
        if label=='reference':trace_reference=trace
        else:
            errors[label+'/trace']=float(np.linalg.norm(trace-trace_reference)/max(np.linalg.norm(trace_reference),1e-300))
            if label!='gll_mass' and errors[label+'/trace']>2e-10:raise ArithmeticError(errors)
        records.append(dict(variant=label,action_pair_ms=float(np.median(timings)),all_pair_samples_ms=timings,
            setup_and_check_seconds=time.perf_counter()-tick,regional_dofs=n,pzt_nodes=data.n,body_mesh=[args.rings,args.sectors,1],
            trace_norm=float(np.linalg.norm(trace)),mass_inverse_ms=mass_ms,gpu_pool_bytes=cp.get_default_memory_pool().used_bytes(),
            trace_relative_error=errors.get(label+'/trace',0.),trace_coarse_dt_s=H,trace_time_span_s=float(times[-1]),
            trace_accuracy_scope='16-step common-timestep startup, not a complete arrival waveform',
            factor_report=system.screen.get('gll_mass',system.screen.get('condensed_mass',system.screen.get('batched_mass',{})))))
        print(json.dumps(records[-1]),flush=True);system.close();del system,actions,diagnostic,graph,base
        cp.get_default_memory_pool().free_all_blocks()
    for record in records:record['cumulative_speedup']=records[0]['action_pair_ms']/record['action_pair_ms']
    result=dict(passed=True,pass_scope='Equivalent operator/energy/capture checks; approximate response acceptance is separate',
        gll_accuracy_accepted=all(r['trace_relative_error']<=.01 for r in records if r['variant']=='gll_mass') if args.include_gll else None,
        full_system_validated=False,errors=errors,spectral_parity=spectral_rows,measurements=records,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        full_plate_simulations=0,scope='80x40 mm regional bonded component, not 1 m plate or a shortened full-plate benchmark')
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(passed=True,worst_check=max(v for k,v in errors.items() if not k.startswith('gll_mass/trace')),result=str(args.output/'result.json'))))
if __name__=='__main__':main()
