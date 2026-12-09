"""Scientific postprocessing of saved data only. Never constructs a solver."""
import base64,json,struct,time
from pathlib import Path
import numpy as np
from scipy.signal import hilbert,resample_poly,stft

VTK_ORDER=np.array([(0,0,0),(2,0,0),(2,2,0),(0,2,0),(0,0,2),(2,0,2),(2,2,2),(0,2,2),
 (1,0,0),(2,1,0),(1,2,0),(0,1,0),(1,0,2),(2,1,2),(1,2,2),(0,1,2),(0,0,1),(2,0,1),(2,2,1),(0,2,1),
 (0,1,1),(2,1,1),(1,0,1),(1,2,1),(1,1,0),(1,1,2),(1,1,1)])
VTK_ORDER=np.ravel_multi_index(VTK_ORDER.T,(3,3,3))


def vtu(path,points,cells,point_data=None,cell_data=None):
    """VTK triquadratic hex27, explicit VTK ordering, FP64 inline binary."""
    import xml.sax.saxutils as escape
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def array(f,name,a):
        a=np.asarray(a);typ='Int64' if a.dtype.kind in 'iu' else 'Float64';a=np.ascontiguousarray(a,dtype='<i8' if typ=='Int64' else '<f8')
        components=a.shape[1] if a.ndim==2 else 1;raw=a.tobytes()
        f.write(f'<DataArray type="{typ}" Name="{escape.escape(name)}" NumberOfComponents="{components}" format="binary">')
        f.write(base64.b64encode(struct.pack('<Q',len(raw))+raw).decode());f.write('</DataArray>\n')
    with path.open('w',encoding='utf-8') as f:
        f.write(f'<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64"><UnstructuredGrid><Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(cells)}"><Points>')
        array(f,'Points',points);f.write('</Points><Cells>');array(f,'connectivity',cells[:,VTK_ORDER].reshape(-1));array(f,'offsets',np.arange(1,len(cells)+1)*27);array(f,'types',np.full(len(cells),29))
        f.write('</Cells><PointData>')
        for k,a in (point_data or {}).items():array(f,k,a)
        f.write('</PointData><CellData>')
        for k,a in (cell_data or {}).items():array(f,k,a)
        f.write('</CellData></Piece></UnstructuredGrid></VTKFile>')


def host_fields(points,cells,displacement,previous,H,material,batch=512):
    """Actual Q2 derivatives at cell centers, engineering Voigt convention."""
    from .recess_hex import lagrange_values
    from .config import Material
    from .defect_component_optimized import isotropic_tensor
    n,d=lagrange_values(2,np.array([0.]));grad=np.stack([np.einsum('ai,bj,ck->abcijk',d,n,n),np.einsum('ai,bj,ck->abcijk',n,d,n),np.einsum('ai,bj,ck->abcijk',n,n,d)],axis=3).reshape(3,27)
    C=isotropic_tensor(Material(**material));strain=np.empty((len(cells),6));stress=np.empty_like(strain);quality=np.empty(len(cells));kinetic=np.empty(len(cells))
    for start in range(0,len(cells),batch):
        ids=cells[start:start+batch];J=np.einsum('ai,eij->eaj',grad,points[ids]);derivative=np.linalg.inv(J)@grad
        du=np.einsum('eia,eji->eaj',displacement[ids],derivative)
        eps=np.stack([du[:,0,0],du[:,1,1],du[:,2,2],du[:,1,2]+du[:,2,1],du[:,0,2]+du[:,2,0],du[:,0,1]+du[:,1,0]],axis=1)
        strain[start:start+len(ids)]=eps;stress[start:start+len(ids)]=eps@C.T
        quality[start:start+len(ids)]=np.linalg.det(J)/np.prod(np.linalg.norm(J,axis=2),axis=1)
        # At Q2 center the shape selects the center node. Half-step velocity.
        velocity=(displacement[ids[:,13]]-previous[ids[:,13]])/H
        kinetic[start:start+len(ids)]=.5*material['density_kg_m3']*np.sum(velocity**2,axis=1)
    return dict(strain=strain,stress_pa=stress,elastic_energy_density_j_m3=.5*np.sum(strain*stress,axis=1),
        half_step_kinetic_density_j_m3=kinetic,center_scaled_jacobian=quality)


def reconstruct_probes(directory,sources,ratio,amplitudes,caps,driven,interval_s):
    """Column-streamed exact discrete polyphase convolution, then VISUAL filtering."""
    import h5py
    from .local_time import polyphase_reconstruct
    from .defect_scientific_recording import validate_journal
    directory=Path(directory);folders=[directory/f'phase-{p}'/'science' for p in range(ratio)]
    metadata=json.loads((folders[0]/'probe-metadata.json').read_bytes());H=metadata['H_s'];nodes=len(metadata['host_node_ids'])
    for p in folders:validate_journal(p/'linear-kernels.h5')
    files=[h5py.File(p/'linear-kernels.h5','r') for p in folders]
    dest=directory/'reconstructed-fields.h5';tick=time.perf_counter()
    try:
        count,width=files[0]['linear_kernels'].shape;down=max(1,round(interval_s/H));times=np.arange(0,count,down)*H
        with h5py.File(dest,'w') as output:
            output.attrs['source']='Simulated electrode burst fields, exact discrete convolution before visualization resampling'
            output.attrs['visual_resampling']=f'FP64 polyphase FIR antialias, Kaiser 5, down={down}; quantitative voltage metrics use full rate'
            output.create_dataset('time_s',data=times);output.create_dataset('coordinates_m',data=metadata['coordinates_m'])
            additional=metadata.get('modal_histories')
            if additional:output.attrs['modal_histories_metadata_json']=json.dumps(additional)
            for f in sources:
                group=output.create_group(str(f));group.create_dataset('displacement_m',shape=(len(times),nodes,3),dtype='f8',compression='lzf')
                group.create_dataset('velocity_m_s',shape=(len(times),nodes,3),dtype='f8',compression='lzf')
                group.create_dataset('electrode_charge_c',shape=(len(times),len(caps)),dtype='f8',compression='lzf')
                if additional:
                    group.create_dataset('additional_linear_observables',shape=(len(times),additional['additional_column_range'][1]-additional['additional_column_range'][0]),dtype='f8',compression='lzf')
            for start in range(0,width,32):
                stop=min(start+32,width);kernels=np.stack([f['linear_kernels'][:,start:stop] for f in files])
                for f,source in sources.items():
                    response=polyphase_reconstruct(kernels,source);visible=resample_poly(response,1,down,axis=0)[:len(times)] if down>1 else response
                    for local,column in enumerate(range(start,stop)):
                        if column<3*nodes:
                            axis,node=divmod(column,nodes);output[str(f)]['displacement_m'][:,node,axis]=visible[:,local]
                            velocity=np.gradient(response[:,local],H,edge_order=2)
                            output[str(f)]['velocity_m_s'][:,node,axis]=resample_poly(velocity,1,down)[:len(times)] if down>1 else velocity
                        elif column<metadata['charge_coupling_columns'][1]:
                            port=column-3*nodes
                            q=caps[port]*amplitudes[port]*source[::ratio]-response[:,local] if port in driven else np.zeros(count)
                            output[str(f)]['electrode_charge_c'][:,port]=resample_poly(q,1,down)[:len(times)] if down>1 else q
                        elif additional:
                            output[str(f)]['additional_linear_observables'][:,column-additional['additional_column_range'][0]]=visible[:,local]
                        else:raise ValueError('Undocumented scientific observation column')
            output.attrs['postprocessing_s']=time.perf_counter()-tick
            output.attrs['complete']=True
    finally:
        for f in files:f.close()
    return dest


def figures(run,config,*,frequencies=None,include_charge=True):
    """Actual saved voltages and node fields, never synthetic full-plate output."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import h5py
    run=Path(run);dest=run/'figures';dest.mkdir(exist_ok=True);meshes=config['meshes'];summary=[]
    for f in (config['frequencies_hz'] if frequencies is None else frequencies):
        fig,axs=plt.subplots(3,2,figsize=(12,10),layout='constrained');signals=[]
        for mesh in meshes:
            with np.load(run/'runs'/mesh['id']/f'{f//1000}khz'/'waveforms.npz') as z:t=z['time_s'];v=z['voltage_v'][:,1]
            signals.append((t,v));axs[0,0].plot(t*1e6,v,label=mesh['id']);axs[0,1].plot(t*1e6,abs(hilbert(v)),label=mesh['id'])
            # Plot STFT at antialiased <=5 MHz, with physical 51-us windows.
            down=max(1,int(np.floor(1/(5e6*(t[1]-t[0])))));plot=resample_poly(v,1,down);dt=(t[1]-t[0])*down
            freq,ts,Z=stft(plot,fs=1/dt,nperseg=min(256,len(plot)),noverlap=min(192,len(plot)//2))
            if mesh==meshes[-1]:
                mask=freq<=1e6
                if mask.sum()>2 and t[-1]>=5e-5:
                    im=axs[2,1].pcolormesh(ts*1e6,freq[mask]/1e3,20*np.log10(np.maximum(abs(Z[mask]),1e-300)),shading='auto');fig.colorbar(im,ax=axs[2,1],label='STFT magnitude (dB re 1 V)')
                else:axs[2,1].text(.5,.5,'Record too short for a resolved\nultrasonic spectrogram',transform=axs[2,1].transAxes,ha='center')
                axs[2,1].set_title('Fine receiver STFT; antialiased for display')
            spectrum=np.fft.rfft(v);freq=np.fft.rfftfreq(len(v),t[1]-t[0]);mask=freq<=1e6
            axs[1,1].plot(freq[mask]/1e3,abs(spectrum[mask])*(t[1]-t[0]),label=mesh['id'])
            valid=abs(spectrum)>max(abs(spectrum))*1e-5;axs[2,0].plot(freq[valid&mask]/1e3,np.angle(spectrum[valid&mask],deg=True),label=mesh['id'])
        axs[1,0].plot(signals[0][0]*1e6,signals[1][1]-signals[0][1]);axs[1,0].set_title('Fine minus coarse, no time/phase/gain fitting')
        for ax in axs.flat:ax.grid(alpha=.2)
        for ax in (axs[0,0],axs[0,1],axs[1,0]):ax.set_xlabel('Time (us)');ax.set_ylabel('Voltage (V)')
        axs[1,1].set(xlabel='Frequency (kHz)',ylabel='|Fourier integral| (V s)');axs[2,0].set(xlabel='Frequency (kHz)',ylabel='Phase (degree)');axs[2,1].set(xlabel='Time (us)',ylabel='Frequency (kHz)')
        axs[0,0].legend();axs[0,1].legend();fig.suptitle(f'SIMULATION: {f/1000:g} kHz source, {t[-1]*1e6:.4g} us saved receiver record')
        for ext in ('png','pdf','svg'):fig.savefig(dest/f'signals-{f}.{ext}',dpi=300)
        plt.close(fig)
        # Shared field color scale across both actual meshes for this source.
        field_files=[h5py.File(run/'runs'/m['id']/'reconstructed-fields.h5','r') for m in meshes]
        try:
            vmax=max(float(np.max(abs(h[str(f)]['displacement_m'][:,:,2]))) for h in field_files)
            for mesh,h in zip(meshes,field_files):
                xyz=h['coordinates_m'][:];times=h['time_s'][:];u=h[str(f)]['displacement_m']
                selected=np.linspace(0,len(times)-1,min(4,len(times))).astype(int)
                fig,axes=plt.subplots(1,len(selected),figsize=(15,4),layout='constrained')
                for ax,index in zip(np.atleast_1d(axes),selected):
                    im=ax.scatter(xyz[:,0]*1e3,xyz[:,1]*1e3,c=u[index,:,2],s=7,cmap='RdBu_r',vmin=-vmax,vmax=vmax);ax.set_aspect('equal');ax.set_title(f'{times[index]*1e6:.3f} us');ax.set(xlabel='x (mm)',ylabel='y (mm)')
                fig.colorbar(im,ax=list(np.atleast_1d(axes)),label='Simulated u_z (m), actual sampled nodes');fig.suptitle(f'{mesh["id"]}: {f/1000:g} kHz, antialiased display sampling; no spatial interpolation')
                for ext in ('png','pdf'):fig.savefig(dest/f'field-{mesh["id"]}-{f}.{ext}',dpi=300)
                plt.close(fig)
                if config['recording'].get('animations',True):
                    import imageio.v2 as imageio
                    fig,ax=plt.subplots(figsize=(6.4,6.4));im=ax.scatter(xyz[:,0]*1e3,xyz[:,1]*1e3,c=np.zeros(len(xyz)),s=7,cmap='RdBu_r',vmin=-vmax,vmax=vmax);ax.set_aspect('equal');ax.set(xlabel='x (mm)',ylabel='y (mm)');fig.colorbar(im,label='u_z (m)')
                    with imageio.get_writer(dest/f'wave-{mesh["id"]}-{f}.mp4',fps=20,codec='libx264') as movie:
                        for index in np.linspace(0,len(times)-1,min(140,len(times))).astype(int):
                            im.set_array(u[index,:,2]);ax.set_title(f'SIMULATION {f/1000:g} kHz, t={times[index]*1e6:.3f} us');fig.canvas.draw();movie.append_data(np.asarray(fig.canvas.buffer_rgba())[:,:,:3])
                    plt.close(fig)
        finally:
            for h in field_files:h.close()
    if not include_charge:return
    # Charge is reconstructed from C*V-g.T*u with the declared loading.
    for mesh in meshes:
        with h5py.File(run/'runs'/mesh['id']/'reconstructed-fields.h5') as h:
            fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
            for f in config['frequencies_hz']:ax.plot(h['time_s'][:]*1e6,h[str(f)]['electrode_charge_c'][:,0],label=f'{f/1000:g} kHz')
            ax.set(xlabel='Time (us)',ylabel='Actuator outer-electrode charge (C)',title=f'{mesh["id"]}: simulated driven charge, C V - g.T u');ax.legend();ax.grid(alpha=.2)
            for ext in ('png','pdf','svg'):fig.savefig(dest/f'charge-{mesh["id"]}.{ext}',dpi=300)
            plt.close(fig)
    (dest/'transformations.json').write_text(json.dumps(dict(simulated_not_experimental=True,gain_or_phase_fitting=False,spatial_interpolation=False,
        field_display='Antialiased resampling of exact linear probe reconstruction; raw full-rate kernels preserved',
        movie='Selected actual timestamps at 20 playback frames/s; temporal stride can visually alias carrier cycles; not a phase-velocity measurement',
        mode_separation='Not performed: displacement components and top/bottom voltage proxies are not pure S0/A0/SH modes'),indent=2)+'\n')


def geometry_and_snapshots(run,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run=Path(run);dest=run/'figures';dest.mkdir(exist_ok=True)
    for spec in config['meshes']:
        mid=spec['id']
        with np.load(run/'meshes'/mid/'mesh.npz') as z:xyz=z['host_points_m'];cells=z['host_cells'];body=z['body_points_m'];body_cells=z['body_cells']
        fig=plt.figure(figsize=(13,5),layout='constrained');ax=fig.add_subplot(121,projection='3d');detail=fig.add_subplot(122)
        # Actual nodes, deterministic thinning solely for geometry display.
        selected=np.arange(0,len(xyz),max(1,len(xyz)//12000));ax.scatter(xyz[selected,0]*1e3,xyz[selected,1]*1e3,xyz[selected,2]*1e3,s=.2)
        ax.set(xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',title=f'{mid}: actual Q2 nodes (display thinned)');ax.set_box_aspect(np.ptp(xyz,axis=0))
        for port in config['ports']:
            sign=np.array([1.,1.,1.]) if port['surface']=='top' else np.array([1.,-1.,-1.]);world=body*sign
            world[:,:2]+=port['center_xy_m'];world[:,2]+=xyz[:,2].max() if port['surface']=='top' else xyz[:,2].min()
            select=np.arange(0,len(world),max(1,len(world)//500));ax.scatter(world[select,0]*1e3,world[select,1]*1e3,world[select,2]*1e3,s=.6,label=port['id'])
        ax.legend()
        c=np.asarray(config['geometry']['defect_center_xy_m']);near=np.all(abs(xyz[:,:2]-c)<.022,axis=1);top=near&(xyz[:,2]==xyz[:,2].max());detail.scatter(xyz[top,0]*1e3,xyz[top,1]*1e3,s=2)
        detail.set_aspect('equal');detail.set(xlabel='x (mm)',ylabel='y (mm)',title='Actual nodes above circular recess')
        for ext in ('png','pdf','svg'):fig.savefig(dest/f'geometry-{mid}.{ext}',dpi=300)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,3),layout='constrained')
        for value in spec['host_z_m']:ax.axhline(value*1e3,color='C0',lw=.8)
        for value in spec['pzt_z_m']:ax.plot([.15,.25],np.full(2,(config['geometry']['thickness_m']+value)*1e3),color='C1')
        ax.set(xlabel='Diagram coordinate (not x)',ylabel='z (mm)',title=f'{mid}: physical layer interfaces; each layer uses Q2 mid-plane nodes')
        fig.savefig(dest/f'thickness-{mid}.pdf');fig.savefig(dest/f'thickness-{mid}.png',dpi=300);plt.close(fig)
        # Geometry-only VTK preserves the COMPLETE connectivity, not the
        # thinned plot. No displacement data is fabricated for this file.
        vtu(run/'vtk'/mid/'geometry.vtu',xyz,cells)
        snapshots=sorted((run/'runs'/mid/'phase-0'/'science').glob('state-[0-9]*.npz'));selected=np.linspace(0,len(snapshots)-1,min(len(snapshots),config['recording']['vtk_snapshot_count'])).astype(int)
        collection=[];nh=len(xyz)
        layout=run/'runs'/mid/'phase-0'/'science'/'state-layout.npz'
        with np.load(layout) as z:free=z['free_indices'];physical_dofs=int(z['physical_dofs'])
        for j in selected:
            with np.load(snapshots[j]) as z:
                u=np.zeros(physical_dofs);previous=np.zeros_like(u);u[free]=z['u_m'];previous[free]=z['previous_u_m'];H=float(z['H_s']);t=float(z['time_s'])
            displacement=u[:3*nh].reshape(3,nh).T;old=previous[:3*nh].reshape(3,nh).T
            fields=host_fields(xyz,cells,displacement,old,H,config['host_material'])
            file=run/'vtk'/mid/(snapshots[j].stem+'.vtu')
            vtu(file,xyz,cells,dict(displacement_m=displacement,half_step_velocity_m_s=(displacement-old)/H),fields)
            collection.append(f'<DataSet timestep="{t:.17g}" group="phase-0-kernel-not-six-bursts" part="0" file="{file.name}"/>')
            fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained');centers=xyz[cells[:,13]]
            for ax,key,title in zip(axes,('center_scaled_jacobian','elastic_energy_density_j_m3'),('Cell-center scaled Jacobian (not global minimum)','Host elastic energy density (J/m^3), cell center')):
                colors=fields[key];im=ax.scatter(centers[:,0]*1e3,centers[:,1]*1e3,c=colors,s=1);fig.colorbar(im,ax=ax);ax.set(xlabel='x (mm)',ylabel='y (mm)',title=title);ax.set_aspect('equal')
            fig.suptitle(f'{mid}: actual phase-0 impulse kernel, t={t*1e6:.4g} us; no deformation magnification')
            fig.savefig(dest/f'quality-energy-{mid}-{j}.png',dpi=300);fig.savefig(dest/f'quality-energy-{mid}-{j}.pdf');plt.close(fig)
        pvd=run/'vtk'/mid/'states.pvd';pvd.parent.mkdir(parents=True,exist_ok=True);pvd.write_text('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian"><Collection>'+''.join(collection)+'</Collection></VTKFile>')
    (run/'vtk'/'README.txt').write_text('Actual Q2 geometry/connectivity, FP64 fields. Displacement vectors are unscaled. ParaView Warp By Vector must disclose its magnification.\nState snapshots are discrete electrode impulse kernels, not six reconstructed tone bursts. Velocity is at t-H/2; strain/stress/host energy are Q2 cell-center values. No PZT electric energy or global conservation is inferred.\n')


def convergence_figures(run,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv
    run=Path(run);dest=run/'figures';dest.mkdir(exist_ok=True);rows=[]
    for r in summary['comparisons']:
        for port,p in r['ports'].items():
            if not p['included_in_acceptance']:continue
            row=dict(frequency_hz=r['frequency_hz'],port=port,raw_l2_percent=p['raw_voltage_difference_percent'],
                envelope_l2_percent=p['envelope_l2_percent'],wiggle_l2_percent=p['normalized_wiggle_difference_percent'],
                pearson=p['correlation'],envelope_pearson=p['envelope_pearson'])
            for mode in ('S0','A0'):
                arrival=p.get('arrivals',{}).get(mode,{})
                row.update({mode+'_arrival_difference_us':arrival.get('difference_us'),mode+'_arrival_error_percent':arrival.get('error_percent'),
                    mode+'_arrival_reliable':arrival.get('reliable',False)})
            rows.append(row)
    with (run/'convergence-metrics.csv').open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for key,label in (('raw_l2_percent','Raw voltage'),('envelope_l2_percent','Envelope'),('wiggle_l2_percent','Normalized wiggle')):
        ax.plot([r['frequency_hz']/1000 for r in rows],[r[key] for r in rows],marker='o',label=label)
    for v in (1.,.1):ax.axhline(v,ls='--',label=f'{v}% threshold')
    ax.set(xlabel='Frequency (kHz)',ylabel='Fine-reference relative difference (%)',title='SIMULATION spatial comparison; no fitted alignment');ax.legend();ax.grid(alpha=.3)
    for ext in ('png','pdf','svg'):fig.savefig(dest/f'convergence.{ext}',dpi=300)
    plt.close(fig)
    # Resource telemetry is measured by nvidia-smi, not a fabricated estimate.
    files=list((run/'runs').glob('*/resource-telemetry.csv'))
    if files:
        fig,axes=plt.subplots(2,1,figsize=(9,6),layout='constrained');plotted=False
        for path in files:
            values=[]
            with path.open() as f:
                for r in csv.DictReader(f):
                    try:
                        gpu=r['gpu_telemetry_csv'].splitlines()[0].split(',');values.append([float(r['wall_unix_s']),float(gpu[1]),float(gpu[2])/1024,float(r['host_rss_bytes'])/2**30])
                    except (ValueError,IndexError):continue
            if values:
                data=np.array(values);t=data[:,0]-data[0,0];axes[0].plot(t,data[:,1],label=path.parent.name);axes[1].plot(t,data[:,2],label=path.parent.name+' VRAM');axes[1].plot(t,data[:,3],ls='--',label=path.parent.name+' host RSS');plotted=True
        if plotted:
            axes[0].set(ylabel='Measured GPU utilization (%)');axes[1].set(xlabel='Elapsed wall time (s)',ylabel='Measured memory (GiB)')
            for ax in axes:ax.legend();ax.grid(alpha=.2)
            for ext in ('png','pdf'):fig.savefig(dest/f'resource-telemetry.{ext}',dpi=300)
        plt.close(fig)
    # Plot only actual destination screening and measured run costs when
    # present. Component smoke outputs do not acquire invented plate timings.
    prepared=run/'prepared.json'
    if prepared.exists():
        config=json.loads(prepared.read_bytes());cases=config['cases'];names=[r['mesh'] for r in cases]
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        ax.bar(names,[r['stability']['uniform_dt_cutoff_s']*1e9 for r in cases],label='Sufficient element stability cutoff')
        ax.axhline(config['H_s']*1e9,color='C1',label='Actual selected step')
        ax.set(ylabel='Time step (ns)',title='Recorded stability certificates; no automatic halving');ax.legend()
        for ext in ('png','pdf','svg'):fig.savefig(dest/f'stability.{ext}',dpi=300)
        plt.close(fig)
        costs=[]
        for r in cases:
            complete=run/'runs'/r['mesh']/'complete.json'
            if complete.exists():
                d=json.loads(complete.read_bytes());costs.append(dict(mesh=r['mesh'],initial_preparation_s=r.get('total_preparation_s',r['assembly_s']),
                    repeated_execution_initialization_s=d['initialization_s'],
                    propagation_including_recording_s=sum(c['elapsed_execution_s'] for c in d['phase_costs']),
                    reconstruction_and_record_processing_s=d['reconstruction_and_record_processing_s']))
        if costs:
            with (run/'runtime-breakdown.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(costs[0]));w.writeheader();w.writerows(costs)
            fig,ax=plt.subplots(figsize=(9,5),layout='constrained');bottom=np.zeros(len(costs))
            for key in list(costs[0])[1:]:
                values=np.array([c[key] for c in costs]);ax.bar([c['mesh'] for c in costs],values/60,bottom=bottom/60,label=key.replace('_s','').replace('_',' '));bottom+=values
            ax.set(ylabel='Measured wall time (minutes)',title='Stage stopwatches; propagation includes recorder overhead');ax.legend(fontsize=7)
            for ext in ('png','pdf','svg'):fig.savefig(dest/f'runtime-breakdown.{ext}',dpi=300)
            plt.close(fig)
