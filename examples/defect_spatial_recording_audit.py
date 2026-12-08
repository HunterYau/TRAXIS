"""Read-only audit of archived full-plate fields; NO plate time advancement."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.signal import fftconvolve,resample_poly
from scipy.signal.windows import tukey
from traxis.config import Material
from traxis.dispersion import mode_velocity


def spectral_fraction(y,dt,lo,hi):
    f=np.fft.rfftfreq(len(y),dt);a=abs(np.fft.rfft(y))**2;return float(a[(f>=lo)&(f<=hi)].sum()/max(a.sum(),1e-300))


def mesh_stats(path,cfg):
    with np.load(path,allow_pickle=False) as z:points=z['host_points_m'];cells=z['host_cells']
    widths=[];strip=[];floor_z=[];d=cfg['geometry']['defect_depth_m'];center=np.array(cfg['geometry']['defect_center_xy_m']);radius=cfg['geometry']['defect_diameter_m']/2
    for s in range(0,len(cells),1024):
        xyz=points[cells[s:s+1024]];v=xyz[:,[18,6,2]]-xyz[:,0,None];cross=v.copy();cross[:,0,0]=cross[:,1,1]=cross[:,2,2]=0
        regular=np.max(abs(cross),axis=(1,2))<1e-13
        if regular.any():widths.append(abs(v[regular][:,[0,1,2],[0,1,2]]))
        midpoint=xyz.mean(axis=1);beam=regular&(xyz[:,:,1].min(axis=1)<=.25+1e-13)&(xyz[:,:,1].max(axis=1)>=.25-1e-13)&(midpoint[:,0]>.1675)&(midpoint[:,0]<.2325)
        if beam.any():strip.extend(v[beam,0,0].tolist())
        inside=np.linalg.norm(midpoint[:,:2]-center,axis=1)<radius*.9
        if inside.any():floor_z.extend(xyz[inside][:,[0,2],2].tolist())
    a=np.concatenate(widths);zbound=np.unique(np.round(np.asarray(floor_z).ravel(),14));zbound=zbound[zbound>=d-1e-13]
    return dict(host_nodes=len(points),host_elements=len(cells),max_axis_aligned_element_width_mm=(a.max(axis=0)*1000).tolist(),minimum_width_mm=(a.min(axis=0)*1000).tolist(),direct_predefect_regular_widths_mm=(np.unique(np.round(strip,13))*1000).tolist(),defect_floor_layer_boundaries_m=zbound.tolist(),remaining_thickness_elements=len(zbound)-1)


def main():
    import h5py
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists() or out.is_relative_to(run):raise ValueError('Use a fresh, separate analysis folder')
    out.mkdir(parents=True);state=json.loads((run/'prepared.json').read_bytes());cfg=state['config'];H=state['H_s'];material=Material(**cfg['host_material']);g=cfg['geometry'];sources=np.load(run/'source-signals.npz',allow_pickle=False)
    handles={m:h5py.File(run/'runs'/m/'reconstructed-fields.h5','r') for m in ('coarse','fine')}
    try:
        coords={m:f['coordinates_m'][:] for m,f in handles.items()};times={m:f['time_s'][:] for m,f in handles.items()}
        if not np.array_equal(times['coarse'],times['fine']):raise ValueError('Field time grids differ')
        t=times['fine'];dt=float(t[1]-t[0]);dist,nearest=cKDTree(coords['fine']).query(coords['coarse']);ci=np.flatnonzero(dist<1e-12);fi=nearest[ci];xyz=coords['coarse'][ci]
        if len(np.unique(fi))!=len(fi):raise ValueError('Physical coordinate matching is not one-to-one')
        line=np.flatnonzero(abs(xyz[:,1]-.25)<1e-12);order=np.argsort(xyz[line,0]);line=line[order];x=xyz[line,0];distance=x-.15
        if len(line)<12:raise ValueError('Too few exactly coincident physical line samples')
        result=dict(scope=__doc__,matching='Only one-to-one actual coordinates within 1e-12 m; no nominal/nearest-index pairing or spatial interpolation',matched_nodes=len(ci),matched_line_nodes=len(line),maximum_matching_distance_m=float(dist[ci].max()),physical_line_x_m=x.tolist(),mesh={m:mesh_stats(run/'meshes'/m/'mesh.npz',cfg) for m in handles},rows=[],reconstruction_checks=[],source_and_voltage_spectrum=[])
        plot={};arrays=dict(coordinates_m=xyz,time_s=t,coarse_probe_ids=ci,fine_probe_ids=fi)
        for f in cfg['frequencies_hz']:
            duration=5/f;fields={m:handles[m][str(f)]['displacement_m'][:][:,ids,:] for m,ids in (('coarse',ci),('fine',fi))}
            a,b=fields['coarse'],fields['fine'];raw=np.linalg.norm(a-b,axis=(0,2))/np.maximum(np.linalg.norm(b,axis=(0,2)),1e-300)
            fieldrow=dict(frequency_hz=f,common_node_vector_displacement_l2_percent=(raw*100).tolist(),diagnostic_components={})
            for mode,component in (('S0',0),('A0',2)):
                speed=mode_velocity(f,g['thickness_m'],mode,material).group_m_s;center=distance/speed+duration/2
                window=np.exp(-.5*((t[:,None]-center[None,:])/(duration/3))**2)
                carrier=np.exp(-2j*np.pi*f*t)[:,None]
                phasors={m:np.sum(v[:,line,component]*window*carrier,axis=0)*dt for m,v in fields.items()}
                amp=np.abs(phasors['fine']);valid=(amp>amp.max()*1e-4)&(distance>.004)
                phase=np.full(len(x),np.nan);phase[valid]=np.unwrap(np.angle(phasors['coarse'][valid]*phasors['fine'][valid].conj()))
                ratio=abs(phasors['coarse'])/np.maximum(abs(phasors['fine']),1e-300)
                slopes={}
                for name,lo,hi in (('before_defect',.168,.231),('after_defect',.269,.332)):
                    use=valid&(x>=lo)&(x<=hi)
                    if use.sum()>=4:
                        c=np.polyfit(x[use]-.15,phase[use],1);res=phase[use]-np.polyval(c,x[use]-.15)
                        slopes[name]=dict(phase_slope_rad_per_m=float(c[0]),intercept_rad=float(c[1]),phase_fit_residual_rad=float(np.sqrt(np.mean(res**2))),points=int(use.sum()),diagnostic_fit_only=True)
                fieldrow['diagnostic_components'][mode]=dict(component=('u_x' if component==0 else 'u_z'),is_pure_mode_measurement=False,window='Same theoretical Gaussian packet window in both meshes, sigma=T/3, not shifted to observed peaks',phase_difference_rad=[float(v) if np.isfinite(v) else None for v in phase],amplitude_ratio=ratio.tolist(),valid=valid.tolist(),diagnostic_slopes=slopes)
                plot[f,mode]=(phase,ratio,valid)
            result['rows'].append(fieldrow)
            for m in handles:
                with np.load(run/'runs'/m/f'{f//1000}khz/waveforms.npz') as z:voltage=z['voltage_v'][:,1];vt=z['time_s']
                taper=voltage*tukey(len(voltage),.1)
                result['source_and_voltage_spectrum'].append(dict(mesh=m,frequency_hz=f,source_main_lobe_energy_fraction=spectral_fraction(sources[f'actual_{f}_v'],H,.6*f,1.4*f),receiver_main_lobe_energy_fraction=spectral_fraction(voltage,H,.6*f,1.4*f),receiver_above_420khz_fraction=spectral_fraction(voltage,H,420000,1/(2*H)),receiver_above_2_5mhz_fraction=spectral_fraction(voltage,H,2.5e6,1/(2*H)),tukey_0_1_receiver_above_420khz_fraction=spectral_fraction(taper,H,420000,1/(2*H)),tukey_0_1_receiver_above_2_5mhz_fraction=spectral_fraction(taper,H,2.5e6,1/(2*H)),taper_scope='Spectral leakage diagnostic only, never used to change convergence signals'))
            # Independent SciPy linear convolution of stored impulse observations.
            for m in handles:
                folder=run/'runs'/m;science=folder/'phase-0/science';meta=json.loads((science/'probe-metadata.json').read_bytes());n=len(meta['host_node_ids']);selected=[int(np.argmin(np.linalg.norm(coords[m]-[target,.25,g['thickness_m']],axis=1))) for target in (.20,.25,.30)]
                columns=np.r_[selected,np.array(selected)+2*n,3*n+np.arange(2)];sort=np.argsort(columns);columns=columns[sort]
                with h5py.File(science/'linear-kernels.h5','r') as h:kernel=h['linear_kernels'][:,columns]
                # The archived kernel is the response to input at fine index 1,
                # not index 0. The specified polyphase identity uses source[1:].
                # This origin is prescribed by the recurrence, never fitted.
                response=fftconvolve(kernel,sources[f'forcing_{f}_v'][1:,None],axes=0)[:len(kernel)];down=round(dt/H);visible=resample_poly(response,1,down,axis=0)[:len(t)];errors=[]
                for j,column in enumerate(columns):
                    if column>=3*n:continue
                    component,node=divmod(int(column),n);saved=handles[m][str(f)]['displacement_m'][:,node,component]
                    errors.append(float(np.linalg.norm(visible[:,j]-saved)/max(np.linalg.norm(saved),1e-300)))
                with np.load(folder/'phase-0/waveforms.npz') as z:kernel_voltage=z['waveform_v'][:,1]
                expected=fftconvolve(kernel_voltage,sources[f'forcing_{f}_v'][1:])[:len(kernel_voltage)]
                with np.load(folder/f'{f//1000}khz/waveforms.npz') as z:saved_voltage=z['voltage_v'][:,1]
                voltage_error=float(np.linalg.norm(expected-saved_voltage)/np.linalg.norm(saved_voltage))
                result['reconstruction_checks'].append(dict(mesh=m,frequency_hz=f,probe_displacement_relative_l2_max=max(errors),voltage_linear_convolution_relative_l2=voltage_error,same_actual_probe_coordinates=True,kernel_unit_input_fine_index=1,source_index_origin='forcing[1:], prescribed recurrence/polyphase identity, no fitted lag'))
            arrays[f'displacement_coarse_{f}']=a;arrays[f'displacement_fine_{f}']=b
            print('Saved-field audit',f,'Hz complete',flush=True)
        # These probes cannot identify a pure guided mode using only one surface.
        result['limitations']=['u_x/S0 and u_z/A0 labels are theoretical time-window diagnostics, not separated modes.','Gaussian phase fits are diagnostics only; no fitted correction is applied to signals or convergence metrics.','Full-state snapshots contain the broadband impulse kernel at ~5 us intervals; they must not be treated as carrier-specific fields or interpolated into a high-rate transient.']
        (out/'recording-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');np.savez_compressed(out/'matching-physical-fields.npz',**arrays)
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        for mode in ('S0','A0'):
            fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
            for f in cfg['frequencies_hz']:
                phase,ratio,valid=plot[f,mode];axes[0].plot(x[valid]*1000,phase[valid]*180/np.pi,label=f'{f/1000:g} kHz');axes[1].plot(x[valid]*1000,ratio[valid])
            for ax in axes:ax.axvspan(235,265,alpha=.12,color='k');ax.grid(True,alpha=.3)
            axes[0].set(ylabel='Coarse minus fine phase (deg)',title=f'Exactly matched physical points; {mode}-timed component, not a pure-mode separation');axes[0].legend(ncol=3)
            axes[1].set(xlabel='Actual x coordinate (mm), y=250 mm',ylabel='Coarse/fine phasor amplitude');axes[1].set_ylim(0,min(5,max(1.5,axes[1].get_ylim()[1])))
            for ext in ('png','pdf','svg'):fig.savefig(out/f'phase-amplitude-{mode}.{ext}',dpi=240)
            plt.close(fig)
        print('ARCHIVE ANALYSIS COMPLETE; ZERO PROPAGATION STEPS',flush=True)
    finally:
        for h in handles.values():h.close()
        sources.close()

if __name__=='__main__':main()
