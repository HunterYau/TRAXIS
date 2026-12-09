"""Read-only archived-data modal investigation. No solver or remote entrypoint."""
import argparse,csv,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve,resample_poly
from scipy.signal.windows import tukey
from traxis.modal_arrival import packet_arrival,morlet_ridge,matched_delay,group_delay,polarization_filter,spatial_spectrum,packet_track,continuous_wavelet_ridges
from traxis.modal_spatial import fit_numerical_branches,directional_scan
from traxis.modal_pipeline import separate_band,polarization_histories
from traxis.dispersion import mode_velocity
from examples.qualify_modal_arrivals import clean


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*2**20),b''):h.update(b)
    return h.hexdigest()


def restore(value):
    if isinstance(value,dict):
        if set(value)=={'real','imag'}:return complex(value['real'],value['imag'])
        return {k:restore(v) for k,v in value.items()}
    if isinstance(value,list):return [restore(v) for v in value]
    return value


def local_velocity(rows,fc,mode,distance=.04):
    good=[r for r in rows if .8*fc<=r['frequency_hz']<=1.2*fc and r['modes'][mode]['status']=='conditional_mode']
    if len(good)<5:return dict(status='insufficient_qualified_band',speed_m_s=None)
    f=np.array([v['frequency_hz'] for v in good]);k=np.array([v['modes'][mode]['k_rad_m'] for v in good]);w=np.array([np.linalg.norm(v['modes'][mode]['forward_coefficient'])**2 for v in good]);w/=w.max()
    if np.ptp(f)<.15*fc:return dict(status='insufficient_qualified_band',speed_m_s=None)
    scale=np.ptp(f);X=np.c_[np.ones(len(f)),(f-fc)/scale,((f-fc)/scale)**2];a=np.linalg.lstsq(X*np.sqrt(w[:,None]),k*np.sqrt(w),rcond=None)[0];slope=a[1]/scale;res=k-X@a
    return dict(status='conditional_local_numerical_dispersion',speed_m_s=float(2*np.pi/slope) if slope>0 else None,
        local_segment_group_delay_s=float(distance*slope/(2*np.pi)),segment_length_m=distance,frequency_band_hz=[f.min(),f.max()],bins=len(f),k_fit_residual_rad_m=float(np.sqrt(np.mean(res**2))),
        warning='Local data-derived branch derivative, not source-to-receiver arrival. No analytic k was imposed; model/gating biases remain.')


def summary_of(separation,source_spectrum,fc):
    rows=[];freq=separation['frequency_hz'];band=(freq>=.8*fc)&(freq<=1.2*fc)
    for mode,r in separation['modes'].items():
        H=np.zeros_like(source_spectrum);good=abs(source_spectrum)>abs(source_spectrum).max()*1e-4;H[good]=r['forward_spectrum'][good]/source_spectrum[good]
        rows.append(dict(mode=mode,packet=r['packet'],status=r['status'],qualified_spectral_energy_fraction=r['qualified_spectral_energy_fraction'],
            source_relative_group_delay=group_delay(freq[band],H[band]),local_velocity=local_velocity(separation['rows'],fc,mode),
            timing_definition='Mode-conditioned component envelope peak at the declared physical reference x; not an onset or unique scattering path'))
    return rows


def main():
    import h5py
    from traxis.defect_scientific_recording import validate_journal
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--frequencies',type=int,nargs='*');p.add_argument('--reuse-report',type=Path,action='append',default=[]);args=p.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists() or out.is_relative_to(run):raise ValueError('Use a fresh separate analysis folder; original archive is immutable')
    out.mkdir(parents=True);cfg=json.loads((run/'prepared.json').read_bytes())['config'];sources=np.load(run/'source-signals.npz',allow_pickle=False);H=json.loads((run/'prepared.json').read_bytes())['H_s'];start=time.perf_counter()
    frequencies=args.frequencies or cfg['frequencies_hz'];report=dict(scope=__doc__,rows=[],voltage=[],fullrate_checks=[],spatial_inventory=[],source_sha256={},new_plate_steps=0,RunPod_operations=0,
        global_limitations=['Top surface only; no measured symmetry decomposition.','Single scalar receiver voltage lacks a calibrated mode-specific PZT transfer function.','Conditional local modal estimates are separate from immutable primary convergence scores.'])
    cached={}
    report['reused_report_sha256']={}
    for previous_report in args.reuse_report:
        prior=restore(json.loads(previous_report.read_bytes()));report['reused_report_sha256'][str(previous_report)]=digest(previous_report)
        for name,value in prior['source_sha256'].items():
            if digest(run/name)!=value:raise ValueError('Cached report belongs to different original voltage recordings')
        for row in prior['rows']:
            for product in row['products']:cached[row['mesh'],row['frequency_hz'],row['region'],product['model'],product['end_s']]=product['bins']
    for mesh in ('coarse','fine'):
        folder=run/'runs'/mesh;science=folder/'phase-0/science';meta=json.loads((science/'probe-metadata.json').read_bytes());validate_journal(science/'linear-kernels.h5')
        with h5py.File(folder/'reconstructed-fields.h5','r') as h, h5py.File(science/'linear-kernels.h5','r') as kernels:
            xyz=h['coordinates_m'][:];t=h['time_s'][:];npoints=len(xyz);dt=t[1]-t[0];regions=[]
            for name,lo,hi,reference,origins in (('upstream',.17,.231,.20,[.15,.25]),('downstream',.269,.33,.30,[.25,.85])):
                ids=np.flatnonzero((xyz[:,0]>=lo)&(xyz[:,0]<=hi)&(abs(xyz[:,1]-.25)<1e-12));ids=ids[np.argsort(xyz[ids,0])]
                area=np.flatnonzero((xyz[:,0]>=lo)&(xyz[:,0]<=hi));regions.append((name,ids,reference,origins,area))
                report['spatial_inventory'].append(dict(mesh=mesh,region=name,line_points=len(ids),actual_line_x_m=xyz[ids,0].tolist(),reference_x_m=reference,area_points=len(area),
                    top_z_m=float(xyz[0,2]),aperture_m=float(np.ptp(xyz[ids,0])),maximum_line_gap_m=float(np.diff(xyz[ids,0]).max()),
                    no_coordinate_interpolation=True,line_cannot_exclude_symmetric_oblique_pairs=True))
            anchors=[]
            for ref in (.20,.30):
                ids=np.flatnonzero(np.linalg.norm(xyz-[ref,.25,.003175],axis=1)<1e-12)
                if len(ids)!=1:raise ValueError('Declared physical anchor is not actually recorded exactly once')
                anchors.append(int(ids[0]))
            cols=np.array(sorted([i+c*npoints for i in anchors for c in range(3)]));raw_kernel=kernels['linear_kernels'][:,cols]
            for fc in frequencies:
                fstart=time.perf_counter();u=h[str(fc)]['displacement_m'][:];velocity=h[str(fc)]['velocity_m_s'][:];source=sources[f'forcing_{fc}_v'];visible_source=resample_poly(source,1,round(dt/H))[:len(t)];source_spectrum=np.fft.rfft(visible_source)
                fullrate=fftconvolve(raw_kernel,source[1:,None],axes=0)[:len(raw_kernel)];visible=resample_poly(fullrate,1,round(dt/H),axis=0)[:len(t)]
                expected=np.column_stack([u[:,i%npoints,i//npoints] for i in cols]);err=np.linalg.norm(visible-expected)/np.linalg.norm(expected)
                report['fullrate_checks'].append(dict(mesh=mesh,frequency_hz=fc,relative_reconstruction_error=float(err),physical_anchor_coordinates_m=xyz[anchors].tolist(),H_s=H,field_display_dt_s=float(dt),kernel_source_index=1))
                np.savez_compressed(out/f'fullrate-anchors-{mesh}-{fc}.npz',time_s=np.arange(len(fullrate))*H,displacement_m=fullrate,columns=cols,coordinates_m=xyz[anchors])
                for name,ids,reference,origins,area in regions:
                    x=xyz[ids,0];fields=u[:,ids,:];products=[]
                    w=np.where(t<=120e-6,1.,0.);support=np.flatnonzero(w);w[support]=tukey(len(support),.15);dw=np.gradient(w,dt,edge_order=2);phase=np.exp(-2j*np.pi*fc*t)
                    fu=np.einsum('t,tnc->nc',w*phase,fields);fv=np.einsum('t,tnc->nc',w*phase,velocity[:,ids,:]);boundary=np.einsum('t,tnc->nc',dw*phase,fields)
                    velocity_residual=float(np.linalg.norm(fv-2j*np.pi*fc*fu+boundary)/max(np.linalg.norm(fv)+np.linalg.norm(2*np.pi*fc*fu),1e-300))
                    # Full-record fit is a deliberate multipath stress test, not the selected direct-wave model.
                    carrier=np.einsum('t,tnc->nc',np.exp(-2j*np.pi*fc*t),fields);fullfit=fit_numerical_branches(x,carrier,fc,cylindrical_origins=origins)
                    grid=np.linspace(5,2200,220);angles=np.arange(0,360,15);phasor=np.einsum('t,tnc->nc',np.exp(-2j*np.pi*fc*t),u[:,area,:])
                    for mode in ('S0','A0'):
                        spectrum=directional_scan(xyz[area,:2],phasor,fc,grid,angles,mode=mode);np.savez_compressed(out/f'directional-{mesh}-{name}-{fc}-{mode}.npz',k_rad_m=grid,angles_deg=angles,power=spectrum,coordinates_m=xyz[area])
                    for end in (80e-6,120e-6):
                        for model,source_origins in (('plane',None),('cylindrical',origins)):
                            separated=separate_band(t,x,fields,fc,end=end,cylindrical_origins=source_origins,reference_x_m=reference,prior_rows=cached.get((mesh,fc,name,model,end)));summaries=summary_of(separated,source_spectrum,fc)
                            stem=f'{mesh}-{name}-{fc}-{model}-{int(end*1e6)}us';np.savez_compressed(out/(stem+'.npz'),time_s=t,S0_m=separated['modes']['S0']['modal_history'],A0_m=separated['modes']['A0']['modal_history'],reference_x_m=reference)
                            products.append(dict(model=model,end_s=end,reference_x_m=reference,modes=summaries,bins=separated['rows'],transformations=separated['transformations'],revalidated_cached_fits=separated['revalidated_cached_fits'],new_fits=separated['new_fits'],rejected_cached_fits=separated['rejected_cached_fits']))
                    narrow=abs(x-reference)<=.02
                    for narrow_origins,label in ((origins,'cylindrical-narrow'),([.15,.85] if name=='downstream' else origins,'alternative-origin-narrow')):
                        if label=='alternative-origin-narrow' and name=='upstream':continue
                        separated=separate_band(t,x[narrow],fields[:,narrow],fc,end=80e-6,cylindrical_origins=narrow_origins,reference_x_m=reference,prior_rows=cached.get((mesh,fc,name,label,80e-6)))
                        stem=f'{mesh}-{name}-{fc}-{label}-80us';np.savez_compressed(out/(stem+'.npz'),time_s=t,S0_m=separated['modes']['S0']['modal_history'],A0_m=separated['modes']['A0']['modal_history'],reference_x_m=reference)
                        products.append(dict(model=label,end_s=80e-6,reference_x_m=reference,modes=summary_of(separated,source_spectrum,fc),bins=separated['rows'],transformations=separated['transformations'],revalidated_cached_fits=separated['revalidated_cached_fits'],new_fits=separated['new_fits'],rejected_cached_fits=separated['rejected_cached_fits']))
                    report['rows'].append(dict(mesh=mesh,frequency_hz=fc,region=name,reference_x_m=reference,full_record_fit=fullfit,products=products,
                        velocity_displacement_integration_by_parts_relative_residual=velocity_residual,velocity_note='Stored velocity is a full-rate kinematic displacement derivative, not independent momentum validation; temporal window derivative included'))
                    print('MODAL POSTPROCESS',mesh,fc,name,'complete',flush=True)
                vpath=folder/f'{fc//1000}khz/waveforms.npz';report['source_sha256'][vpath.relative_to(run).as_posix()]=digest(vpath)
                with np.load(vpath,allow_pickle=False) as z:tv=z['time_s'];vv=z['voltage_v'];v=vv[:,1];drive=vv[:,0]
                vf=np.fft.rfftfreq(len(tv),tv[1]-tv[0]);V=np.fft.rfft(v);S=np.fft.rfft(drive);transfer=np.zeros_like(V);valid=abs(S)>abs(S).max()*1e-4;transfer[valid]=V[valid]/S[valid];band=(vf>=.8*fc)&(vf<=1.2*fc)
                report['voltage'].append(dict(mesh=mesh,frequency_hz=fc,mode_S0_arrival_s=None,mode_A0_arrival_s=None,modal_status='unidentifiable_scalar_mixture_without_qualified_PZT_modal_transfer',
                    composite_packet=packet_arrival(tv,v),source_matched_lag=matched_delay(tv,v,drive),CWT_unlabelled_scale_peaks=morlet_ridge(tv,v,np.linspace(.8*fc,1.2*fc,7)),CWT_unlabelled_ridges=continuous_wavelet_ridges(tv,v,np.linspace(.8*fc,1.2*fc,7)),
                    composite_source_relative_group_delay=group_delay(vf[band],transfer[band]),sampling_interval_s=float(tv[1]-tv[0]),elapsed_frequency_s=time.perf_counter()-fstart))
                (out/'results.json').write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n')
    report['elapsed_s']=time.perf_counter()-start;(out/'results.json').write_text(json.dumps(clean(report),indent=2,allow_nan=False)+'\n')
    print('EXISTING-DATA ANALYSIS COMPLETE; ZERO PLATE STEPS',flush=True)

if __name__=='__main__':main()
