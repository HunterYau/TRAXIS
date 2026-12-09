"""Read-only reprocessing of archived coarse/fine full-plate recordings (adaptive S0/A0).

No solver, no propagation, no remote entrypoint. Original files are opened
read-only and hashed before and after. All products go to a fresh folder.

Per mesh, frequency and uniform region (upstream 153.5-235 mm, downstream
265-346.5 mm along y=250 mm, between actual scatterer edges):
 1. Data-driven quiet-gap windows: independent (per mesh), COMMON (both meshes,
    symmetric), quietest-span variant. No analytical arrival is used.
 2. Near-field margins n*L, L = slowest evanescent decay length over the band
    (SAFE complex roots, Rayleigh-Lamb verified); plateau-selected from a sweep.
 3. Declared spreading origins (primary + alternatives); free numerical k.
 4. Estimators E1..E4, path attribution, voltage attribution, discrepancies.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.signal import resample_poly
from traxis.modal_adaptive import (Origin,aperture_energy,quiet_gap_window,end_taper_window,analyze_region,packets,estimator_summary,
    path_hypotheses,attribute,analytic_envelope,source_relative_delay)
from traxis.modal_nearfield import exclusion_margin,slowest_evanescent
from traxis.dispersion import mode_velocity

MARGINS=(0,1,2,3,4)
TX,RX,DEF,RD,RP=.15,.35,.25,.015,.0035
REGIONS={'upstream':dict(bounds=(TX+RP,DEF-RD),reference=.20,primary='source-defect',
            models={'source-defect':[('cylindrical',TX,1),('cylindrical',DEF,-1)],'plane':[('plane',None,1),('plane',None,-1)],'source-planeback':[('cylindrical',TX,1),('plane',None,-1)]}),
         'downstream':dict(bounds=(DEF+RD,RX-RP),reference=.30,primary='defect-receiver',
            models={'defect-receiver':[('cylindrical',DEF,1),('cylindrical',RX,-1)],'plane':[('plane',None,1),('plane',None,-1)],'source-receiver':[('cylindrical',TX,1),('cylindrical',RX,-1)],
                    'mixed':[('cylindrical',TX,1),('cylindrical',DEF,1),('cylindrical',RX,-1)]})}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()


def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items() if not (isinstance(x,np.ndarray) and x.ndim>0)}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,(np.floating,np.integer)):return v.item()
    if isinstance(v,np.bool_):return bool(v)
    if isinstance(v,complex):return dict(real=v.real,imag=v.imag)
    if isinstance(v,float) and not np.isfinite(v):return None
    return v


def task(spec):
    """One mesh/frequency/region/variant. Returns compact summary; saves histories."""
    cache=np.load(spec['cache']);t=cache['t'];x=cache['x'];u=cache['u'];fc=spec['fc'];R=REGIONS[spec['region']];lo,hi=R['bounds'];m=spec['margin_m']
    keep=(x>=lo+m)&(x<=hi-m);xs=x[keep];origins=[Origin(*o) for o in R['models'][spec['model']]]
    if keep.sum()<8 or not xs.min()<=R['reference']<=xs.max():return dict(spec,status='insufficient_aperture',points=int(keep.sum()))
    w=end_taper_window(t,spec['window_end_s'],spec['taper_s'])
    r=analyze_region(t,xs,u[:,keep,:],fc,origins,reference_x_m=R['reference'],window=w,source_spectrum=cache['S'],source_peak_s=float(cache['source_peak_s']),
        window_end_s=spec['window_end_s'],band=tuple(spec['band']))
    arrays={}
    for mode in ('S0','A0'):
        M=r['modes'][mode];arrays.update({f'{mode}_forward':M['forward_history'],f'{mode}_backward':M['backward_history'],f'{mode}_k':M['k_rad_m'],f'{mode}_k_ci':M['k_ci_rad_m'],f'{mode}_valid':M['valid_bins']})
        if spec['save_points']:arrays[f'{mode}_points']=M['point_histories'].astype(np.float32)
    np.savez_compressed(spec['product'],t=t,x=xs,frequency_hz=r['frequency_hz'],**arrays)
    rows=[dict(frequency_hz=q['frequency_hz'],status=q['status'],k_rad_m=q['k_rad_m'],flags=q['flags'],residual=q['residual_fraction'],heldout=q['heldout_residual_fraction'],condition=q['condition_number'],
        modes={mm:dict(status=v['status'],k=v.get('k_rad_m'),ci=v.get('conditional_95_k_halfwidth_rad_m'),mac=v.get('polarization_mac'),power=v.get('power_fraction')) for mm,v in q['modes'].items()}) for q in r['rows']]
    modes={mm:{k:v for k,v in M.items() if not isinstance(v,np.ndarray)} for mm,M in r['modes'].items()}
    return clean(dict(spec,status='complete',modes=modes,bins=rows,median_residual=r['median_residual'],median_heldout=r['median_heldout'],median_condition=r['median_condition'],
        points=r['points'],aperture_m=r['aperture_m'],elapsed_s=r['elapsed_s']))


def extract(run,out,frequencies,sources,H):
    import h5py
    report=[];dt=None
    for mesh in ('coarse','fine'):
        with h5py.File(run/'runs'/mesh/'reconstructed-fields.h5','r') as h:
            xyz=h['coordinates_m'][:];t=h['time_s'][:];dt=float(t[1]-t[0]);line=np.flatnonzero((abs(xyz[:,1]-.25)<1e-12)&(abs(xyz[:,2]-.003175)<1e-12))
            line=line[np.argsort(xyz[line,0])];x=xyz[line,0]
            if np.any(np.diff(x)<=0):raise ValueError('Duplicate/unsorted actual line coordinates; refusing to fabricate a grid')
            report.append(dict(mesh=mesh,line_points=len(x),x_range_m=[float(x.min()),float(x.max())],max_gap_m=float(np.diff(x).max()),min_gap_m=float(np.diff(x).min()),dt_s=dt,top_z_m=.003175,spatial_interpolation=False))
            for fc in frequencies:
                u=h[str(fc)]['displacement_m'][:,line,:];s=resample_poly(sources[f'forcing_{fc}_v'],1,round(dt/H))[:len(t)]
                np.savez(out/'cache'/f'{mesh}-{fc}.npz',t=t,x=x,u=u,S=np.fft.rfft(s),source=s,source_peak_s=packets(t,s)[0]['time_s'])
    return report


def plateau(results,fc,tol):
    """Smallest margin multiple whose E1 times stay within tol for every larger tested multiple."""
    chosen=[];detail={}
    for mesh in ('coarse','fine'):
        for mode in ('S0','A0'):
            series={r['margin_n']:r['modes'][mode]['E1_envelope_peak_s'] if r['status']=='complete' and r['modes'][mode]['status']=='identified_packet' else None for r in results if r['mesh']==mesh}
            ok=None
            for n in sorted(series):
                larger=[q for q in series if q>n]
                if series[n] is None or not larger:continue
                if all(series[q] is not None and abs(series[q]-series[n])<=tol for q in larger):ok=n;break
            detail[f'{mesh}-{mode}']=dict(series_s=series,converged_multiple=ok)
            if ok is not None:chosen.append(ok)
    return (max(chosen),detail,'converged') if chosen else (2,detail,'not_converged_default_2L')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frequencies',type=int,nargs='*');p.add_argument('--workers',type=int,default=3);a=p.parse_args();run=a.run.resolve();out=a.output.resolve()
    if out.exists() or out.is_relative_to(run):raise ValueError('Fresh separate analysis folder required; archive is immutable')
    (out/'cache').mkdir(parents=True);(out/'products').mkdir();tick=time.perf_counter()
    prepared=json.loads((run/'prepared.json').read_bytes());cfg=prepared['config'];H=prepared['H_s'];frequencies=a.frequencies or cfg['frequencies_hz']
    g=cfg['geometry'];ports={q['id']:q for q in cfg['ports']}
    if (tuple(ports['actuator']['center_xy_m']),tuple(ports['receiver']['center_xy_m']),tuple(g['defect_center_xy_m']),g['defect_diameter_m']/2,g['pzt_radius_m'])!=((TX,.25),(RX,.25),(DEF,.25),RD,RP):
        raise ValueError('Archived geometry differs from declared analysis geometry')
    inputs=[run/'prepared.json',run/'source-signals.npz']+[run/'runs'/m/'reconstructed-fields.h5' for m in ('coarse','fine')]+[run/'runs'/m/f'{fc//1000}khz/waveforms.npz' for m in ('coarse','fine') for fc in frequencies]
    before={str(q.relative_to(run).as_posix()):digest(q) for q in inputs};print('INPUT HASHES',len(before),flush=True)
    sources=np.load(run/'source-signals.npz',allow_pickle=False);inventory=extract(run,out,frequencies,sources,H);print('EXTRACTED',flush=True)
    # ---- decay lengths (band .5-1.5 fc covers the wide-band variant)
    decay={fc:exclusion_margin(np.linspace(.5,1.5,11)*fc,thicknesses=(.003175,),epsilon=np.e**-1) for fc in frequencies}
    thin={fc:slowest_evanescent(min(1.5*fc,4.8e5),.001675) for fc in frequencies}
    # ---- windows
    windows={}
    for fc in frequencies:
        for name,R in REGIONS.items():
            energies={}
            for mesh in ('coarse','fine'):
                c=np.load(out/'cache'/f'{mesh}-{fc}.npz');keep=(c['x']>=R['bounds'][0])&(c['x']<=R['bounds'][1]);energies[mesh]=aperture_energy(c['t'],c['u'][:,keep,:]);t=c['t']
            taper=2/fc;common=quiet_gap_window(t,[energies['coarse'],energies['fine']],taper_s=taper)
            for mesh in ('coarse','fine'):
                windows[mesh,fc,name]=dict(independent=quiet_gap_window(t,energies[mesh],taper_s=taper),common=common,quietest=quiet_gap_window(t,energies[mesh],taper_s=taper,tolerance=1.,floor=0.))
            np.savez_compressed(out/'products'/f'energy-{fc}-{name}.npz',t=t,coarse=energies['coarse'],fine=energies['fine'])
    def spec(mesh,fc,region,model,margin_n,window,band=(.6,1.4),save_points=False):
        w=windows[mesh,fc,region][window];L=decay[fc]['worst']['decay_length_m']
        return dict(mesh=mesh,fc=fc,region=region,model=model,margin_n=margin_n,margin_m=margin_n*L,window=window,window_end_s=w['end_s'],taper_s=2/fc,band=list(band),save_points=save_points,
            cache=str(out/'cache'/f'{mesh}-{fc}.npz'),product=str(out/'products'/f'{mesh}-{fc}-{region}-{model}-n{margin_n}-{window}-{band[0]}-{band[1]}.npz'))
    phase_a=[spec(m,fc,r,REGIONS[r]['primary'],n,'independent') for m in ('coarse','fine') for fc in frequencies for r in REGIONS for n in MARGINS if windows[m,fc,r]['independent']['end_s']]
    with Pool(a.workers) as pool:A=pool.map(task,phase_a,chunksize=1)
    print('MARGIN SWEEP COMPLETE',len(A),round(time.perf_counter()-tick),'s',flush=True)
    margins={}
    for fc in frequencies:
        for r in REGIONS:margins[fc,r]=plateau([q for q in A if q['fc']==fc and q['region']==r],fc,.05/fc)
    phase_b=[]
    for m in ('coarse','fine'):
        for fc in frequencies:
            for r,R in REGIONS.items():
                n=margins[fc,r][0]
                if not windows[m,fc,r]['independent']['end_s']:continue
                phase_b.append(spec(m,fc,r,R['primary'],n,'independent',save_points=True))
                phase_b+=[spec(m,fc,r,model,n,'independent') for model in R['models'] if model!=R['primary']]
                phase_b+=[spec(m,fc,r,R['primary'],n,w) for w in ('common','quietest') if windows[m,fc,r][w]['end_s']]
                phase_b.append(spec(m,fc,r,R['primary'],n,'independent',band=(.5,1.5)))
    with Pool(a.workers) as pool:B=pool.map(task,phase_b,chunksize=1)
    print('VARIANTS COMPLETE',len(B),round(time.perf_counter()-tick),'s',flush=True)
    state=dict(frequencies=frequencies,A=A,B=B,windows=[dict(mesh=k[0],fc=k[1],region=k[2],**v) for k,v in windows.items()],
        margins=[dict(fc=k[0],region=k[1],multiple=v[0],detail=v[1],status=v[2]) for k,v in margins.items()],decay={str(k):v for k,v in decay.items()},thin={str(k):v for k,v in thin.items()},inventory=inventory)
    (out/'state.json').write_text(json.dumps(clean(state),indent=1,allow_nan=False)+'\n')
    from examples.modal_adaptive_assemble import assemble
    report=assemble(run,out)
    after={str(q.relative_to(run).as_posix()):digest(q) for q in inputs}
    report.update(input_sha256_before=before,input_sha256_after=after,inputs_unchanged=before==after,elapsed_s=time.perf_counter()-tick,new_plate_steps=0,RunPod_operations=0,scope=__doc__)
    (out/'results.json').write_text(json.dumps(clean(report),indent=1,allow_nan=False)+'\n')
    from examples.modal_adaptive_assemble import write_tables
    write_tables(clean(report),out)
    if before!=after:raise RuntimeError('ORIGINAL ARCHIVE CHANGED DURING ANALYSIS')
    print('ADAPTIVE MODAL REPROCESSING COMPLETE; ZERO PLATE STEPS',round(time.perf_counter()-tick),'s',flush=True)

if __name__=='__main__':main()
