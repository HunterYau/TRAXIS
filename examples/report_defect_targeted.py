"""Archive measured local evidence and transparent conditional work forecasts."""
import argparse,json,hashlib,csv,shutil,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--input',type=Path,default=ROOT/'outputs/defect-targeted-performance/run-001');ap.add_argument('--output',type=Path,default=ROOT/'docs/evidence/defect-targeted-performance');a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    copies={'scaling/profile.json':'fsai-and-scaling.json','scaling/bandwidth.json':'local-bandwidth.json','controlled-full/qualification.json':'controlled-inverse.json','controlled-fused/qualification.json':'fused-row-kernels.json','controlled-half/qualification.json':'symmetry-gpu.json','symmetry-cpu.json':'symmetry-cpu.json','pzt-enrichment/qualification.json':'pzt-enrichment.json','timestep-origins/audit.json':'stability-origins.json','transient-full/summary.json':'waveforms-1e8.json','transient-full/timings.json':'timings-1e8.json','transient-conservative/summary.json':'waveforms-1e10.json','transient-conservative/timings.json':'timings-1e10.json','fine-contact/qualification.json':'fine-contact.json','recording/qualification.json':'recording-recovery.json'}
    for source,dest in copies.items():shutil.copyfile(a.input/source,a.output/dest)
    shutil.copyfile(a.input/'scheduler-preflight/qualification.json',a.output/'scheduler-preflight.json')
    d=json.loads((a.input/'controlled-full/qualification.json').read_bytes());old=json.loads((a.input/'scaling/size-4.json').read_bytes());work=old['baseline_mass_work'];rows=[]
    for r in d['rows']:
        for v in r['variants']:rows.append(dict(dofs=r['n'],tolerance=v['tolerance'],operator_ms=v['complete']['seconds']*1000,mass_ms=v['mass']['seconds']*1000,mechanical_ms=v['mechanical']['seconds']*1000,electrical_ms=v['electrical']['seconds']*1000,paired_static_speedup=r['variants'][0]['complete']['seconds']/v['complete']['seconds'],static_error=v['action_relative_error'],host_rss_bytes=v['host_rss_bytes'],device_live_bytes=v['device_live_bytes']))
    with (a.output/'component-performance.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    roofs=[]
    for v in d['rows'][-1]['variants']:
        factors=v['report']['mass']['groups'][0]['inner_factors'];matrix_bytes=flops=0
        for r,factor in zip(work,factors):
            if 'nnz' not in r:continue
            k=factor['fixed_applications'];nnzsum=sum(n*c for n,c in zip(r['nnz'],[k-1,k]));matrix_bytes+=12*nnzsum;flops+=2*r['nrhs']*nnzsum
        roofs.append(dict(tolerance=v['tolerance'],minimum_streamed_matrix_bytes=matrix_bytes,matvec_flops=flops,measured_matrix_bytes_per_second=matrix_bytes/v['mass']['seconds'],scope='Only repeated sparse mass arrays; excludes gather/cache misses, lifts, dense leaves and electrical/mechanical traffic'))
    (a.output/'sparse-work.json').write_text(json.dumps(roofs,indent=2)+'\n')
    # Cumulative direct comparison to the saved original LF2 component.
    from scipy.interpolate import CubicSpline
    from scipy.signal import hilbert
    metrics=[];oldroot=ROOT/'outputs/defect-acceleration-v2/run-001/full-duration-components'
    for f in range(50000,300001,50000):
        ref={};pred={}
        for tag in ('intact','defective'):
            with np.load(oldroot/(tag+'-reference')/f'{f//1000}khz/waveforms.npz') as z:ref[tag]={k:z[k].copy() for k in ('time_s','voltage_v','driven_charge_c')}
            with np.load(a.input/'transient-conservative'/tag/f'{f//1000}khz/waveforms.npz') as z:pred[tag]={k:z[k].copy() for k in ('time_s','voltage_v','driven_charge_c')}
        for tag in ('intact','defective','defect-induced'):
            def get(bank,key):return bank['defective'][key]-bank['intact'][key] if tag=='defect-induced' else bank[tag][key]
            t=ref['intact']['time_s'];pt=pred['intact']['time_s'];x=get(ref,'voltage_v')[:,1];y=CubicSpline(pt,get(pred,'voltage_v')[:,1])(t);qx=get(ref,'driven_charge_c');qy=CubicSpline(pt,get(pred,'driven_charge_c'))(t);ex=abs(hilbert(x));ey=abs(hilbert(y));rel=lambda p,q:100*float(np.linalg.norm(p-q)/np.linalg.norm(q));metrics.append(dict(frequency_hz=f,observable=tag,voltage_l2_percent=rel(y,x),envelope_l2_percent=rel(ey,ex),pearson=float(np.corrcoef(x,y)[0,1]),driven_charge_l2_percent=rel(qy,qx)))
    (a.output/'cumulative-vs-original-lf2.json').write_text(json.dumps(dict(rows=metrics,comparison='Cubic spline onto saved LF2 time grid; no phase/time/amplitude fitting; independent 150x50-mm component',worst_percent=max(max(r['voltage_l2_percent'],r['driven_charge_l2_percent']) for r in metrics)),indent=2)+'\n')
    # Work model: count full action evaluations and stream traffic, plus
    # observed changing-state performance. No claim of measured H100 rates.
    target=[];n4=d['rows'][-1];selected=n4['variants'][2];ref_time=n4['variants'][0]['complete']['seconds'];rate=selected['complete']['seconds']/ref_time
    for name,n in [('coarse',1309857),('fine',4114125)]:
        scale=n/143937;local_equivalent=selected['complete']['seconds']*scale;streamed=roofs[2]['minimum_streamed_matrix_bytes']*scale
        # Allow 15% additional domain-size loss and 35% adverse sparse fill.
        scenarios={key:local_equivalent*117600/speed*size_factor/60 for key,speed,size_factor in [('optimistic',4.5,1.),('realistic',3.,1.15),('conservative',1.5,1.35)]}
        target.append(dict(mesh=name,dofs=n,operator_actions=117600,measured_n4_static_action_s=selected['complete']['seconds'],local_linear_action_s=local_equivalent,conditional_propagation_min=scenarios,projected_mass_matrix_bytes_per_action=streamed,H100_peak_2TB_s_matrix_only_floor_ms=streamed/2e12*1000,target_40min_max_whole_action_ms=2400/117600*1000))
    forecast=dict(rows=target,combined_initialization_and_stability_min=dict(optimistic=12,realistic=30,conservative=65),combined_recording_reconstruction_post_min=dict(optimistic=14,realistic=26,conservative=53),qualifier='Conditional forecasts, not H100 measurements. Multi-size component timings, explicit action counts, sparse matrix traffic floors and size penalties; no multiplication of independent speedups. Additional bulk fill, effective bandwidth and CPU performance unknown.')
    forecast['complete_study_h']={s:(sum(r['conditional_propagation_min'][s] for r in target)+forecast['combined_initialization_and_stability_min'][s]+forecast['combined_recording_reconstruction_post_min'][s])/60 for s in ('optimistic','realistic','conservative')};(a.output/'forecast.json').write_text(json.dumps(forecast,indent=2)+'\n')
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    before=json.loads((a.input/'before-sha256.json').read_bytes());changed=[p for p,h in before.items() if not (ROOT/p).exists() or digest(ROOT/p)!=h]
    registry=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes());archives=registry['reference_archives']+json.loads((ROOT/'docs/evidence/defect-independent-method-qualification/manifest.json').read_bytes())['frozen_modal_archives'];frozen=[dict(path=r['path'],matches=digest(ROOT/r['path'])==r['sha256']) for r in archives]
    receipt=dict(preexisting_files_checked=len(before),changed=changed,all_preexisting_files_unchanged=not changed,frozen_archives=frozen,original_solver_and_LTS_unchanged=not changed,full_plate_simulations=0,runpod_operations=0,local_branch='research/defect-targeted-performance',fallback_commit='54a25d9');(a.output/'preservation.json').write_text(json.dumps(receipt,indent=2)+'\n');shutil.copyfile(a.input/'before-sha256.json',a.output/'before-sha256.json')
    if changed or not all(r['matches'] for r in frozen):raise ArithmeticError('Original/frozen work changed')
    print('Archived',len(copies),'reports; all',len(before),'pre-existing files unchanged;',len(frozen),'frozen archives match')

if __name__=='__main__':main()
