"""Collect completed component research; no simulations or external operations."""
import argparse,csv,hashlib,json,math,os
from pathlib import Path
import numpy as np
from numpy.polynomial import Chebyshev


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();src=args.input;out=args.output;out.mkdir(parents=True,exist_ok=True)
    def read(name):return json.loads((src/name).read_text())
    def save(name,data):(out/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8',newline='\n')
    def csvfile(name,rows):
        cols=list(dict.fromkeys(k for r in rows for k in r))
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader();w.writerows(rows)
    names=['component/component.json','component/toy.json','matched/matched.json','cheb4/cheb4.json','cheb4-extended/cheb4.json','cheb4-boundary/cheb4.json','gpu/gpu-cost.json','gpu/gpu-cost-first.json','gpu/gpu-cost-second.json','gpu/gpu-initialization.json','checks/checks.json','tests.json']
    manifest=[]
    for name in names:
        data=(src/name).read_bytes().replace(b'\r\n',b'\n');target=name.replace('/','-');(out/target).write_bytes(data)
        manifest.append(dict(file=target,source=name,sha256=hashlib.sha256(data).hexdigest()))
    save('manifest.json',manifest)
    matched=read('matched/matched.json');cheb=read('cheb4/cheb4.json');extended=read('cheb4-extended/cheb4.json');gpu=read('gpu/gpu-cost.json')['results']
    csvfile('matched-frequency-results.csv',matched['rows']);csvfile('chebyshev-frequency-results.csv',cheb['rows']+extended['rows'])
    csvfile('boundary-frequency-mode-results.csv',read('component/component.json')['boundary_rows']+cheb['boundary_rows']+read('cheb4-boundary/cheb4.json')['boundary_rows'])
    candidates=[]
    for r in matched['cases']:
        key=f"{r['method']}-p{r['ratio']}";candidates.append(dict(r,cost_key=key,group=key))
    for r in cheb['cases']+extended['cases']:
        if r['nu']!=.05:continue
        key=f"cheb4-s{r['stages']}";candidates.append(dict(r,cost_key=key,group=key))
    # Do not cherry-pick a passing candidate above an earlier observed failure.
    failures={}
    for r in candidates:
        if not r['stable']:failures[r['group']]=min(failures.get(r['group'],float('inf')),r['H_ns'])
    for r in candidates:
        r['excluded_above_observed_failure']=r['H_ns']>=failures.get(r['group'],float('inf'))
        r['step_cost_ms']=gpu[r['cost_key']]['median_ms']
        r['estimated_ms_per_simulated_us']=r['step_cost_ms']/(r['H_ns']*.001)
    csvfile('candidate-costs-and-stability.csv',candidates)
    matched_rows=[]
    for threshold in (1.,.1,.01,.001):
        for family in ('lf2','me4','cheb4'):
            accepted=[r for r in candidates if r['method']==family and r['stable'] and not r['excluded_above_observed_failure'] and r['worst_raw_error_percent']<=threshold]
            best=min(accepted,key=lambda r:r['estimated_ms_per_simulated_us']) if accepted else None
            matched_rows.append(dict(threshold_percent=threshold,family=family,selection=best,
                qualification='Cheapest tested grid member, not continuous optimum. Accuracy on 531 DOFs; GPU step cost from distinct 90900 DOF snapshot fixture. Not measured production runtime.'))
    save('matched-cost-selection.json',matched_rows)
    init={r['stages']:r['median_ms'] for r in read('gpu/gpu-initialization.json')['source_initialization']}
    save('amortized-initialization-cost.json',dict(recording_us=350,measured_source_initialization_ms=init,
        source_initialization_ms_per_simulated_us={k:v/350 for k,v in init.items()},
        plain4_step_plus_source_ms_per_us=gpu['me4-p1']['median_ms']/.0564+init[2]/350,
        cheb4_step_plus_source_ms_per_us=gpu['cheb4-s3']['median_ms']/.094+init[3]/350,
        qualification='Excludes common assembly/factorization and method-specific graph/certificate/postprocessing. End-to-end production setup not measured.'))
    csvfile('matched-cost-selection.csv',[dict(threshold_percent=r['threshold_percent'],family=r['family'],label=(r['selection'] or {}).get('label'),H_ns=(r['selection'] or {}).get('H_ns'),
        raw_error_percent=(r['selection'] or {}).get('worst_raw_error_percent'),estimated_ms_per_simulated_us=(r['selection'] or {}).get('estimated_ms_per_simulated_us')) for r in matched_rows])
    bounds=[];ordinary=7.785921
    for s in (2,3,4,6):
        nu=.05;T=Chebyshev.basis(s);delta=1+nu/s**2;omega=6*T.deriv(2)(delta)/T.deriv()(delta);amp=omega*T(delta)/T.deriv()(delta)
        xmax=omega*(delta+1);mono=omega*(delta-np.cos(np.pi/s))
        cost=gpu['me4-p1' if s==2 else f'cheb4-s{s}']['median_ms']
        bounds.append(dict(stages=s,nu=nu,scalar_uniform_interval_end=float(xmax),maximum_filter_on_interval=float(amp*(1+1/T(delta))),
            scalar_fine_region_ceiling_ns=float(np.sqrt(xmax)/2*ordinary),monotone_scalar_ceiling_ns=float(np.sqrt(mono)/2*ordinary),
            stability_ceiling_speedup_vs_global4=float(np.sqrt(xmax/12)*gpu['me4-p1']['median_ms']/cost),
            monotone_ceiling_speedup_vs_global4=float(np.sqrt(mono/6)*gpu['me4-p1']['median_ms']/cost),
            qualification='Scalar fine-region guides only, not coupled production certificates. s=6 scalar interval exceeds existing 3.8 margin.'))
    save('conditional-regional-bounds.json',bounds)
    save('scope-and-cost-limits.json',dict(full_plate_simulations=0,runpod_operations=0,preliminary_full_system_solves=0,
        separate_fixtures='531-DOF accuracy, 90900-DOF fixed-input GPU snapshots; division by H is a conditional cost projection',
        source_lifting_initialization='3 full + 3*(stages-2) local actions, plus vectors; separately timed in gpu-cost.json',
        source_lifting_storage='Two additional source vectors and direct receiver/source scalar products; no extra propagation or static inverse',
        consistency='Discrete central source curvature retains order four; differs from analytic source derivative at finite H, measured independently',
        stability='Complete bounded component spectra per candidate, existing 3.8 upper margin; no interval certificate between sampled candidates',
        production='Existing integrators, settings, precision, physical model and all prior files unchanged'))
    os.environ['MPLCONFIGDIR']=str((src/'matplotlib-cache').resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    colors=dict(lf2='#ae744a',me4='#3579ae',cheb4='#318763')
    for family in colors:
        good=[r for r in candidates if r['method']==family and r['stable'] and not r['excluded_above_observed_failure']]
        ax.scatter([r['worst_raw_error_percent'] for r in good],[r['estimated_ms_per_simulated_us'] for r in good],label=family,color=colors[family])
    ax.set(xscale='log',yscale='log',xlabel='Worst raw voltage L2 error (%) in small component',ylabel='Projected GPU ms per simulated microsecond',title='Accuracy-matched work: measured step costs, component accuracy')
    ax.legend();ax.grid(alpha=.2);fig.savefig(out/'accuracy-cost.png',dpi=150);plt.close(fig)
    rows=extended['rows'];fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for r in rows:
        if r['stages']==3 and r['H_ns']==94.:
            ax.plot([float(k) for k in r['cumulative_raw_error_percent']],list(r['cumulative_raw_error_percent'].values()),'-o',label=f"{r['frequency_hz']/1000:g} kHz")
    ax.set(xlabel='Recording duration (microseconds)',ylabel='Cumulative raw voltage L2 error (%)',title='Chebyshev fourth-order local filter, degree 3, 94 ns: component only')
    ax.legend(ncol=3);ax.grid(alpha=.2);fig.savefig(out/'cumulative-error.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
