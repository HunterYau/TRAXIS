"""Export independent component evidence and measured/projection distinctions."""
import argparse,csv,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT
from examples.qualify_defect_methods import load
from traxis.defect_method_qualification import waveform,difference


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    spatial=json.loads((out/'spatial-summary.json').read_bytes())['candidates']
    temporal=json.loads((out/'temporal-summary.json').read_bytes())['candidates']
    retimed={r['name']:r for r in json.loads((out/'retimed-summary.json').read_bytes())['rows']}
    gpu=json.loads((out/'gpu-summary.json').read_bytes())
    device={(r['geometry'],r['name']):r for r in gpu['rows']}
    baseline={g:device[g,'exact']['lf2'] for g in ('intact','recessed')}
    flat=[]
    for collection in (spatial,temporal):
        for r in collection:
            for row in r['rows']:flat.append(dict(configuration=r['name'],**{k:v for k,v in row.items() if not isinstance(v,(dict,list))}))
    for v in retimed.values():
        r=v['winner']
        if r is not None:
            for row in r['complete']['rows']:flat.append(dict(configuration=v['name']+'-retimed',**{k:v for k,v in row.items() if not isinstance(v,(dict,list))}))
    with (out/'all-frequency-errors.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    rows=[]
    for r in temporal:
        if not r['preferred_pass'] or r['method']=='lf2':continue
        if r['name'] not in device['intact','exact']['time_methods']:continue
        performance={}
        for g in baseline:
            d=device[g,'exact']['time_methods'][r['name']];b=baseline[g]
            performance[g]=dict(measured_execution_speedup=b['ms_per_simulated_us']/d['ms_per_simulated_us'],
                measured_gpu=d,reference_gpu=b,
                projected_350us_execution_s=d['step_median_s']*350e-6/d['H_s'],
                projected_350us_reference_s=b['step_median_s']*350e-6/b['H_s'])
        rows.append(dict(name=r['name'],family=r['method'],H_ns=r['H_s']*1e9,
            error_percent=r['worst_percent'],upper_percent=r['worst_upper_percent'],
            error_scope='350-us bounded coupon, total and defect difference, continuous reference',
            per_geometry=performance,stability=r['stability'],preferred_pass=True))
    for r in spatial:
        name=r['name'];v=retimed.get(name,{}).get('winner')
        if v is None:continue
        performance={}
        for g in baseline:
            d=device[g,name]['retimed_lf2'];b=baseline[g]
            init=device[g,name]['host_setup_s']+d['device_setup_capture_s']
            reference_init=device[g,'exact']['host_setup_s']+b['device_setup_capture_s']
            cold=json.loads((out/f'{g}-{name}.json').read_bytes())['preprocessing_s']
            exec_s=d['step_median_s']*350e-6/d['H_s'];ref_s=b['step_median_s']*350e-6/b['H_s']
            performance[g]=dict(measured_execution_speedup=b['ms_per_simulated_us']/d['ms_per_simulated_us'],
                measured_same_step_speedup=b['step_median_s']/device[g,name]['lf2']['step_median_s'],
                measured_gpu=d,reference_gpu=b,measured_cached_setup_s=init,measured_cold_host_setup_s=cold,
                projected_350us_execution_s=exec_s,projected_350us_reference_s=ref_s,
                projected_350us_setup_inclusive_speedup=(ref_s+reference_init)/(exec_s+init),
                memory=device[g,name]['host_memory'])
        rows.append(dict(name=name,family='pzt' if name.startswith('pzt') else 'thickness',
            H_ns=v['H_s']*1e9,error_percent=v['complete']['worst_percent'],
            upper_percent=v['complete']['worst_upper_percent'],triangle_upper_percent=v['triangle_upper_percent'],
            preferred_pass=v['triangle_upper_percent']<.1,
            error_scope='350-us bounded coupon, spatial PLUS LF2 temporal error',per_geometry=performance,
            stability=v['stability']))
    def speed(r):return min(g['measured_execution_speedup'] for g in r['per_geometry'].values())
    best={}
    for family in ('fourth','cheb4','pzt','thickness'):
        pool=[r for r in rows if r['family']==family and r['preferred_pass']]
        best[family]=max(pool,key=speed) if pool else None
    original=json.loads((out/'original-sha256.json').read_bytes())
    changed=[p for p,h in original.items() if not (ROOT/p).is_file() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed:raise ArithmeticError(('Original tracked files changed',changed))
    preservation=dict(original_tracked_files=len(original),changed_original_files=changed,
        git_diff=subprocess.check_output(['git','-c','safe.directory=*','diff','--stat'],cwd=ROOT,text=True),
        head=subprocess.check_output(['git','-c','safe.directory=*','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    report=dict(candidates=rows,selected=best,preservation=preservation,hardware=gpu['hardware'],
        qualification_scope='6-mm component, not full plate or frozen fine-mesh certification',
        reference='Original 3-D consistent-mass/electrical equations on the SAME component mesh; every mechanical eigenmode',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        warning='Per-step/per-us measurements are real; 350-us runtime and full-system benefits are projections')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Explicitly labeled visual sampling; L2 acceptance above uses analytic
    # all-mode/bounded integrals, never these plotting samples.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    times=np.linspace(0,100e-6,5001);ref={g:load(out/f'{g}-exact.npz') for g in baseline}
    fig,axes=plt.subplots(4,1,figsize=(10,10),sharex=True)
    for ax,(family,r) in zip(axes,best.items()):
        if r is None:continue
        suffix=r['name']+'-retimed' if family in ('pzt','thickness') else r['name']
        cand={g:load(out/f'{g}-{suffix}.npz') for g in baseline}
        x=difference(ref['intact'][200000,'S0'],ref['recessed'][200000,'S0'])
        y=difference(cand['intact'][200000,'S0'],cand['recessed'][200000,'S0'])
        vx=waveform(x,times);vy=waveform(y,times)
        ax.plot(times*1e6,vx.real,label='Exact reference',lw=1)
        ax.plot(times*1e6,vy.real,'--',label=r['name'],lw=.8)
        ax.set_ylabel('Voltage (V)');ax.set_title(f'{family}: 200 kHz S0 defect-induced voltage; unfitted real part')
        ax.legend(loc='upper right');ax.grid(alpha=.2)
    axes[-1].set_xlabel('Time (microseconds)');fig.tight_layout();fig.savefig(out/'selected-waveforms.png',dpi=160);plt.close(fig)
    print(json.dumps({k:dict(name=r['name'],error_percent=r['error_percent'],upper_percent=r['upper_percent'],
        speedups={g:v['measured_execution_speedup'] for g,v in r['per_geometry'].items()}) for k,r in best.items() if r},indent=2))


if __name__=='__main__':main()
