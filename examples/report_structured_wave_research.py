"""Export existing component evidence and conditional work estimates only."""
import argparse,csv,hashlib,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();src=args.input;out=args.output;out.mkdir(parents=True,exist_ok=True)
    def read(name):return json.loads((src/name).read_text())
    def save(name,data):(out/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8',newline='\n')
    def table(name,rows):
        cols=list(dict.fromkeys(k for row in rows for k in row))
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    names=['gpu/aluminum-gpu.json','gpu/aluminum-gpu-fma-off.json','hybrid/hybrid.json','hybrid/paired-hybrid.json',
        'hybrid/hybrid-fma-off.json','time/time-pzt.json','time/directional-imex.json','broadband/broadband.json','tests.json']
    manifest=[]
    for name in names:
        original=(src/name).read_bytes();dest=out/name.replace('/','-');dest.write_bytes(original.replace(b'\r\n',b'\n'))
        manifest.append(dict(source=name,file=dest.name,source_sha256=hashlib.sha256(original).hexdigest(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),text_storage='LF'))
    save('manifest.json',manifest)
    broadband=read('broadband/broadband.json');imex=read('time/directional-imex.json')['rows'];pzt=read('time/time-pzt.json')
    table('broadband-frequency-results.csv',broadband['rows']);table('broadband-stability-screens.csv',broadband['screens'])
    table('pzt-frequency-mode-results.csv',pzt['rows']);table('directional-imex-frequency-mode.csv',imex)
    table('hybrid-frequency-mode.csv',[dict(variant=c['variant'],**r) for c in read('hybrid/hybrid.json')['cases'] for r in c['fields']])
    paired=read('hybrid/paired-hybrid.json')['results'];base=np.array(paired['previous_best/total']['samples_ms']);hostbase=paired['previous_best/host']['median_ms']
    comparisons=[]
    for name in ('aligned','blocks','node','node_jump'):
        values=np.array(paired[name+'/total']['samples_ms']);saving=100*(1-values/base)
        comparisons.append(dict(variant=name,total_median_ms=float(np.median(values)),paired_reduction_median_percent=float(np.median(saving)),
            paired_reduction_minimum_percent=float(saving.min()),paired_reduction_maximum_percent=float(saving.max()),
            host_median_ms=paired[name+'/host']['median_ms'],host_speedup=hostbase/paired[name+'/host']['median_ms']))
    save('paired-performance-summary.json',comparisons)
    ratio=paired['fourth_order_two_full/total']['median_ms']/paired['previous_best/total']['median_ms']
    save('conditional-time-work.json',dict(measured_two_full_over_full_local=ratio,
        scenarios=[dict(assumed_step_ratio=q,ideal_speedup_before_extra_probes_and_setup=q/ratio,
            qualification='Requires actual full-system stability and voltage accuracy; not an approved timestep') for q in (1.1,1.5,2.,3.)]))
    old=json.loads(Path('docs/evidence/component-lts-research/element-bounds-sharp.json').read_text())
    bounds=[]
    for case in old['pzt_cases']:
        ordinary=case['sharper_element_maximum']['ordinary_lf_dt_s'];omega=2/ordinary
        bounds.append(dict(rings=case['rings'],reference_ordinary_bound_ns=ordinary*1e9,
            fourth_formal_positive_polynomial_limit_ns=np.sqrt(12)/omega*1e9,
            fourth_with_0p8_stability_margin_ns=.8*np.sqrt(12)/omega*1e9,
            fourth_monotone_branch_limit_ns=np.sqrt(6)/omega*1e9,
            fourth_with_0p8_monotone_margin_ns=.8*np.sqrt(6)/omega*1e9,
            qualification='Reuses previous representative element shapes only; actual transition shapes and coupled accuracy not certified'))
    save('conditional-stability-bounds.json',bounds)
    save('research-scope.json',dict(full_plate_simulations=0,runpod_operations=0,
        nme7393_access='Authors/publisher abstract and metadata inspected; full algorithm unavailable. Independent directional prototype is not claimed to reproduce it.',
        rejected_implementation='Exact node-centered/jump GPU variants slower; retained separately',
        timing_warning='Unpaired separate-build exploratory timing overstates gains; warmed shared-system alternating comparisons are primary',
        method_limits='Fourth-order one-kernel identity requires fixed linear lossless A and A-polynomial time update; cannot be transplanted to noncommuting LTS polynomials unchanged'))
    os.environ['MPLCONFIGDIR']=str((src/'matplotlib-cache').resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    labels=['Previous best','Aligned exact','Refined blocks only','Node rows','Node + jumps']
    keys=['previous_best/total','aligned/total','blocks/total','node/total','node_jump/total']
    values=[paired[k]['median_ms'] for k in keys]
    low=[values[i]-min(paired[k]['samples_ms']) for i,k in enumerate(keys)];high=[max(paired[k]['samples_ms'])-values[i] for i,k in enumerate(keys)]
    axes[0].barh(labels,values,xerr=[low,high],color=['.6','#3b9676','#5ca5be','#bf9366','#bf9366'])
    axes[0].invert_yaxis();axes[0].set(xlabel='Full + local action pair (ms)',title='Paired small-component GPU measurements')
    hs=sorted({r['H_ns'] for r in broadband['rows']})
    axes[1].semilogy(hs,[max(r['raw_l2_error_percent'] for r in broadband['rows'] if r['H_ns']==h) for h in hs],'o-')
    axes[1].axhline(1,color='black',ls='--',label='1% threshold');axes[1].set(xlabel='Fourth-order step (ns)',ylabel='Worst raw voltage L2 difference (%)',title='531-DOF bonded component; not plate certification')
    axes[1].legend();axes[1].grid(alpha=.2);fig.savefig(out/'paired-performance-and-time-accuracy.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for method,label in [('leapfrog','Ordinary leapfrog'),('fourth_order','Fourth-order'),('directional_imex','Independent directional prototype')]:
        rows=[r for r in imex if r['method']==method and r['mode']=='A0' and abs(r['H_ns']-9.4)<1e-6 and r['stable']]
        ax.semilogy([r['frequency_hz']/1000 for r in rows],[abs(r['phase_drift_deg_over_350us']) for r in rows],'o-',label=label)
    ax.set(xlabel='Frequency (kHz)',ylabel='Absolute phase drift over 350 us (degrees)',title='Uniform Q5 SAFE A0; H=9.4 ns; no PZT');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(out/'directional-phase.png',dpi=160);plt.close(fig)
    waves=np.load(src/'broadband/broadband-waveforms.npz');key='24.8';t=waves[key+'_t']*1e6;a=waves[key+'_optimized'];b=waves[key+'_reference']
    fig,axes=plt.subplots(2,1,figsize=(8,5),layout='constrained')
    axes[0].plot(t,b,label='Exact continuous component');axes[0].plot(t,a,'--',label='Fourth-order + auxiliary probe')
    axes[0].set(ylabel='Voltage (V)',title='150 kHz, small bonded model, H=24.8 ns');axes[0].legend(fontsize=8)
    axes[1].plot(t,a-b);axes[1].set(xlabel='Time (us)',ylabel='Voltage difference (V)')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(out/'broadband-waveform.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
