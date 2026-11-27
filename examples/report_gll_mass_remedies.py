"""Collect completed component evidence, tables and scientific plots only."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--source',type=Path,default=Path('outputs/gll-mass-remedies'))
    p.add_argument('--destination',type=Path,default=Path('docs/evidence/gll-mass-remedies'));args=p.parse_args()
    source=args.source;dest=args.destination;dest.mkdir(parents=True,exist_ok=True)
    inputs={'analytical.json':'analytical.json','startup-host4.json':'diagnosed/startup.json',
        'startup-host16.json':'diagnosed/startup-host16.json','harmonic-six.json':'harmonic-final/harmonic-r6.json',
        'harmonic-eight.json':'harmonic-final/harmonic-r8.json','temporal.json':'temporal-final/temporal.json',
        'gpu-six.json':'final-gpu/gpu-mass-r6.json','gpu-eight.json':'final-gpu/gpu-mass-r8.json',
        'gpu-modes-six.json':'mode-checks/gpu-mass-r6.json','gpu-modes-eight.json':'mode-checks/gpu-mass-r8.json',
        'profile.json':'profile/gpu-mass-r6.json','before-sha256.json':'before-sha256.json'}
    evidence={}
    for name,relative in inputs.items():
        raw=(source/relative).read_bytes();data=raw.replace(b'\r\n',b'\n');(dest/name).write_bytes(data)
        evidence[name]=dict(source=relative,source_sha256=hashlib.sha256(raw).hexdigest(),sha256=hashlib.sha256(data).hexdigest())
    def read(name):return json.loads((dest/name).read_text())
    def csv_file(name,rows):
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (dest/name).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    harmonic=[r for name in ('harmonic-six.json','harmonic-eight.json') for r in read(name)['rows']]
    csv_file('harmonic.csv',harmonic)
    windows=[];z=np.load(source/'temporal-final/temporal-waveforms.npz')
    for r in read('temporal.json')['rows']:
        q=dict(r);f=r['frequency_hz'];j=0 if r['mode']=='S0' else 1;t=z[f't_{f}'];v=z[f"{r['variant']}_{f}_v"][:,j];ref=z[f'consistent_{f}_v'][:,j]
        for label,lo,hi in [('first_quarter_cycle',0,.25/f),('first_cycle',0,1/f),('middle_pulse',1/f,4/f)]:
            mask=(t>=lo)&(t<=hi);q[label+'_error_percent']=100*float(np.linalg.norm(v[mask]-ref[mask])/max(np.linalg.norm(ref[mask]),1e-300))
        windows.append(q)
    csv_file('temporal.csv',windows)
    startup=[]
    for cells in (4,16):
        for c in read(f'startup-host{cells}.json')['cases']:
            for r in c['rows']:startup.append(dict(host_cells_target=cells,**r))
    csv_file('startup.csv',startup)
    timings=[]
    for rings,label in [(6,'six'),(8,'eight')]:
        rows=read(f'gpu-{label}.json')['rows'];baseline=rows[0]['mass_inverse_ms']
        for r in rows:
            timings.append(dict(rings=rings,variant=r['variant'],milliseconds=r['mass_inverse_ms'],
                speedup_vs_previous_exact_mass=baseline/r['mass_inverse_ms'],cpu_relative_error=r['cpu_relative_error'],
                graph_relative_error=r['graph_relative_error'],pool_used_mib=r['pool_used_mib']))
    csv_file('timings.csv',timings)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,layout='constrained')
    f=300000;t=z[f't_{f}'];ref=z[f'consistent_{f}_v'][:,1]
    for label,title,color in [('consistent','Consistent','#333333'),('gll','GLL','#dc7a16'),('xy_half_consistent_z_consistent','50/50 in-plane + consistent thickness','#00876c')]:
        v=z[f'{label}_{f}_v'][:,1];axes[0].plot(t*1e6,v,label=title,color=color,lw=1.2)
        if label!='consistent':axes[1].plot(t*1e6,(v-ref)*1e6,label=title,color=color,lw=1.1)
    for ax in axes:ax.axvline(5/f*1e6,color='#888888',ls=':',lw=.8);ax.grid(alpha=.2)
    axes[0].set(title='Small isolated receiver: A0 base motion at 300 kHz, five-cycle pulse',ylabel='Voltage (V)')
    axes[1].set(xlabel='Time (microseconds)',ylabel='Difference from consistent (microvolts)')
    axes[0].legend(fontsize=8,loc='upper right');axes[1].legend(fontsize=8,loc='upper right')
    fig.savefig(dest/'receiver-waveforms.png',dpi=150);fig.savefig(dest/'receiver-waveforms.svg');plt.close(fig)
    labels=['Previous exact\ncondensed LU','Exact with parallel\ninterface reduction','Full GLL','Diagonal XY,\nconsistent thickness','50/50 XY blend,\nconsistent thickness']
    variants=['condensed_lu','condensed_warp','gll_direct','xy_gll_z_consistent','xy_half_consistent_z_consistent']
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');x=np.arange(len(labels))
    for shift,rings,color in [(-.18,6,'#0072b2'),(.18,8,'#56b4e9')]:
        values=[next(r['milliseconds'] for r in timings if r['rings']==rings and r['variant']==label) for label in variants]
        ax.bar(x+shift,values,.34,label=f'{rings} rings',color=color)
    ax.set_xticks(x,labels,fontsize=8);ax.set(ylabel='Milliseconds per mass inverse',title='Local GPU component timings; full simulations were not run')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(dest/'mass-runtime.png',dpi=150);fig.savefig(dest/'mass-runtime.svg');plt.close(fig)
    # Matplotlib emits trailing spaces in multi-line SVG paths; remove only
    # line-end whitespace, preserving path separators and plotted data.
    for path in dest.glob('*.svg'):
        path.write_bytes(('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n').encode('utf-8'))
    before=read('before-sha256.json');root=Path(__file__).resolve().parents[1]
    changed=[name for name,h in before.items() if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h]
    if changed:raise ArithmeticError(changed)
    verification=dict(existing_files_checked=len(before),changed_existing_files=changed,files=evidence,
        full_plate_simulations=0,runpod_actions=0,precision='FP64',waveforms_npz=str(source/'temporal-final/temporal-waveforms.npz'),
        cpu_tests=json.loads((source/'cpu-tests.json').read_text()))
    (dest/'verification.json').write_bytes(json.dumps(verification,indent=2).encode())
    print(json.dumps(dict(existing_files_checked=len(before),changed_existing_files=changed,evidence_folder=str(dest))))
if __name__=='__main__':main()
