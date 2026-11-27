"""Export existing component evidence and plots; no numerical simulations."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();src=args.input;out=args.output
    out.mkdir(parents=True,exist_ok=True)
    def read(name):return json.loads((src/name).read_text())
    def save(name,value):
        (out/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8',newline='\n')
    def csvrows(name,rows):
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with (out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    names=['element-bounds-sharp.json','coupled-lts.json','workload.json','cms.json',
           'cms-final/cms.json','holdout/cms.json','cms-startup-transient.json','cms-charge.json',
           'cms-resource-forecast.json','gpu-final/gpu-operators.json','gpu-complete/gpu-operators.json',
           'unit-tests.json']
    manifest=[]
    for name in names:
        dest=out/name.replace('/','-');source_bytes=(src/name).read_bytes()
        dest.write_bytes(source_bytes.replace(b'\r\n',b'\n'))
        manifest.append(dict(source=name,evidence_file=dest.name,source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),text_storage='LF for Git portability'))
    lts=read('coupled-lts.json');csvrows('lts-frequency-mode.csv',lts['rows']);csvrows('lts-screens.csv',lts['screens'])
    cms=[]
    for name in ['cms.json','cms-final/cms.json','holdout/cms.json']:
        cms.extend(dict(study=name,**row) for row in read(name)['rows'])
    csvrows('cms-frequency-mode.csv',cms)
    summary=[]
    for name in ['cms.json','cms-final/cms.json','holdout/cms.json']:
        data=read(name)
        for model in data['metadata']:
            rows=[r for r in data['rows'] if r['model']==model['model']]
            summary.append(dict(study=name,**model,**{
                'maximum_'+key:max(abs(r[key]) for r in rows) for key in
                ['voltage_error_percent','transient_raw_l2_error_percent','interface_reaction_l2_error_percent',
                 'reconstructed_boundary_force_error_percent','phase_difference_deg','interface_work_projection_relative']}))
    save('cms-maxima.json',summary)
    sweep=read('toy-stability.json')['rows'];holes=[]
    for ratio in (2,4,8):
        for nu in (0.,.05):
            rows=[r for r in sweep if r['ratio']==ratio and r['nu']==nu]
            failed=[r for r in rows if not r['theoretically_stable']]
            holes.append(dict(ratio=ratio,nu=nu,samples=len(rows),unstable_samples=len(failed),
                first_unstable_H_s=min((r['H_s'] for r in failed),default=None),
                last_unstable_H_s=max((r['H_s'] for r in failed),default=None)))
    save('toy-instability-summary.json',holes)
    save('input-manifest.json',manifest)
    os.environ['MPLCONFIGDIR']=str((src/'matplotlib-cache').resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ratio,nu in [(2,0.),(4,0.),(2,.05)]:
        settings=sorted({r['H_ns'] for r in lts['rows'] if r['ratio']==ratio and r['nu']==nu})
        values=[max(r['raw_l2_error_percent'] for r in lts['rows'] if (r['H_ns'],r['ratio'],r['nu'])==(h,ratio,nu)) for h in settings]
        axes[0].plot(settings,values,'o-',label=f'p={ratio}, nu={nu}')
    axes[0].axhline(1,color='black',ls='--',label='1% threshold')
    axes[0].set(xlabel='Coarse step H (ns)',ylabel='Worst voltage waveform L2 error (%)',title='Small bonded model, 350 us')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    for nu in (0.,.05):
        rows=[r for r in sweep if r['ratio']==4 and r['nu']==nu]
        axes[1].plot([r['H_s'] for r in rows],[r['maximum_scaled_eigenvalue'] for r in rows],label=f'p=4, nu={nu}')
    axes[1].axhline(4,color='black',ls='--');axes[1].set(xlim=(.14,.17),ylim=(3.72,4.025),xlabel='H (s, toy model only)',ylabel='Maximum eigenvalue of B (unstable above 4)',title='Narrow instability interval')
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2);fig.savefig(out/'lts-accuracy-stability.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    choices=[r for r in summary if r['study'] in ['cms.json','cms-final/cms.json'] and r['model']!='q2xy-q1z']
    labels=[r['model'].replace('cb-','').replace('port1','port').replace('inertia','I').replace('mass1','M') for r in choices]
    for key,label in [('voltage_error_percent','Voltage'),('transient_raw_l2_error_percent','Pulse waveform'),('reconstructed_boundary_force_error_percent','Physical contact force')]:
        ax.plot(range(len(choices)),[r['maximum_'+key] for r in choices],'o-',label=label)
    ax.set_xticks(range(len(choices)),labels,rotation=35,ha='right');ax.set(yscale='log',ylabel='Worst error (%)',title='Isolated PZT component reduction; no plate simulation')
    ax.axhline(1,color='black',ls='--',label='1% threshold');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'cms-accuracy.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
