"""Acceptance tables for saved component data. No solves or RunPod access."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT,FREQUENCIES,save
from examples.defect_transfer_summary import voltage

CANDIDATE='aluminum-thickness10um-defect-floor5um-deep16'
REFERENCES=['defect-floor5um-deep16','defect-floor2p5um-deep16','defect-floor2p5um-deep12-angular4']


def pair(root,name,f,mode):
    i=voltage(root/'candidates'/name,f,mode);d=voltage(root/'defect-candidates'/name,f,mode)
    return i,d,d-i


def compare(root,candidate,reference):
    rows=[]
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            a=pair(root,candidate,f,mode);b=pair(root,reference,f,mode)
            rows.append(dict(candidate=candidate,reference=reference,frequency_hz=f,mode=mode,
                intact_voltage_v=a[0],recessed_voltage_v=a[1],defect_difference_v=a[2],
                reference_intact_voltage_v=b[0],reference_recessed_voltage_v=b[1],reference_defect_difference_v=b[2],
                intact_percent=float(100*abs(a[0]-b[0])/max(abs(b[0]),1e-30)),
                recessed_percent=float(100*abs(a[1]-b[1])/max(abs(b[1]),1e-30)),
                defect_difference_percent=float(100*abs(a[2]-b[2])/max(abs(b[2]),1e-30)),
                defect_difference_absolute_v=float(abs(a[2]-b[2])),
                reference_difference_to_intact_ratio=float(abs(b[2])/max(abs(b[0]),1e-30))))
    return rows


def plot_summary(root,table,label=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields=json.loads((root/f'{label}resolved-field-summary-q6.json').read_text())['results']
    fig,axes=plt.subplots(2,2,figsize=(11,7.5));x=np.array(FREQUENCIES)/1000
    for mode,color in (('S0','tab:blue'),('A0','tab:orange')):
        for metric,style in (('intact_percent','-'),('recessed_percent','--')):
            axes[0,0].plot(x,[r[f'{mode}_{metric}'] for r in table],style,color=color,marker='o',label=f'{mode} {metric.split("_")[0]}')
        axes[0,1].plot(x,[r[f'{mode}_defect_difference_percent'] for r in table],'-o',color=color,label=mode)
    for body,color in (('pzt','tab:purple'),('host','tab:green')):
        values=np.max(np.array([r['strain_relative_percent'] for r in fields if r['body']==body]).reshape(2,6,2),axis=(0,2))
        axes[1,0].plot(x,values,'-o',color=color,label='PZT' if body=='pzt' else 'Aluminum under contact')
    edge_path=root/'frozen-edge-field-check.json'
    if edge_path.exists():
        edge=json.loads(edge_path.read_text())['results']
        values=np.max(np.array([r['strain_relative_percent'] for r in edge if r['body']=='pzt']).reshape(2,6,2),axis=(0,2))
        axes[1,0].plot(x,values,'--s',color='firebrick',label='Finer edge control (even only)')
    for ax,title in ((axes[0,0],'Total voltage: worst over reference envelope'),(axes[0,1],'Defect-induced voltage: worst over envelope'),(axes[1,0],'Strain: matched fields and separate edge control')):
        ax.axhline(1,color='firebrick',ls=':',label='1% threshold');ax.set_title(title,fontsize=10);ax.set_xlabel('Frequency (kHz)');ax.set_ylabel('Relative difference (%)');ax.set_xticks(x);ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_ylim(bottom=0)
    ax=axes[1,1]
    for offset,scope,color in ((-.18,'intact','tab:blue'),(.18,'recessed','tab:orange')):
        row=next(r for r in fields if r['body']=='pzt' and r['scope']==scope)
        q=np.array([complex(z['real'],z['imag']) for z in row['charge'][1]['signed_contributions_c'][-2]])
        ax.bar(np.arange(4)+offset,np.r_[q[:3].real,q.sum().real]*1e12,width=.36,label=scope,color=color)
    ax.axhline(0,color='black',lw=.7);ax.set_xticks(range(4),['xx','yy','zz','Net']);ax.set_ylabel('Electrode-weighted mechanical charge (pC)');ax.set_title('300 kHz S0 reference: opposing contributions',fontsize=10);ax.legend(fontsize=8)
    fig.suptitle('6-mm electromechanical component verification',fontsize=13);fig.tight_layout();fig.savefig(root/f'{label}resolution-summary.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',default=CANDIDATE);p.add_argument('--references',nargs='+',default=REFERENCES);p.add_argument('--label',default='')
    args=p.parse_args();root=args.output.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Output must remain in project outputs')
    if any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.label):raise ValueError('Use a simple lowercase output label')
    comparisons=[row for ref in args.references for row in compare(root,args.candidate,ref)]
    directions=[('bulk12-to16-floor5','defect-floor5um-deep12','defect-floor5um-deep16'),
        ('bulk12-to16-floor2p5','defect-floor2p5um-deep12','defect-floor2p5um-deep16'),
        ('floor5-to2p5','defect-floor5um-deep16','defect-floor2p5um-deep16'),
        ('angular3-to4','defect-floor2p5um-deep12','defect-floor2p5um-deep12-angular4'),
        ('angular4-to5','defect-floor2p5um-deep8-angular4','defect-floor2p5um-deep8-angular5'),
        ('bulk8-to12-angular4','defect-floor2p5um-deep8-angular4','defect-floor2p5um-deep12-angular4'),
        ('bulk12-to16-angular4','defect-floor2p5um-deep12-angular4','defect-floor2p5um-deep16-angular4')]
    directions=[d for d in directions if all((root/group/name/f'{f}.json').exists() for name in d[1:] for group in ('candidates','defect-candidates') for f in FREQUENCIES)]
    directional=[dict(direction=label,results=compare(root,a,b)) for label,a,b in directions]
    inventory=[]
    for path in sorted(root.glob('*/*/configuration.json')):
        folder=path.parent;record=json.loads(path.read_text());data=[json.loads(f.read_text()) for f in sorted(folder.glob('[0-9]*.json'))]
        inventory.append(dict(group=folder.parent.name,configuration=folder.name,configuration_record=record,
            recorded_frequencies_hz=[int(f.stem) for f in sorted(folder.glob('[0-9]*.json'))],
            solve_or_verification_seconds=sum(d.get('solve_seconds',0.) for d in data),
            mechanical_solve_count=sum(d.get('mechanical_solve_performed',True) for d in data),
            peak_process_rss_bytes=max((d.get('peak_process_rss_bytes',0) for d in data),default=0)))
    table=[]
    for f in FREQUENCIES:
        row=dict(frequency_hz=f)
        for mode in ('S0','A0'):
            selected=[r for r in comparisons if r['frequency_hz']==f and r['mode']==mode]
            for key in ('intact_percent','recessed_percent','defect_difference_percent'):row[f'{mode}_{key}']=max(r[key] for r in selected)
        table.append(row)
    result=dict(candidate=args.candidate,references=args.references,threshold_percent=1.,comparisons=comparisons,
        directional_reference_checks=directional,maximum_over_reference_envelope_by_frequency=table,inventory=inventory,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        limitation='Discrete directional references for this finite symmetric component, not rigorous continuum, arbitrary-defect, or full-system validation.')
    result['passes_1pct_voltage_envelope']=all(r[k]<=1. for r in comparisons for k in ('intact_percent','recessed_percent','defect_difference_percent'))
    field_path=root/f'{args.label}resolved-field-summary-q6.json'
    if field_path.exists():
        fields=json.loads(field_path.read_text())['results']
        result['complete_strain_maximum_percent']={f"{r['scope']}_{r['body']}":max(r['strain_relative_percent']) for r in fields}
        result['passes_1pct_complete_strain_comparison']=all(v<=1 for v in result['complete_strain_maximum_percent'].values())
        result['strain_scope']='Full PZT; aluminum column underneath contact. Complete even+odd incident field, volume L2. Not maximum stress or all exterior-wall gradients.'
        result['charge_voltage_reconstruction_maximum_percent']=max(max(c['voltage_reconstruction_relative_percent']) for r in fields if r['body']=='pzt' for c in r['charge'])
    manifest=root.parent/'sources-before.json'
    if manifest.exists():
        originals=json.loads(manifest.read_text());after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in originals}
        changed=[name for name,value in originals.items() if after[name]!=value]
        result['preservation']=dict(source_commit='d4df29f',tracked_files_checked=len(originals),changed=changed,
            all_original_files_unchanged=not changed,sha256_after=after)
        if changed:raise AssertionError('An original tracked file changed; preservation failed')
    reused=[]
    for record in sorted((root/'saved-residuals').glob('*/*.json')):
        data=json.loads(record.read_text())
        if not data.get('source'):continue
        unchanged=hashlib.sha256((ROOT/data['source']).read_bytes()).hexdigest()==data['sha256']
        reused.append(dict(source=data['source'],sha256=data['sha256'],unchanged=unchanged))
    result['reused_baseline_array_verification']=reused
    if any(not r['unchanged'] for r in reused):raise AssertionError('A reused baseline array changed')
    edge_path=root/'frozen-edge-field-check.json'
    if edge_path.exists():
        edge=json.loads(edge_path.read_text())
        result['frozen_edge_even_strain_maximum_percent']={f"{r['scope']}_{r['body']}":max(r['strain_relative_percent']) for r in edge['results']}
        result['provided_edge_strain_refinement_below_1pct']=all(v<=1 for v in result['frozen_edge_even_strain_maximum_percent'].values())
    endpoint_path=root/'bulk16-to20-endpoints.json'
    if endpoint_path.exists():result['higher_bulk_endpoint_checks']=json.loads(endpoint_path.read_text())
    result['overall_accuracy_investigation_closed']=False
    result['remaining_gates']=['Local PZT edge-strain convergence is not established at 1%',
        'Actual non-nested production coupling and mesh transitions require their own verification',
        'Coupled transient stability/temporal accuracy must be recomputed before adopting finer meshes',
        'Finite reflective, symmetric component and fixed ideal bond do not certify arbitrary full-plate or experimental accuracy']
    result['failures_and_recovery']=[dict(path=str(p.relative_to(ROOT)),record=json.loads(p.read_text())) for p in sorted(root.glob('*/*/failure*.json'))]
    save(root/f'{args.label}resolved-acceptance.json',result)
    with (root/f'{args.label}resolved-acceptance.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    if (root/f'{args.label}resolved-field-summary-q6.json').exists():plot_summary(root,table,args.label)
    for row in table:print(row,flush=True)
    for d in directional:print(d['direction'],{k:max(r[k] for r in d['results']) for k in ('intact_percent','recessed_percent','defect_difference_percent')},flush=True)


if __name__=='__main__':main()
