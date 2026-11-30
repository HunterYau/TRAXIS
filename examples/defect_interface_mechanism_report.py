"""Collect completed component research only; this entry point runs no solver."""
import argparse,csv,hashlib,json,os
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT,FREQUENCIES,save

PAIRS=[('shared-h1','shared-h2'),('shared-h2','shared-h3'),
    ('nodal-host2-pzt1','nodal-host3-pzt1'),('mortar-host2-pzt1','mortar-host3-pzt1'),
    ('reverse-host2-pzt1','reverse-host3-pzt1'),('shared-h2-uniform2','shared-h2-graded8'),
    ('shared-h2','shared-h2-graded8'),('shared-h2','shared-h2-pz2'),('shared-p3','shared-p4'),
    ('shared-edge1','shared-edge2'),('shared-edge2','shared-edge3'),('shared-edge3','shared-edge4'),
    ('shared-edge2','shared-edge2-angular2'),('shared-h3','shared-edge4'),
    ('nodal-host2-pzt1','mortar-host2-pzt1'),('nodal-host3-pzt1','mortar-host3-pzt1'),
    ('nodal-host2-pzt1','reverse-host2-pzt1'),('nodal-host3-pzt1','reverse-host3-pzt1'),
    ('shared-edge2-angular2','half-edge2-angular2'),('half-edge2-angular2','half-edge2-angular3'),
    ('half-edge2-angular3','half-edge2-angular4'),('half-edge2-angular3','half-edge3-angular3'),
    ('half-edge2-angular4','half-edge3-angular3'),('half-edge3-angular3','half-edge3-angular3-deep'),
    ('half-edge3-angular3-deep','quarter-edge3-angular3-deep2'),
    ('quarter-edge3-angular3-deep2','quarter-edge3-angular3-deep4'),
    ('quarter-edge3-angular3-deep4','quarter-edge3-angular3-deep8'),
    ('quarter-edge3-angular3-deep4','quarter-edge3-angular4-deep4'),
    ('quarter-edge3-angular3-deep4','quarter-edge4-angular3-deep4')]


def complex_value(z):return complex(z['real'],z['imag'])
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.output.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    coupons=root/'coupons-001';configs=[];records=[];values={}
    for group in ('shared','mismatch','thickness','polynomial','edge','edge-confirm','edge-final','angular-confirm','normal-confirm','quarter-normal','deep8','final-directional'):
        if not json.loads((coupons/f'completed-{group}.json').read_text())['completed']:raise ValueError('Incomplete study')
    for folder in sorted(coupons.iterdir()):
        if not folder.is_dir() or not (folder/'configuration.json').exists():continue
        config=json.loads((folder/'configuration.json').read_text());configs.append(config)
        for f in FREQUENCIES:
            row=json.loads((folder/f'{f}.json').read_text());records.append(row)
            for result in row['results']:values[config['name'],f,result['mode']]=complex_value(result['voltage_v'])
    comparisons=[]
    for first,second in PAIRS:
        for f in FREQUENCIES:
            for mode in ('S0','A0','SH0'):
                if (first,f,mode) not in values or (second,f,mode) not in values:continue
                a,b=values[first,f,mode],values[second,f,mode];valid=abs(b)>1e-10
                relative=float(100*abs(a-b)/abs(b)) if valid else None
                comparisons.append(dict(first=first,second=second,frequency_hz=f,mode=mode,
                    absolute_difference_v=float(abs(a-b)),relative_percent=relative,
                    phase_difference_degrees=float(np.angle(a*np.conj(b),deg=True)) if valid and abs(a)>1e-10 else None,
                    first_voltage_v=a,second_voltage_v=b,reference_below_floor=not valid,
                    below_one_percent=bool(relative<1) if valid else None,
                    below_point_one_percent=bool(relative<.1) if valid else None))
    fixtures=[]
    for study,cases in [('q2-mortar-001',['q2-both-4','q2-both-6']),('receiver-mortar-001',['q3-receiver-2','q3-receiver-4'])]:
        if not json.loads((root/study/'completed.json').read_text())['completed']:raise ValueError('Incomplete original-fixture check')
        for method in ('nodal','mortar'):
            data={}
            for case in cases:
                for state in ('intact','defect'):
                    for f in FREQUENCIES:
                        path=(ROOT/'outputs/defect-contact-resolution/run-001'/f'{case}-{state}'/f'{f}.npz') if method=='nodal' else (root/study/f'receiver-{case.split("-")[-1]}-{state}'/f'{f}.npz')
                        data[case,state,f]=np.load(path)['voltage_v']
            for f in FREQUENCIES:
                for quantity in ('intact','defect','defect-induced'):
                    vectors=[]
                    for case in cases:
                        vectors.append(data[case,'defect',f]-data[case,'intact',f] if quantity=='defect-induced' else data[case,quantity,f])
                    a,b=vectors;delta=a-b
                    fixtures.append(dict(study=study,method=method,first=cases[0],second=cases[1],frequency_hz=f,quantity=quantity,
                        all_seven_receivers_relative_l2_percent=float(100*np.linalg.norm(delta[1:])/max(np.linalg.norm(b[1:]),1e-12)),
                        selected_receiver_relative_percent=float(100*abs(delta[1])/max(abs(b[1]),1e-12)),
                        receiver_records=[dict(port=j,first_voltage_v=a[j],second_voltage_v=b[j],
                            absolute_difference_v=float(abs(delta[j])),relative_percent=float(100*abs(delta[j])/max(abs(b[j]),1e-12))) for j in range(1,8)]))
    before=json.loads((root/'sources-before.json').read_text());changed=[p for p,h in before.items() if sha(ROOT/p)!=h]
    if changed:raise AssertionError(f'Protected files changed: {changed}')
    extras={}
    for name in ('independent-checks','bulk-quadrature-checks','smooth-incident-interpolation','original-fixture-interface-fields','focused-tests','recovery-notes'):
        extras[name]=json.loads((root/f'{name}.json').read_text())
    for name in ('interface-fields','contact-edge-stress-profiles'):
        extras[name]=json.loads((coupons/f'{name}.json').read_text())
    report=dict(scope='Bounded 6-mm three-dimensional electromechanical coupons plus 16-mm periodic outgoing-waveguide controls',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        production_settings_modified=False,thresholds_modified=False,fp64=True,
        coupon_configurations=configs,coupon_results=records,coupon_comparisons=comparisons,original_fixture_comparisons=fixtures,
        diagnostics=extras,quadrature_original_fixture={s:json.loads((root/s/'quadrature-check.json').read_text()) for s in ('q2-mortar-001','receiver-mortar-001')},
        preservation=dict(start_commit='446c5f8',files_checked=len(before),changed_existing_files=changed,sha256_before=before),
        limitations=['No complete plate or LTS transient validation','Fixed piecewise-quadratic circle geometry',
            'Finite prescribed-boundary coupon is not an outgoing-wave Lamb experiment',
            'Directional voltage convergence is not a rigorous continuum error bound or point-stress certificate'])
    last_pairs={'angular':('quarter-edge3-angular3-deep4','quarter-edge3-angular4-deep4'),
        'coupled_edge_and_normal':('quarter-edge3-angular3-deep4','quarter-edge4-angular3-deep4'),
        'deeper_aluminum':('quarter-edge3-angular3-deep4','quarter-edge3-angular3-deep8')}
    report['last_refinement_checks']={}
    for key,(a,b) in last_pairs.items():
        rows=[r for r in comparisons if r['first']==a and r['second']==b and r['mode'] in ('S0','A0')]
        report['last_refinement_checks'][key]=dict(records=rows,all_six_frequencies_and_both_modes=len(rows)==12,
            maximum_relative_percent=max(r['relative_percent'] for r in rows),
            all_below_one_percent=all(r['below_one_percent'] for r in rows),
            all_below_point_one_percent=all(r['below_point_one_percent'] for r in rows))
    import platform,sys,scipy
    report['environment']=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        hardware='Local CPU; RTX 3060 Ti unused; 15.85 GiB measured system RAM',precision='FP64/complex128')
    manifest=[]
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix in ('.json','.npz') and path.name not in ('analysis.json','artifact-manifest.json'):
            manifest.append(dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=sha(path)))
    save(root/'artifact-manifest.json',manifest);report['artifact_manifest_sha256']=sha(root/'artifact-manifest.json')
    report['raw_artifact_bytes']=sum(a['bytes'] for a in manifest)
    save(root/'analysis.json',report);evidence=ROOT/'docs/evidence/defect-interface-mechanism.json';save(evidence,report)
    evidence.write_bytes(evidence.read_bytes().replace(b'\r\n',b'\n'))
    flat=[{k:v for k,v in row.items() if k not in ('first_voltage_v','second_voltage_v')} for row in comparisons]
    with (root/'coupon-comparisons.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    os.environ.setdefault('MPLCONFIGDIR',str(root/'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for a,b in [('shared-h2','shared-h3'),('shared-p3','shared-p4'),('shared-edge1','shared-edge2'),('shared-edge2','shared-edge3'),('shared-edge3','shared-edge4')]:
        for ax,mode in zip(axes,('S0','A0')):
            rows=[r for r in comparisons if r['first']==a and r['second']==b and r['mode']==mode]
            ax.plot([r['frequency_hz']/1000 for r in rows],[r['relative_percent'] for r in rows],'o-',label=f'{a} to {b}')
            ax.set(title=mode+' open-electrode voltage',xlabel='Frequency (kHz)',ylabel='Complex voltage difference (%)',yscale='log')
            ax.axhline(1,color='k',ls=':',lw=.8);ax.grid(alpha=.3)
    axes[1].legend(fontsize=6)
    fig.savefig(root/'mechanism-convergence.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for a,b in last_pairs.values():
        for ax,mode in zip(axes,('S0','A0')):
            rows=[r for r in comparisons if r['first']==a and r['second']==b and r['mode']==mode]
            ax.plot([r['frequency_hz']/1000 for r in rows],[r['relative_percent'] for r in rows],'o-',label=f'{a} to {b}')
            ax.set(title=mode+' directional verification',xlabel='Frequency (kHz)',ylabel='Complex voltage difference (%)',yscale='log')
            ax.axhline(1,color='k',ls=':',lw=.8);ax.grid(alpha=.3)
    axes[1].legend(fontsize=6)
    fig.savefig(root/'directional-convergence.png',dpi=160);plt.close(fig)
    stress=extras['contact-edge-stress-profiles']['records']
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for name in ('shared-h2','shared-edge2','shared-edge3','shared-edge4'):
        for ax,mode in zip(axes,('S0','A0')):
            rows=sorted([r for r in stress if r['configuration']==name and r['frequency_hz']==50000 and r['mode']==mode],key=lambda r:r['actual_edge_distance_m'])
            ax.loglog([r['actual_edge_distance_m']*1e6 for r in rows],
                [abs(complex_value(r['aluminum']['stress_pa'][2])) for r in rows],'o-',label=name)
            ax.set(title=mode+' at 50 kHz',xlabel='Distance inside bond edge (micrometers)',ylabel='Recovered aluminum |stress zz| (Pa)')
            ax.grid(alpha=.3)
    axes[1].legend(fontsize=7);fig.savefig(root/'edge-stress-profiles.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(configurations=len(configs),frequency_factorizations=len(records),
        harmonic_coupon_responses=sum(len(r['results']) for r in records),original_files_unchanged=len(before),raw_mib=report['raw_artifact_bytes']/2**20),indent=2))


if __name__=='__main__':main()
