"""Collect bounded component comparisons; no new mechanical solves."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,csv,json
from pathlib import Path
import numpy as np
from traxis.pzt_contact_coupon_research import base_patches,segmented_contact
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.defect_transfer_fields_research import compare_fields,sample_strains
from examples.defect_resolution_transfer import configurations,meshes,REFERENCE_NAMES,OLD,FLOOR
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def complex_value(z):return complex(z['real'],z['imag'])


def voltage(folder,f,mode):
    row=next(r for r in json.loads((folder/f'{f}.json').read_text())['results'] if r['mode']==mode)
    return complex_value(row['voltage_v'])


def comparisons(root):
    rows=[];groups=['candidates','defect-candidates']
    for group in groups:
        if not (root/group).exists():continue
        for folder in sorted((root/group).iterdir()):
            if not all((folder/f'{f}.json').exists() for f in FREQUENCIES):continue
            if group=='defect-candidates' and folder.name!='reference-port' and not all((root/'candidates'/folder.name/f'{f}.json').exists() for f in FREQUENCIES):continue
            for f in FREQUENCIES:
                for mode in ('S0','A0'):
                    value=voltage(folder,f,mode)
                    for name in REFERENCE_NAMES:
                        intact=voltage(OLD/name,f,mode)
                        reference=voltage(root/'defect-references'/name,f,mode) if group=='defect-candidates' else intact
                        row=dict(configuration=folder.name,frequency_hz=f,mode=mode,reference=name,
                            scope='recessed' if group=='defect-candidates' else 'intact',voltage_v=value,reference_voltage_v=reference,
                            relative_percent=float(100*abs(value-reference)/abs(reference)))
                        if group=='defect-candidates':
                            base=voltage(root/'candidates'/folder.name,f,mode) if folder.name!='reference-port' else voltage(OLD/REFERENCE_NAMES[0],f,mode)
                            delta=value-base;target=reference-intact
                            row.update(defect_difference_v=delta,reference_defect_difference_v=target,
                                difference_relative_percent=float(100*abs(delta-target)/max(abs(target),1e-30)),
                                difference_absolute_v=float(abs(delta-target)),reference_difference_to_total_ratio=float(abs(target)/abs(reference)))
                        rows.append(row)
    refs=[]
    for name in REFERENCE_NAMES[1:]:
        for f in FREQUENCIES:
            for mode in ('S0','A0'):
                a=voltage(root/'defect-references'/REFERENCE_NAMES[0],f,mode);b=voltage(root/'defect-references'/name,f,mode)
                da=a-voltage(OLD/REFERENCE_NAMES[0],f,mode);db=b-voltage(OLD/name,f,mode)
                refs.append(dict(reference=name,frequency_hz=f,mode=mode,voltage_relative_percent=float(100*abs(a-b)/abs(b)),
                    defect_difference_relative_percent=float(100*abs(da-db)/max(abs(db),1e-30)),
                    defect_difference_absolute_v=float(abs(da-db)),reference_defect_difference_v=db))
    return rows,refs


def field_data(root,name,depth,parity,kind):
    if parity=='odd':folder=root/('odd-defect' if depth else 'odd-intact')/name
    elif name=='reference-port':folder=root/'defect-candidates'/name if depth else OLD/REFERENCE_NAMES[0]
    else:folder=root/('defect-candidates' if depth else 'candidates')/name
    rows=[]
    for f in FREQUENCIES:
        with np.load(folder/f'{f}.npz') as data:
            rows.extend([data[f'{mode}_{kind}_displacement_m'] for mode in ('S0','A0')])
    return np.array(rows)


def fields(root,pm,patches,count,q,candidate='balanced-10um',reference='reference-port'):
    rows=[];cases=configurations()
    for depth in (0.,FLOOR):
        h,b=meshes(cases[candidate],patches,count,depth);hr,br=meshes(cases[reference],patches,count,depth)
        for kind,first,second in (('pzt',b,br),('host',h,hr)):
            # Interleave the two exact parity solutions for each frequency/mode.
            arrays=[]
            for name in (candidate,reference):
                even=field_data(root,name,depth,'even',kind);odd=field_data(root,name,depth,'odd',kind)
                arrays.append(np.stack([even,odd],axis=1).reshape((-1,even.shape[-1])))
            charge_vector=pm.stress_charge[1][2]/.0002 if kind=='pzt' else None
            result=compare_fields(first,second,*arrays,piezo_charge_vector=charge_vector,q=q,
                patches=sorted(b.patch_cuts) if kind=='host' else None)
            result.update(scope='recessed' if depth else 'intact',body=kind,configuration=candidate,reference=reference)
            if kind=='pzt':
                eps=pm.stress_charge[2][2,2];cap_full=4*eps*result['quarter_volume_m3']/.0002**2
                for ix,name in enumerate((candidate,reference)):
                    folder=root/('defect-candidates' if depth else 'candidates')/name
                    if name=='reference-port' and not depth:folder=OLD/REFERENCE_NAMES[0]
                    values=np.array([voltage(folder,f,mode) for f in FREQUENCIES for mode in ('S0','A0')])
                    result['charge'][ix]['independent_voltage_v']=result['charge'][ix]['net_mechanical_charge_c']/cap_full
                    result['charge'][ix]['voltage_reconstruction_relative_percent']=100*abs(result['charge'][ix]['independent_voltage_v']-values)/abs(values)
                result['full_capacitance_f']=cap_full
            rows.append(result)
            print('Fields',depth,kind,'complete',flush=True)
    return rows


def contact_gaps(root,patches,count):
    rows=[];cases=configurations()
    for name in ('aluminum-reference-pzt-10um','legacy-aluminum-reference-pzt-10um'):
        h,b=meshes(cases[name],patches,count,0.);contact=segmented_contact(h,b,patches,count,6)
        for f in FREQUENCIES:
            with np.load(root/'candidates'/name/f'{f}.npz') as data:
                for mode in ('S0','A0'):
                    hu=data[f'{mode}_host_displacement_m'].reshape(3,-1).T;bu=data[f'{mode}_pzt_displacement_m'].reshape(3,-1).T
                    target=contact['master']@hu;gap=contact['slave']@bu[contact['bottom']]-target;w=contact['weight']
                    relative=100*np.sqrt(np.sum(w[:,None]*abs(gap)**2)/np.sum(w[:,None]*abs(target)**2))
                    rows.append(dict(configuration=name,frequency_hz=f,mode=mode,x_even_displacement_gap_percent=float(relative),
                        max_pointwise_gap_m=float(np.max(np.linalg.norm(gap,axis=1)))))
    return rows


def profiles(root,pm,patches,count,names=('balanced-10um','reference-port')):
    rows=[];cases=configurations()
    for depth in (0.,FLOOR):
        for name in names:
            h,b=meshes(cases[name],patches,count,depth)
            for kind,mesh in (('host',h),('pzt',b)):
                even=field_data(root,name,depth,'even',kind);odd=field_data(root,name,depth,'odd',kind)
                z=mesh.zknots[-1]-np.array([2,10,40,120,400,1200])*1e-6 if kind=='host' else np.array([2,10,40,100,180])*1e-6
                z=z[(z>getattr(mesh,'defect_depth_m',0.))&(z<mesh.zknots[-1])]
                patch=min(p for p in mesh.patch_cuts if 4<=p<12)
                atlas=np.array([[patch,u,v,zz] for v in (0.,.073) for u in (.5,.995) for zz in z])
                strain,j=sample_strains(mesh,even+odd,atlas)
                rows.append(dict(configuration=name,scope='recessed' if depth else 'intact',body=kind,
                    atlas_patch_u_v_z=atlas,complete_positive_quarter_strain_eng=strain,
                    note='Fixed common patch coordinates, near rim u=.995 and interior u=.5. v=.073 avoids angular element boundaries; v=0 retains the original slice. Sharp-edge point stresses are not certified.'))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--fields',action='store_true');p.add_argument('--quadrature',type=int,default=4)
    p.add_argument('--candidate',default='balanced-10um');p.add_argument('--reference',default='reference-port');p.add_argument('--label',default='')
    args=p.parse_args();root=args.output.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Output must remain in project outputs')
    if any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-' for c in args.label):raise ValueError('Use a simple lowercase output label')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,c=base_patches(pm)
    rows,refs=comparisons(root)
    summary=dict(voltage_comparisons=rows,defect_reference_convergence=refs,
        note='Relative complex voltage difference without amplitude/phase fitting. Directional discrete references; finite reflective coupon, not full plate.')
    save(root/'voltage-summary.json',summary)
    with (root/'voltage-summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['configuration','scope','frequency_hz','mode','worst_total_percent','worst_defect_difference_percent'])
        writer.writeheader()
        for name,scope,freq,mode in sorted(set((r['configuration'],r['scope'],r['frequency_hz'],r['mode']) for r in rows)):
            subset=[r for r in rows if (r['configuration'],r['scope'],r['frequency_hz'],r['mode'])==(name,scope,freq,mode)]
            writer.writerow(dict(configuration=name,scope=scope,frequency_hz=freq,mode=mode,worst_total_percent=max(r['relative_percent'] for r in subset),
                worst_defect_difference_percent=max((r['difference_relative_percent'] for r in subset if 'difference_relative_percent' in r),default='')))
    if args.fields:
        save(root/f'{args.label}field-summary-q{args.quadrature}.json',dict(results=fields(root,pm,patches,count,args.quadrature,args.candidate,args.reference),ordering=[dict(frequency_hz=f,mode=m) for f in FREQUENCIES for m in ('S0','A0')]))
        save(root/'contact-gap-summary.json',dict(results=contact_gaps(root,patches,count),note='X-even electric projection only; not the complete displacement field.'))
        save(root/f'{args.label}through-thickness-profiles.json',dict(results=profiles(root,pm,patches,count,(args.candidate,args.reference)),ordering=[dict(frequency_hz=f,mode=m) for f in FREQUENCIES for m in ('S0','A0')]))
    print('Recorded',len(rows),'voltage comparisons and',len(refs),'reference comparisons',flush=True)


if __name__=='__main__':main()
