"""Small periodic/SAFE spatial studies only; never constructs a full plate."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from traxis.config import Material
from traxis.dispersion import mode_velocity
from traxis.spatial_dispersion_reference import modal_value,fixed_frequency


def configurations():
    return [dict(id=name,order_xy=p,width_mm=h,order_z=pz,zsplit=s) for name,p,h,pz,s in (
        ('archived-coarse-maximum',2,4.375,2,1),('archived-fine-maximum',2,2.916666666666667,2,1),
        ('Q2-1mm-z8',2,1.,2,8),('Q2-0.5mm-z8',2,.5,2,8),('Q2-0.25mm-z8',2,.25,2,8),
        ('Q4-3mm-z4',4,3.,4,1),('Q4-2mm-z4',4,2.,4,1),('Q4-1.5mm-z4',4,1.5,4,1),
        ('Q5-4mm-z5',5,4.,5,1),('Q5-3.5mm-z5',5,3.5,5,1),('Q5-3mm-z5',5,3.,5,1),('Q5-2.5mm-z5',5,2.5,5,1),('Q5-2mm-z5',5,2.,5,1))]


def settings(case,thickness,angle):
    intact=abs(thickness-.003175)<1e-12
    base=[0.,.0015,.003175] if intact else [0.,thickness]
    if case['id']=='archived-fine-maximum' and intact:base=[0.,.00075,.0015,.003175]
    z=tuple(np.r_[np.concatenate([np.linspace(a,b,case['zsplit']+1)[:-1] for a,b in zip(base[:-1],base[1:])]),base[-1]])
    return dict(order_xy=case['order_xy'],widths=(case['width_mm']/1000,)*2,order_z=case['order_z'],z_knots=z,angle_deg=angle)


def write(path,data):
    temp=path.with_suffix('.partial.json');temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--mode',choices=['screen','angles','thickness','path'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',nargs='*');p.add_argument('--angles',nargs='*',type=float,default=[0.,15.,30.,45.]);p.add_argument('--resume',action='store_true');a=p.parse_args();out=a.output.resolve()
    if out.exists() and not a.resume:raise FileExistsError('Preserve previous study; choose a new output or explicitly resume')
    out.mkdir(parents=True,exist_ok=True);rows=[];start=time.perf_counter();cases=[c for c in configurations() if not a.cases or c['id'] in a.cases];prior=0.;complete=False
    if a.resume:
        old=json.loads((out/'results.json').read_bytes())
        if a.mode!='angles' or old['mode']!=a.mode or old['cases']!=cases:raise ValueError('Only identical angle-study cases may resume')
        rows=old['rows'];prior=old['elapsed_s']
    done={(r.get('case'),r.get('thickness_m'),r.get('angle_deg'),r.get('frequency_hz'),r.get('mode')) for r in rows}
    frequencies=[30000,50000,75000,100000,150000,200000,250000,300000,360000,390000,420000,450000,475000]
    def save():write(out/'results.json',dict(mode=a.mode,cases=cases,rows=rows,elapsed_s=prior+time.perf_counter()-start,complete=complete,angles_deg=a.angles,angular_symmetry='Square-grid isotropic tensor pencil has fourfold rotation/reflection symmetry; 0..45 degrees covers independent directions',full_plate_steps=0,RunPod_operations=0,qualification='Component dispersion only; not full-plate or coupled-voltage acceptance'))
    if a.mode=='screen':
        for case in cases:
            for thickness in (.003175,.001675):
                config=settings(case,thickness,0);nx=round(.5/(case['width_mm']/1000))*case['order_xy']+1;nz=(len(config['z_knots'])-1)*case['order_z']+1
                for f in frequencies:
                    for mode in ('S0','A0','SH0'):
                        row=modal_value(f,mode,**config);speed=Material().bulk_speeds_m_s[1] if mode=='SH0' else mode_velocity(f,thickness,mode).group_m_s
                        distance=speed*350e-6 if thickness==.003175 else .03
                        dk=-2*np.pi*f*row['relative_frequency_error']/speed
                        row.update(case=case['id'],thickness_m=thickness,distance_m=distance,first_order_delta_k_rad_m=dk,estimated_accumulated_phase_bound_percent=abs(dk*distance)*100,phase_is_first_order_estimate=True,estimated_flat_full_plate_dofs=3*nx*nx*nz,configuration=config)
                        rows.append(row)
            save();print('AXIS SCREEN COMPLETE',case['id'],len(rows),'small eigenproblems',flush=True)
    elif a.mode=='angles':
        for case in cases:
            for thickness in (.003175,.001675):
                for angle in a.angles:
                    for f in (50000,100000,150000,200000,250000,300000,360000,420000,475000):
                        for mode in ('S0','A0','SH0'):
                            if (case['id'],thickness,angle,float(f),mode) in done:continue
                            cfg=settings(case,thickness,angle)
                            try:
                                row=fixed_frequency(f,mode,distance_m=.03 if thickness==.001675 else (Material().bulk_speeds_m_s[1] if mode=='SH0' else mode_velocity(f,thickness,mode).group_m_s)*350e-6,**cfg)
                                row.update(phase_only_below_1_percent=row['phase_error_bound_percent']<1)
                            except ArithmeticError as e:row=dict(frequency_hz=f,mode=mode,phase_only_below_1_percent=False,reason=str(e))
                            row.update(case=case['id'],thickness_m=thickness,angle_deg=angle,configuration=cfg);rows.append(row)
                    save();print('ANGLE QUALIFICATION',case['id'],thickness,angle,'rows',len(rows),flush=True)
    elif a.mode=='thickness':
        for thickness in (.003175,.001675):
            for order in (2,3,4,5,6,8):
                for layers in (1,2,4,8):
                    z=tuple(np.linspace(0,thickness,layers+1))
                    for f in (50000,100000,150000,200000,250000,300000,420000,475000):
                        for mode in ('S0','A0','SH0'):
                            r=modal_value(f,mode,order_z=order,z_knots=z,fourier=True)
                            r.update(thickness_m=thickness,layers=layers,order_z=order);rows.append(r)
                save();print('INDEPENDENT THICKNESS SCREEN',thickness,order,flush=True)
    else:
        for f in (50000,100000,150000,200000,250000,300000,420000):
            for mode in ('S0','A0','SH0'):
                pair={}
                for name,pitch,z in (('coarse',.002708333333333333,(0.,.0015,.003175)),('fine',.0018055555555555555,(0.,.00075,.0015,.003175))):
                    try:pair[name]=fixed_frequency(f,mode,order_xy=2,widths=(pitch,pitch),order_z=2,z_knots=z)
                    except ArithmeticError as e:pair[name]=dict(reason=str(e))
                r=dict(frequency_hz=f,mode=mode,meshes=pair)
                if all('numerical_k_rad_m' in x for x in pair.values()):r['predicted_coarse_minus_fine_voltage_phase_slope_rad_per_m']=-(pair['coarse']['numerical_k_rad_m']-pair['fine']['numerical_k_rad_m'])
                rows.append(r);save()
    complete=True;save();print('PERIODIC STUDY COMPLETE; ZERO PLATE STEPS',len(rows),flush=True)

if __name__=='__main__':main()
