"""Archive measured spatial-accuracy evidence and reference-preservation hashes."""
import argparse,csv,hashlib,io,json,math,shutil,subprocess,tarfile
from decimal import Decimal,localcontext
from pathlib import Path
import numpy as np


def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def temporal_phase(f,H=350e-6/58800):
    with localcontext() as ctx:
        ctx.prec=50;z=Decimal(str(2*math.pi*f*H));x=z*z;w=(x-x*x/12).sqrt()/2;term=w;s=term
        for n in range(20):
            term*=Decimal((2*n+1)**2)/Decimal(2*(n+1)*(2*n+3))*w*w;s+=term
        phase=(2*s-z)*58800
    return dict(frequency_hz=f,H_s=H,steps=58800,recording_s=.000350,accumulated_scalar_phase_rad=float(phase),unit_phasor_error_bound_percent=100*abs(float(phase)),scope='Scalar fourth-order homogeneous recurrence only; not a complete driven coupled temporal proof')


def preserved(root,base):
    process=subprocess.run(['git','-c','safe.directory='+root.as_posix(),'archive',base,'traxis','examples','configs'],capture_output=True)
    if process.returncode:raise RuntimeError(process.stderr.decode(errors='replace'))
    raw=process.stdout;rows=[]
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        for item in t.getmembers():
            if not item.isfile() or item.name=='traxis/dispersion.py':continue
            original=t.extractfile(item).read();current=(root/item.name).read_bytes()
            # Record both raw and LF-normalized hashes, never conceal EOL changes.
            row=dict(path=item.name,base_raw_sha256=hashlib.sha256(original).hexdigest(),current_raw_sha256=hashlib.sha256(current).hexdigest(),
                raw_identical=original==current,base_lf_sha256=hashlib.sha256(original.replace(b'\r\n',b'\n')).hexdigest(),current_lf_sha256=hashlib.sha256(current.replace(b'\r\n',b'\n')).hexdigest())
            if row['base_lf_sha256']!=row['current_lf_sha256']:raise ArithmeticError('Unexpected reference modification: '+item.name)
            rows.append(row)
    return dict(base_commit=base,files=rows,all_raw_identical=all(r['raw_identical'] for r in rows),all_lf_identical=True,
        intentional_exception='traxis/dispersion.py: independently verified analysis-only range correction; no time-integration changes')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,default=Path('outputs/spatial-accuracy'));p.add_argument('--output',type=Path,required=True);p.add_argument('--resume-partial',action='store_true');a=p.parse_args()
    if a.output.exists() and not a.resume_partial:raise FileExistsError('Choose a fresh scientific evidence archive')
    if a.output.exists() and json.loads((a.output/'summary.json').read_bytes())['original_commit']!='0928501':raise ValueError('Not this generated evidence archive')
    out=a.output;root=Path(__file__).resolve().parents[1];source=a.input;hashes=preserved(root,'988b78c');out.mkdir(parents=True,exist_ok=True)
    def read(name):return json.loads((source/name/'results.json').read_bytes())
    field=json.loads((source/'recordings-002/recording-audit.json').read_bytes());axis=read('axis-screen-001');angles=read('angles-qualified-002');thickness=read('thickness-001');path=read('direct-path-001')
    corrected=source/'mesh-width-audit-001/results.json'
    if corrected.exists():
        field['mesh']=json.loads(corrected.read_bytes());field['mesh_statistics_revision']='Absolute physical edge lengths; signed corner orientation is not a negative width. Phase/reconstruction data unchanged.'
    if not angles['complete']:raise ArithmeticError('Angular study not complete')
    from traxis.dispersion import mode_velocity
    reference=[]
    for f in (50000,100000,150000,200000,250000,300000,420000,475000):
        for mode in ('S0','A0'):
            v=mode_velocity(f,.003175,mode)
            reference.append(dict(frequency_hz=f,mode=mode,thickness_m=.003175,wavenumber_rad_m=v.wavenumber_rad_m,wavelength_mm=1000*v.wavelength_m,phase_speed_m_s=v.phase_m_s,group_speed_m_s=v.group_m_s))
    table(out/'analytical-reference.csv',reference)
    rows=[]
    for c in axis['cases']:
        selected=[r for r in axis['rows'] if r['case']==c['id']];worst=max(selected,key=lambda r:r['estimated_accumulated_phase_bound_percent'])
        rows.append(dict(case=c['id'],order=c['order_xy'],max_width_mm=c['width_mm'],worst_first_order_phase_bound_percent=worst['estimated_accumulated_phase_bound_percent'],mode=worst['mode'],frequency_hz=worst['frequency_hz'],thickness_m=worst['thickness_m'],flat_plate_dof_estimate=max(r['estimated_flat_full_plate_dofs'] for r in selected)))
    table(out/'axis-screen.csv',rows)
    fixed=[]
    for r in angles['rows']:
        fixed.append({k:r[k] for k in ('case','frequency_hz','mode','thickness_m','angle_deg','distance_m','delta_k_rad_m','phase_error_bound_percent','profile_overlap')})
    table(out/'angular-fixed-frequency.csv',fixed)
    table(out/'thickness-screen.csv',[{k:r[k] for k in ('thickness_m','order_z','layers','frequency_hz','mode','relative_frequency_error','profile_overlap')} for r in thickness['rows']])
    measured=[]
    for r in field['rows']:
        f=r['frequency_hz'];s=next(v for v in path['rows'] if v['frequency_hz']==f and v['mode']=='A0')
        measured.append(dict(frequency_hz=f,predicted_Q2_coarse_minus_fine_phase_slope_rad_m=s.get('predicted_coarse_minus_fine_voltage_phase_slope_rad_per_m'),
            recorded_predefect_uz_A0_timed_slope_rad_m=r['diagnostic_components']['A0']['diagnostic_slopes']['before_defect']['phase_slope_rad_per_m'],
            recorded_postdefect_uz_A0_timed_slope_rad_m=r['diagnostic_components']['A0']['diagnostic_slopes']['after_defect']['phase_slope_rad_per_m']))
    table(out/'predicted-vs-recorded-phase.csv',measured)
    coupons=[read(f'high-order-coupon-{i:03d}') for i in range(1,5)]
    coarse=coupons[1];fine=coupons[2];quad=coupons[3];comparisons=[]
    for order in (4,5):
        one=next(c for c in coarse['configurations'] if c['order']==order);two=next(c for c in fine['configurations'] if c['order']==order)
        for x,y in zip(one['responses'],two['responses']):
            v,w=complex(*x['voltage_v']),complex(*y['voltage_v']);comparisons.append(dict(comparison=f'Q{order} subdivision1 vs subdivision2',frequency_hz=x['frequency_hz'],mode=x['mode'],relative_voltage_difference_percent=100*abs(v-w)/abs(w),absolute_voltage_difference_v=abs(v-w)))
    one=next(c for c in fine['configurations'] if c['order']==5);two=quad['configurations'][0]
    for x,y in zip(one['responses'],two['responses']):
        v,w=complex(*x['voltage_v']),complex(*y['voltage_v']);comparisons.append(dict(comparison='Q5 subdivision2 Gauss8 vs Gauss10',frequency_hz=x['frequency_hz'],mode=x['mode'],relative_voltage_difference_percent=100*abs(v-w)/abs(w),absolute_voltage_difference_v=abs(v-w)))
    table(out/'coupon-h-and-quadrature.csv',comparisons)
    from examples.recess_geometry_reference import circle_reference
    geometry=[]
    for R in (.015,.0035):
        for degree in (2,4,5):
            area,radius=circle_reference(R,degree,2);geometry.append(dict(radius_m=R,geometry_degree=degree,angular_segments=8,relative_area_error=area/(math.pi*R*R)-1,maximum_radial_error_m=R*radius))
    summary=dict(original_commit='0928501',base_commit='988b78c',full_plate_steps=0,RunPod_operations=0,matched_coordinates=field['matched_nodes'],matched_line_coordinates=field['matched_line_nodes'],mesh=field['mesh'],
        reconstruction_max_displacement_relative=max(r['probe_displacement_relative_l2_max'] for r in field['reconstruction_checks']),reconstruction_max_voltage_relative=max(r['voltage_linear_convolution_relative_l2'] for r in field['reconstruction_checks']),
        circle_geometry=geometry,scalar_temporal_analysis=[temporal_phase(f) for f in (50000,300000,420000,600000)],
        package_status='WITHHELD: coupled transient/scattering, high-order scalable GPU/backend and per-mesh stability qualification incomplete',
        limitations=['Discrete-angle and frequency samples, not an interval-arithmetic global bound.','Flat periodic phase bounds are not full receiver-voltage error bounds.','Reflecting coupon frequency responses are not outgoing-wave scattering or 350us transient qualification.','Q4/Q5 elevation preserves Q2 geometry error.','No production defaults, stability policy, scheduler or integration changes.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (out/'reference-preservation-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    for name in ('high-order-coupon-001','high-order-coupon-002','high-order-coupon-003','high-order-coupon-004','curved-quadrature-001','tail-600khz-001'):
        shutil.copyfile(source/name/'results.json',out/(name+'.json'))
    (out/'recording-audit.json').write_text(json.dumps(field,indent=2,allow_nan=False)+'\n')
    for name in ('tapered-tail-spectrum.json','phase-amplitude-A0.png','phase-amplitude-A0.pdf','phase-amplitude-A0.svg','phase-amplitude-S0.svg'):
        if name.endswith('.svg'):
            # Matplotlib path line-end spaces are not scientific data.
            (out/name).write_text('\n'.join(line.rstrip() for line in (source/'recordings-002'/name).read_text().splitlines())+'\n')
        else:shutil.copyfile(source/'recordings-002'/name,out/name)
    for name in ('arrival-results.json','arrival-results.csv','arrival-results.txt','default-arrival-verification.json'):
        shutil.copyfile(source/'arrivals-default-001'/name,out/name)
    shutil.copyfile(source/'component-test-receipt.json',out/'component-test-receipt.json')
    print(json.dumps(dict(archived=str(out),summary=summary),indent=2),flush=True)

if __name__=='__main__':main()
