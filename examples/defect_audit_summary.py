"""Summarize raw numerical sensitivities without signal alignment or fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,csv,json
from pathlib import Path
import numpy as np
from traxis.defect_piezo_research import make_component,CoupledDefectReference
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_audit import ROOT,FREQUENCIES,CENTERS,host,save,voltage_sweep


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();source=args.input.resolve();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or not source.is_relative_to(ROOT/'outputs') or out.exists():
        raise ValueError('Use project input and a new project outputs directory')
    out.mkdir(parents=True);rows=[]
    def read(name,state,f):return np.load(source/f'{name}-{state}-{f//1000}khz.npz')['voltage_v'][1:]
    for f in FREQUENCIES:
        reference=read('gauss12','defect',f);delta=reference-read('gauss12','intact',f)
        for name in ('gauss4','gauss6','gauss8','gauss10','gll','radial','circumferential','thickness','exterior'):
            value=read(name,'defect',f);d=value-read(name,'intact',f)
            for port in range(len(reference)):
                voltage_scale=abs(reference[port]);defect_scale=abs(delta[port]);floor=1e-8
                rows.append(dict(configuration=name,frequency_hz=f,receiver_port=port+1,
                    reference_voltage_v=float(voltage_scale),reference_defect_voltage_difference_v=float(defect_scale),
                    voltage_absolute_difference_v=float(abs(value[port]-reference[port])),
                    voltage_relative_percent=float(100*abs(value[port]-reference[port])/voltage_scale) if voltage_scale>floor else None,
                    defect_difference_absolute_difference_v=float(abs(d[port]-delta[port])),
                    defect_difference_relative_percent=float(100*abs(d[port]-delta[port])/defect_scale) if defect_scale>floor else None,
                    voltage_phase_difference_deg=float(np.angle(value[port]*np.conj(reference[port]),deg=True))))
    save(out/'gauss12-reference-comparisons.json',dict(reference='Gauss12, fixed Q2 host mesh, fixed Q2 four-sided PZT mesh',
        relative_denominator_floor_v=1e-8,rows=rows,
        warning='Spatial cases use Gauss6; cross-mesh differences also contain that quadrature error. No spatial convergence certificate.'))
    with (out/'gauss12-reference-comparisons.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    pair=[r for r in rows if r['configuration']=='gauss10']
    certificate=dict(component_only=True,tolerance_percent=.01,
        maximum_voltage_difference_percent=max(r['voltage_relative_percent'] for r in pair),
        maximum_defect_voltage_difference_percent=max(r['defect_difference_relative_percent'] for r in pair),
        all_six_frequencies_and_seven_receivers=True,spatially_converged=False,
        production_quadrature_selected=False)
    certificate['passed']=max(certificate['maximum_voltage_difference_percent'],certificate['maximum_defect_voltage_difference_percent'])<.01
    save(out/'quadrature-certificate.json',certificate)
    # Independently vary PZT quadrature while the host stays at Gauss12.
    mat=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    h=host(quadrature=12);body_values=[]
    for q in (6,8,10):
        component=make_component(DiskGeometry((0.,0.),.0012,.0002,'top',1),mat,sectors=4,quadrature=q)
        model=CoupledDefectReference(h,component,CENTERS)
        values,records=voltage_sweep(model,out,f'pzt-gauss{q}')
        body_values.append(dict(quadrature=q,capacitance_f=component.capacitance_f,voltage_v=values))
    truth=body_values[-1]['voltage_v']
    for record in body_values:
        record['maximum_voltage_relative_percent']=float(np.max(100*abs(record['voltage_v'][:,1:]-truth[:,1:])/abs(truth[:,1:])))
    save(out/'pzt-quadrature.json',body_values)
    print('Quadrature certificate:',certificate,flush=True)


if __name__=='__main__':main()
