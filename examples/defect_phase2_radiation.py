"""Reconstruct radiation from physical saved DOFs, not a regenerated eigenbasis."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
import numpy as np
from traxis.defect_scattering_diagnostics import fundamental_scattering
from examples.defect_physics_phase2 import host,cell_for
from examples.defect_physics_audit import ROOT,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT/'outputs/defect-physics-phase2')
    root=parser.parse_args().root.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    rows=[]
    for p,folder,name in ((2,'run-001','defect'),(3,'order-001','q3-defect'),(4,'order-001','q4-defect')):
        h=host(order=p);cell=cell_for(h.mesh);ns=len(h.mesh.points_m)
        report=json.loads((root/folder/f'{name}.json').read_text())
        for f in (50000,150000,300000):
            data=np.load(root/folder/f'{name}-{f}-voltage.npz');u=data['displacement_m'][:3*ns].reshape(3,ns)
            power=next(r['power_source_w'] for r in report['records'] if r['frequency_hz']==f and r['excitation']=='voltage')
            right,left=cell.ports(f)
            for side,position,port in (('left',0.,left),('right',h.mesh.plate.width_m,right)):
                ids=[]
                for y,z in cell.yz:
                    distance=np.linalg.norm(h.mesh.points_m-[position,y,z],axis=1);index=int(distance.argmin())
                    if distance[index]>1e-12:raise ArithmeticError('Saved field/port geometry differs')
                    ids.append(index)
                trace=u[:,ids].ravel();decomposition=port.decompose(trace)
                modes=fundamental_scattering(port,trace,power)
                rows.append(dict(order=p,frequency_hz=f,side=side,source_power_w=power,modes=modes,
                    outgoing_fraction=port.power(trace)/power,evanescent_boundary_norm=decomposition['evanescent_boundary_norm'],
                    total_boundary_norm=decomposition['total_boundary_norm']))
    save(root/'actuator-radiation.json',dict(records=rows,
        note='Unit voltage drive; power-normalized complex amplitudes use analytic modal phases at the physical boundary planes.'))


if __name__=='__main__':main()
