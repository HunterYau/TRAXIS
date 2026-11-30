"""Diagnose receiver displacement/strain/charge differences from saved solutions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from traxis.defect_accuracy import surface_interpolation
from traxis.defect_bond_research import curved_component
from traxis.defect_electrical_fields import fields
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,CENTERS
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT/'outputs/defect-physics-phase2')
    root=parser.parse_args().root.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),material,sectors=8)
    n=len(component.mesh.points_m);nf=len(component.free);data={};rows=[]
    for p in (3,4):
        h=host(order=p);ns=len(h.mesh.points_m)
        contacts=[surface_interpolation(h.mesh,component.mesh.points_m[component.lower,:2]+center) for center in CENTERS]
        for f in FREQUENCIES:
            saved=np.load(root/'order-001'/f'q{p}-defect-{f}-voltage.npz');u=saved['displacement_m'];v=saved['voltage_v']
            for j in range(1,len(CENTERS)):
                body=np.zeros((3,n),complex)
                body[:,component.lower]=(contacts[j]@u[:3*ns].reshape(3,ns).T).T
                body[:,component.free]=u[3*ns+j*3*nf:3*ns+(j+1)*3*nf].reshape(3,nf)
                e=fields(component,body.ravel(),v[j]);data[p,f,j]=(body,e,v[j])
    for f in FREQUENCIES:
        for j in range(1,len(CENTERS)):
            ua,a,va=data[3,f,j];ub,b,vb=data[4,f,j]
            weights=b['volume_weights_m3'];shear=np.array([1,1,1,.5,.5,.5])
            norm=np.sqrt(np.sum(weights[:,:,None]*shear*abs(b['strain_eng'])**2))
            difference=np.sqrt(np.sum(weights[:,:,None]*shear*abs(a['strain_eng']-b['strain_eng'])**2))
            rows.append(dict(frequency_hz=f,receiver_port=j,
                body_displacement_relative_percent=float(100*np.linalg.norm(ua-ub)/np.linalg.norm(ub)),
                strain_relative_percent=float(100*difference/norm),
                voltage_relative_percent=float(100*abs(va-vb)/max(abs(vb),1e-12)),
                q3_charge_cancellation=a['quadrature_cancellation_fraction'],q4_charge_cancellation=b['quadrature_cancellation_fraction'],
                q3_charge_by_strain_c=a['generated_charge_by_strain_c'],q4_charge_by_strain_c=b['generated_charge_by_strain_c'],
                q4_generated_charge_c=b['generated_charge_c']))
    save(root/'receiver-strain-charge-comparison.json',dict(records=rows,
        note='Identical PZT mesh, constitutive data and quadrature. No alignment, amplitude adjustment or removal of rigid motion.'))


if __name__=='__main__':main()
