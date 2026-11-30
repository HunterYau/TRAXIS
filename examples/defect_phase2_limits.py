"""Small integration and zero-bond-thickness limits, with receiver-only metrics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from traxis.config import Material
from traxis.defect_bond_research import curved_component,resolved_bond
from traxis.defect_piezo_research import CoupledDefectReference
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,cell_for,CENTERS
from examples.defect_physics_audit import ROOT,save,FREQUENCIES


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Use new outputs directory')
    out.mkdir(parents=True);start=time.perf_counter()
    mat=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));quad=[]
    for q_host,q_body in ((10,8),(12,8),(12,10)):
        component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),mat,sectors=8,quadrature=q_body)
        systems=[host(d,quadrature=q_host) for d in (False,True)]
        patches=[OpenCoupledPatch(CoupledDefectReference(h,component,CENTERS),cell_for(h.mesh)) for h in systems]
        for f in FREQUENCIES:
            r=[p.solve(f,driven={0:1.}) for p in patches]
            quad.append(dict(host_quadrature=q_host,pzt_quadrature=q_body,frequency_hz=f,
                intact_voltage_v=r[0]['voltage_v'],defect_voltage_v=r[1]['voltage_v'],
                defect_induced_voltage_v=r[1]['voltage_v']-r[0]['voltage_v']))
        print('Quadrature limit',q_host,q_body,flush=True)
    save(out/'quadrature.json',quad)
    h=host();cell=cell_for(h.mesh);component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),mat,sectors=8)
    rows=[]
    for thickness in (0.,1e-6,.25e-6,.01e-6):
        body=component if thickness==0 else resolved_bond(component,thickness,Material(3e9,.35,1200))
        patch=OpenCoupledPatch(CoupledDefectReference(h,body,[(.003,.003),(.013,.009)]),cell)
        for f in FREQUENCIES:
            r=patch.solve(f,driven={0:1.});rows.append(dict(thickness_m=thickness,frequency_hz=f,
                voltage_v=r['voltage_v'],power_balance_relative=r['power_balance_relative'],linear_residual=r['residual']))
        print('Thin adhesive limit um:',thickness*1e6,flush=True)
    save(out/'bond-thickness-limit.json',dict(records=rows,
        warning='Synthetic limiting-sequence test, including unrealistically thin layers. Not chosen physical bond properties.'))
    save(out/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
