"""Targeted high-order nodal versus weak interface check; no full plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
from traxis.defect_contact_research import mortar_reference
from traxis.defect_bond_research import curved_component
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,cell_for,CENTERS
from examples.defect_physics_audit import ROOT,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Use new project outputs directory')
    out.mkdir(parents=True);start=time.perf_counter()
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),material,sectors=8);rows=[]
    for p in (3,4):
        for defective in (False,True):
            h=host(defective,order=p);model=mortar_reference(h,component,CENTERS,quadrature=12,subdivisions=1)
            patch=OpenCoupledPatch(model,cell_for(h.mesh))
            for f in (50000,300000):
                r=patch.solve(f,driven={0:1.});rows.append(dict(order=p,defective=defective,frequency_hz=f,
                    voltage_v=r['voltage_v'],power_balance_relative=r['power_balance_relative'],linear_residual=r['residual'],
                    maximum_projection_weak_residual=max(v['weak_residual_relative'] for v in model.contact_integrals)))
            print('High-order weak interface:',p,defective,flush=True);save(out/'responses.json',rows)
    save(out/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,
        full_plate_simulations=0,runpod_operations=0,interface_quadrature=12))


if __name__=='__main__':main()
