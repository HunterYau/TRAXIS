"""Geometry smoothness and fixed-Q4 geometry sensitivity, component only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from traxis.tensor_hex import line_rule
from traxis.recess_hex import lagrange_values
from traxis.defect_bond_research import curved_component
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.recess_geometry_reference import circle_reference
from examples.defect_physics_phase2 import host,study_case
from examples.defect_physics_audit import ROOT,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Use new project outputs directory')
    out.mkdir(parents=True);start=time.perf_counter();geometry=[]
    for degree,count in ((2,1),(2,2),(2,4),(3,1),(3,12),(4,1),(4,4)):
        nodes=line_rule(degree)[0];theta=-np.pi/4+(nodes+1)*np.pi/(4*count)
        controls=np.c_[np.cos(theta),np.sin(theta)];derivative=lagrange_values(degree,np.array([-1.,1.]))[1]@controls
        derivative/=np.linalg.norm(derivative,axis=1)[:,None]
        angle=np.pi/(2*count);rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        last,first=derivative[1],derivative[0]@rotation.T
        jump=float(np.degrees(np.arctan2(np.linalg.det(np.stack([last,first])),last@first)))
        area,radius_error=circle_reference(1.,degree,count)
        geometry.append(dict(degree=degree,arcs_per_quadrant=count,tangent_jump_deg=jump,
            area_error_percent=float(100*abs(area/np.pi-1)),radius_error_percent=100*radius_error))
    save(out/'geometry-smoothness.json',geometry)
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),material,sectors=8)
    for defective in (False,True):
        name='q4g4-'+('defect' if defective else 'intact')
        study_case(name,host(defective,order=4,geometry_order=4),component,out,modal=False)
    save(out/'summary.json',dict(completed=True,total_seconds=time.perf_counter()-start,
        full_plate_simulations=0,runpod_operations=0,
        note='Fixed Q4 displacement, physical target circle unchanged, only polynomial geometry degree changes'))


if __name__=='__main__':main()
