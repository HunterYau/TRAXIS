"""Change only receiver-1 tie in the completed 16-mm component fixture."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,time
from copy import copy
from pathlib import Path
import numpy as np
from scipy import sparse
from traxis.defect_local_refinement_research import LocalContactHost,couple_local
from traxis.defect_contact_research import contact_integrals
from traxis.defect_bond_research import curved_component
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,cell_for,MAT,CENTERS
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def projected_receiver(local,component,original,quadrature,port=1):
    """Same component Ksc/M/g/C. Replace one nodal trace by integrated L2 tie."""
    integral=contact_integrals(local.expanded_mesh,component,np.asarray(CENTERS[port]),quadrature=quadrature,subdivisions=4)
    contact=integral['projection']@local.prolongation
    ns=local.n;n=len(component.mesh.points_m);nf=len(component.free);nd=original.ndof
    coo=contact.tocoo();rr=[];cc=[];vv=[]
    for c in range(3):
        rr.extend(component.lower[coo.row]+c*n);cc.extend(coo.col+c*ns);vv.extend(coo.data)
        rr.extend(component.free+c*n);cc.extend(3*ns+port*3*nf+c*nf+np.arange(nf));vv.extend(np.ones(nf))
    t=sparse.coo_matrix((vv,(rr,cc)),shape=(3*n,nd)).tocsr();old=original.maps[port]
    k=sparse.csr_matrix(component.stiffness);m=sparse.block_diag([component.scalar_mass]*3,format='csr')
    result=copy(original);result.k=(original.k+t.T@k@t-old.T@k@old).tocsr();result.m=(original.m+t.T@m@t-old.T@m@old).tocsr()
    result.g=original.g.copy();result.g[:,port]=t.T@component.g
    result.maps=list(original.maps);result.maps[port]=t
    result.contact_maps=list(original.contact_maps);result.contact_maps[port]=contact
    return result,integral


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fixture',choices=['q3-receiver','q2-both'],default='q3-receiver')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or out.exists():raise ValueError('New project output directory required')
    out.mkdir(parents=True)
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),
        PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json')),sectors=8)
    divisions_list=(2,4) if args.fixture=='q3-receiver' else (4,6)
    ports=[1] if args.fixture=='q3-receiver' else [0,1]
    order=3 if args.fixture=='q3-receiver' else 2
    bounds=[.006,0,.010,.004] if order==3 else [0,0,.010,.004]
    for divisions in divisions_list:
        for defective in (False,True):
            name=f'receiver-{divisions}-'+('defect' if defective else 'intact');folder=out/name;folder.mkdir()
            tick=time.perf_counter();base=host(defective,order=order)
            local=LocalContactHost(base,MAT,bounds,[CENTERS[j] for j in ports],cells_per_width=divisions,max_joint_dofs=13000-3*len(component.free)*8)
            original=couple_local(local,component,CENTERS);model=original;integrals=[]
            for j in ports:
                model,integral=projected_receiver(local,component,model,8,j);integrals.append(integral)
            patch=OpenCoupledPatch(model,cell_for(base.mesh))
            save(folder/'configuration.json',dict(host=local.report,quadrature=8,subdivisions=4,
                changed_ports=ports,fixture=args.fixture,initialization_seconds=time.perf_counter()-tick,weak_residual_relative=max(i['weak_residual_relative'] for i in integrals)))
            for f in FREQUENCIES:
                tick=time.perf_counter();r=patch.solve(f,driven={0:1.})
                if r['residual']>1e-8 or r['power_balance_relative']>1e-6:raise ArithmeticError('Projected tie fails algebraic/power criteria')
                np.savez_compressed(folder/f'{f}.npz',voltage_v=r['voltage_v'],displacement_m=r['displacement'])
                save(folder/f'{f}.json',dict(frequency_hz=f,voltage_v=r['voltage_v'],solve_seconds=time.perf_counter()-tick,
                    power_balance_relative=r['power_balance_relative'],residual=r['residual']))
                print(name,f//1000,'kHz complete',flush=True)
            if divisions==divisions_list[-1] and defective:
                check=original;refined=[]
                for j in ports:
                    check,more=projected_receiver(local,component,check,10,j);refined.append(more)
                rr=OpenCoupledPatch(check,cell_for(base.mesh)).solve(300000,driven={0:1.})
                last=np.load(folder/'300000.npz')['voltage_v']
                save(out/'quadrature-check.json',dict(frequency_hz=300000,quadrature_first=8,quadrature_second=10,subdivisions=4,
                    projection_relative=max(float(sparse.linalg.norm(b['projection']-a['projection'])/sparse.linalg.norm(b['projection'])) for a,b in zip(integrals,refined)),
                    all_receivers_voltage_relative_percent=float(100*np.linalg.norm(last[1:]-rr['voltage_v'][1:])/np.linalg.norm(rr['voltage_v'][1:])),
                    selected_receiver_voltage_relative_percent=float(100*abs(last[1]-rr['voltage_v'][1])/abs(rr['voltage_v'][1])),voltage_v=rr['voltage_v']))
            del patch,model,original,local,base;gc.collect()
    save(out/'completed.json',dict(completed=True,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
