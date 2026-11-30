"""Fixed-geometry Q3/Q4 small coupled-waveguide checks. Not a full plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,time,json
from pathlib import Path
import numpy as np
import psutil
from traxis.defect_bond_research import curved_component
from traxis.defect_scattering_diagnostics import mechanical_reference,traction_residuals
from traxis.defect_ports_research import OpenCoupledPatch
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host,cell_for,study_case,MAT
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if (out.exists() and not args.resume) or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Use new project outputs directory or explicit --resume')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError('3 GiB available required; estimated peak below 1.5 GiB')
    out.mkdir(parents=True,exist_ok=args.resume);start=time.perf_counter()
    m=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component=curved_component(DiskGeometry((0,0),.0008,.0002,'top',1),m,sectors=8)
    controls=json.loads((out/'mechanical-controls.json').read_text()) if (out/'mechanical-controls.json').exists() else []
    tractions=json.loads((out/'traction.json').read_text()) if (out/'traction.json').exists() else []
    for p in (3,4):
        if (all((out/f'q{p}-{state}.json').exists() and len(json.loads((out/f'q{p}-{state}.json').read_text())['records'])==24 for state in ('intact','defect'))
                and sum(row['order']==p for row in controls)==18 and sum(row['order']==p for row in tractions)==6):
            print(f'Preserved completed Q{p} component results; not repeated',flush=True);continue
        for defective in (False,True):
            name=f'q{p}-'+('defect' if defective else 'intact');h=host(defective,order=p)
            rows,patch=study_case(name,h,component,out)
            if not defective:
                empty=OpenCoupledPatch(mechanical_reference(h),patch.cell)
                for f in FREQUENCIES:
                    for mode in ('S0','A0','SH0'):
                        r=empty.solve(f,incident=mode);controls.append(dict(order=p,frequency_hz=f,mode=mode,
                            reflected_power_fraction=r['reflected_fraction'],power_balance_relative=r['power_balance_relative']))
            else:
                for f in FREQUENCIES:
                    data=np.load(out/f'{name}-{f}-S0.npz')
                    r=traction_residuals(h.mesh,data['displacement_m'][:3*len(h.mesh.points_m)],MAT,
                        quadrature=12,corner_distance_m=.00012)
                    tractions.append(dict(order=p,frequency_hz=f,summary=r['summary']))
        save(out/'mechanical-controls.json',controls);save(out/'traction.json',tractions)
    save(out/'summary.json',dict(completed=True,current_invocation_seconds=time.perf_counter()-start,resumed=args.resume,
        peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        full_plate_simulations=0,runpod_operations=0,geometry_and_materials_unchanged=True))


if __name__=='__main__':main()
