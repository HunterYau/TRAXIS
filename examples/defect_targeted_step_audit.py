"""Actual two-layout geometry/element pencils ONLY, no global solver/steps."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from examples.defect_acceleration_check import save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_launch_geometry import make_mesh
    from traxis.defect_launch_stability import bound
    from traxis.defect_symmetric_component import verify_mesh_reflection
    from traxis.config import Material
    from traxis.piezoelectric import PiezoMaterial,read_profile
    import psutil
    cfg=json.loads(Path('configs/research/defect-h100-optimized-two-mesh.json').read_bytes());rows=[]
    for mesh in cfg['meshes']:
        if psutil.virtual_memory().available<2*2**30:raise MemoryError('Geometry-only preflight actual host headroom')
        tick=time.perf_counter();h,b=make_mesh(cfg,mesh);reflection=[verify_mesh_reflection(h,.25),verify_mesh_reflection(b,0.)];parts={}
        for region in ('aluminum','PZT'):
            hh=SimpleNamespace(points_m=h.points_m,hexahedra=h.hexahedra if region=='aluminum' else np.empty((0,27),int));bb=SimpleNamespace(points_m=b.points_m,hexahedra=b.hexahedra if region=='PZT' else np.empty((0,27),int))
            p=SimpleNamespace(host_mesh=hh,body_mesh=bb,host_tensor=SimpleNamespace(mesh=hh,quadrature=6),body_tensor=SimpleNamespace(mesh=bb),host_material=Material(**cfg['host_material']),pzt_material=PiezoMaterial.from_profile(read_profile(Path(cfg['material_profile']))));c=bound(p,a.output/'cache');parts[region]=c
        rows.append(dict(mesh=mesh['id'],regions=parts,reflection=reflection,diagnostic_wall_s=time.perf_counter()-tick,full_plate_steps=0,assembled_global_solver=False));save(a.output/'audit.json',dict(rows=rows,runpod_operations=0));print('ELEMENT AUDIT',mesh['id'],{k:v['uniform_dt_cutoff_s']*1e9 for k,v in parts.items()},flush=True);del h,b,p;gc.collect()

if __name__=='__main__':main()
