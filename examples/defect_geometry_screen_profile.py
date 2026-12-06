"""Actual production geometry + element certificate ONLY; no coupled solver.

Does not assemble a plate K/M, create time states, integrate or contact RunPod.
The unchanged certificate can later be reused only on an exact signature hit.
"""
import argparse,gc,json,time
from pathlib import Path
from types import SimpleNamespace
from examples.defect_h100_study import ROOT,save,sha


def main():
    import psutil
    from traxis.defect_launch_geometry import make_mesh,topology_counts
    from traxis.defect_launch_stability import bound,signature
    from traxis.config import Material
    from traxis.piezoelectric import PiezoMaterial,read_profile
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);cfg=json.loads((ROOT/'configs/research/defect-h100-regional-two-mesh.json').read_bytes());rows=[]
    for mesh in cfg['meshes']:
        counts=topology_counts(cfg,mesh);forecast=counts['host_nodes']*600
        if forecast>min(.5*psutil.virtual_memory().available,2*2**30):raise MemoryError('Geometry-only local memory forecast does not fit')
        print('GEOMETRY AND ELEMENT SCREEN ONLY',mesh['id'],counts,flush=True);t=time.perf_counter();h,b=make_mesh(cfg,mesh);generation=time.perf_counter()-t
        p=SimpleNamespace(host_mesh=h,body_mesh=b,host_material=Material(**cfg['host_material']),pzt_material=PiezoMaterial.from_profile(read_profile(ROOT/cfg['material_profile'])),host_tensor=SimpleNamespace(mesh=h,quadrature=6),body_tensor=SimpleNamespace(mesh=b,quadrature=6));key=signature(p);cache=ROOT/'docs/evidence/defect-launch-preparation/stability-cache';t=time.perf_counter();certificate=bound(p,cache);screen=time.perf_counter()-t;t=time.perf_counter();again=bound(p,cache);reuse=time.perf_counter()-t
        if certificate['lambda_upper_s2']!=again['lambda_upper_s2'] or not again['cache_reused']:raise ArithmeticError('Certificate reuse mismatch')
        row=dict(mesh=mesh['id'],counts=counts,geometry_generation_s=generation,certificate_screen_s=screen,certificate_was_already_cached=certificate['cache_reused'],cached_screen_s=reuse,certificate=certificate,certificate_signature=key,cache_file_sha256=sha(cache/(key+'.json')),host_rss_bytes=psutil.Process().memory_info().rss);rows.append(row);save(a.output/'qualification.json',dict(rows=rows,plate_transients=0,component_transients=0,assembled_plate_matrices=False,RunPod_operations=0));print(json.dumps(row),flush=True);del p,h,b;gc.collect()

if __name__=='__main__':main()
