"""Independent 6-mm two-mesh assembly/reuse fixture; zero time steps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
from examples.defect_structured_study import validate,prepare
from examples.defect_h100_study import save,grid,ROOT

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/research/defect-h100-structured-two-mesh.json').read_bytes());cfg['geometry'].update(dimensions_m=[.006,.006],pzt_radius_m=.0001,patch_halfwidth_m=.0005,bulk_parent_spacing_m=.006,defect_diameter_m=.0004,defect_center_xy_m=[.003,.003]);cfg['ports'][0]['center_xy_m']=[.0015,.003];cfg['ports'][1]['center_xy_m']=[.0045,.003]
    cfg['meshes'][0]['subdivisions']=1;cfg['meshes'][1]['subdivisions']=2;cfg['requested_dt_s']=1e-11;cfg['recording_s']=840e-11;cfg['recording'].update(roi_grid=5,line_nodes=9,buffer_steps=64,animations=False);N,H=grid(cfg)
    receipt=out/'fixture-receipt.json';save(receipt,dict(qualified=True,method='fourth',H_s=H,test_fixture_only=True,scope='Conservative-step assembly plumbing only, not production temporal qualification'));cfg['temporal_receipt']=receipt.relative_to(ROOT).as_posix();validate(cfg);state=prepare(cfg,out)
    if not state['structured_preflight_verified'] or len(state['cases'])!=2:raise ArithmeticError('Two-mesh structured preparation not complete')
    if prepare(cfg,out)!=state:raise ArithmeticError('Preparation reuse changed state')
    save(out/'qualification.json',dict(cases=[dict(mesh=r['mesh'],n=r['n'],decision=r['decision'],mass=r['mass'],assembly_s=r['assembly_s'],screening_s=r['stability_screening_s']) for r in state['cases']],identical_prepare_reuse=True,full_plate_steps=0,component_steps=0,runpod_operations=0,scope='Independent 6-mm two-mesh assembly/scheduler fixture only'))
    print('Structured two-mesh preparation and reuse passed; zero time steps',flush=True)

if __name__=='__main__':main()
