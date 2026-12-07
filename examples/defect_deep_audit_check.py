"""Bounded two-layout preparation failure/recovery; zero propagation steps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,functools,json,time
from pathlib import Path
from unittest.mock import patch
from examples.defect_h100_study import ROOT,grid,save
from examples.defect_vram_study import prepare
from traxis.defect_setup_reuse import build
from traxis.defect_run_integrity import validate_cases


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/research/defect-h100-vram-two-mesh.json').read_bytes())
    cfg['geometry'].update(dimensions_m=[.006,.006],pzt_radius_m=.0001,patch_halfwidth_m=.0005,bulk_parent_spacing_m=.006,defect_diameter_m=.0004,defect_center_xy_m=[.003,.003])
    cfg['ports'][0]['center_xy_m']=[.0015,.003];cfg['ports'][1]['center_xy_m']=[.0045,.003]
    cfg['meshes'][0]['subdivisions']=1;cfg['meshes'][1]['subdivisions']=2
    cfg['requested_dt_s']=1e-11;cfg['recording_s']=840e-11;cfg['recording'].update(roi_grid=5,line_nodes=9,buffer_steps=64,animations=False)
    N,H=grid(cfg);receipt=out/'fixture-temporal.json';save(receipt,dict(qualified=True,method='fourth',H_s=H,test_fixture_only=True));cfg['temporal_receipt']=receipt.relative_to(ROOT).as_posix()
    base=functools.partial(build,cache_directory=out/'setup-cache');calls=[]
    from traxis import defect_launch_stability as stability
    original_bound=stability.bound
    def screen(plate,cache):return original_bound(plate,out/'stability-cache')
    def checked_prepare(builder):
        with patch.object(stability,'bound',screen):return prepare(cfg,out,builder=builder)
    def interrupted(config,mesh):
        calls.append(mesh['id'])
        if mesh['id']=='fine':raise RuntimeError('Injected fine assembly interruption')
        return base(config,mesh)
    try:checked_prepare(interrupted)
    except RuntimeError as error:
        if str(error)!='Injected fine assembly interruption':raise
    else:raise AssertionError('Missing injected interruption')
    if calls!=['coarse','fine'] or (out/'prepared.json').exists():raise AssertionError('Incomplete preparation was incorrectly committed')
    before=json.loads((out/'preparation-checkpoint.json').read_bytes());coarse=before['cases'][0];validate_cases(cfg,before,complete=False);calls=[]
    def resumed(config,mesh):calls.append(mesh['id']);return base(config,mesh)
    state=checked_prepare(resumed);validate_cases(cfg,state)
    if calls!=['fine'] or state['cases'][0]['assembly_s']!=coarse['assembly_s']:raise ArithmeticError('Completed coarse preparation was repeated')
    calls=[];again=checked_prepare(resumed)
    if calls or again!=state:raise ArithmeticError('Completed preparation receipt was not reused exactly')
    save(out/'qualification.json',dict(scope=__doc__,two_completed_meshes=[r['mesh'] for r in state['cases']],coarse_repeated=False,full_completed_preparation_reused=True,decisions=[r['decision'] for r in state['cases']],full_plate_steps=0,component_steps=0,RunPod_operations=0))
    print('PREPARATION RECOVERY PASS; ZERO PROPAGATION STEPS',flush=True)

if __name__=='__main__':main()
