"""Two copies of ONE genuine 6-mm component, postprocessing identity test.

No new transients. Identity overlays verify data plumbing, never convergence.
"""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np
from examples.defect_h100_study import save,sha
from examples.defect_optimized_study import archive_sources,reconstruct
from traxis.defect_fullplate_runtime import atomic_npz

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--recording',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    state=json.loads((a.recording/'component-recording-config.json').read_bytes());cfg=state['config'];N=state['N'];H=state['H_s'];cfg['integration']=dict(method='fourth',stages=2,nu=.05);cfg['lts_ratio']=1;cfg['recording']['animations']=False
    cfg['meshes']=[dict(id='component-copy-a',subdivisions=1,host_z_m=[0.,.0015,.003175],pzt_z_m=[0.,.0002]),dict(id='component-copy-b',subdivisions=1,host_z_m=[0.,.0015,.003175],pzt_z_m=[0.,.0002])]
    from traxis.defect_launch_geometry import build
    p=build(cfg,cfg['meshes'][0])
    if p.n>20000 or max(cfg['geometry']['dimensions_m'])>.006000001:raise ValueError('Component archive only')
    state['source_sha256']=archive_sources(cfg,N,H,a.output)
    for mesh in cfg['meshes']:
        folder=a.output/'runs'/mesh['id'];folder.mkdir(parents=True,exist_ok=True);shutil.copytree(a.recording/'fourth/phase-0',folder/'phase-0',dirs_exist_ok=True)
        save(folder/'operator-metadata.json',dict(caps_f=p.cap.tolist(),N=N,H_s=H,integration=cfg['integration']))
        dest=a.output/'meshes'/mesh['id'];dest.mkdir(parents=True,exist_ok=True);atomic_npz(dest/'mesh.npz',host_points_m=p.host_mesh.points_m,host_cells=p.host_mesh.hexahedra,body_points_m=p.body_mesh.points_m,body_cells=p.body_mesh.hexahedra)
    reconstruct(state,a.output)
    # Recovery of derived data must not require propagation. Move a generated
    # file to a preserved backup, recover, and compare its numerical arrays.
    path=a.output/'runs/component-copy-a/100khz/waveforms.npz';backup=path.with_suffix('.preserved.npz');path.rename(backup);reconstruct(state,a.output)
    with np.load(path) as x,np.load(backup) as y:
        for k in x:np.testing.assert_array_equal(x[k],y[k])
    folder=path.parents[1];fields=folder/'reconstructed-fields.h5';save(folder/'complete.json',dict(file_sha256={fields.name:sha(fields),'phase-0/status.json':sha(folder/'phase-0/status.json')}));fields.rename(fields.with_suffix('.preserved.h5'));reconstruct(state,a.output)
    done=json.loads((folder/'complete.json').read_bytes())
    if done['file_sha256'][fields.name]!=sha(fields) or not done['derived_data_recovery_without_propagation']:raise AssertionError('Derived-data recovery receipt not updated')
    raw=folder/'phase-0/status.json';saved=raw.read_bytes();raw.write_bytes(saved+b' ')
    try:reconstruct(state,a.output)
    except ValueError:pass
    else:raise AssertionError('Changed physical kernel metadata was accepted')
    finally:raw.write_bytes(saved)
    from traxis.defect_scientific_post import figures,geometry_and_snapshots,convergence_figures
    from examples.defect_complete_study import compare_all
    plotcfg=dict(cfg,frequencies_hz=[100000]);figures(a.output,plotcfg);geometry_and_snapshots(a.output,plotcfg)
    with np.load(path) as f:v=f['voltage_v'];metrics=compare_all(v,v,cfg,H,H,100000,a.output/'identity-comparison')
    convergence_figures(a.output,dict(comparisons=[metrics]))
    save(a.output/'SMALL-COMPONENT-ONLY.json',dict(scope='Two copies of the SAME genuine 6-mm record. Source-specific fourth-order recovery, figures/VTK and identity metrics only; NOT mesh convergence or full-plate results',elapsed_s=time.perf_counter()-start,full_plate_simulations=0,runpod_operations=0));p.close()

if __name__=='__main__':main()
