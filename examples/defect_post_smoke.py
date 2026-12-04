"""Postprocess genuine saved small-component kernels; never fabricate a plate."""
import argparse,copy,json,shutil,time
from pathlib import Path
import numpy as np
from examples.defect_launch_local_check import component
from examples.defect_h100_study import sources,save
from traxis.defect_fullplate_runtime import reconstruct_study,atomic_npz
from traxis.defect_scientific_post import reconstruct_probes,figures,geometry_and_snapshots,convergence_figures


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--recording',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1];cfg=json.loads((root/'configs/research/defect-h100-two-mesh.json').read_bytes());plate=component()
    if plate.n>1800:raise ValueError('Small component only')
    cfg=copy.deepcopy(cfg);cfg['ports']=plate.ports;cfg['geometry'].update(dimensions_m=[.006,.006],defect_center_xy_m=[.003,.003],thickness_m=.003175)
    cfg['meshes']=[dict(id='component-copy-a',host_z_m=[0.,.003175],pzt_z_m=[0.,.0002]),dict(id='component-copy-b',host_z_m=[0.,.003175],pzt_z_m=[0.,.0002])]
    cfg['recording'].update(animations=True,vtk_snapshot_count=1)
    cfg['recording_s']=512e-9;cfg['lts_ratio']=1;H=1e-9;N=512;src=sources(cfg,N,H)
    with np.load(a.recording/'waveforms.npz') as z:kernel=z['waveform_v']
    voltage=reconstruct_study(kernel[None],src,np.array([1.,0.]),[0]);tick=time.perf_counter()
    for spec in cfg['meshes']:
        mid=spec['id'];folder=a.output/'runs'/mid;folder.mkdir(parents=True,exist_ok=True);shutil.copytree(a.recording,folder/'phase-0',dirs_exist_ok=True)
        for f,v in voltage.items():
            path=folder/f'{f//1000}khz';path.mkdir();atomic_npz(path/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v)
        reconstruct_probes(folder,src,1,np.array([1.,0.]),plate.cap,[0],8*H)
        mesh=a.output/'meshes'/mid;mesh.mkdir(parents=True,exist_ok=True);atomic_npz(mesh/'mesh.npz',host_points_m=plate.host_mesh.points_m,host_cells=plate.host_mesh.hexahedra,body_points_m=plate.body_mesh.points_m,body_cells=plate.body_mesh.hexahedra)
    # One frequency exercises all figure/video paths; all six were reconstructed.
    plotting=dict(cfg,frequencies_hz=[100000]);figures(a.output,plotting);geometry_and_snapshots(a.output,plotting)
    from examples.defect_complete_study import compare_all
    rows=[compare_all(voltage[100000],voltage[100000],cfg,H,H,100000,a.output/'identity-comparison')]
    convergence_figures(a.output,dict(comparisons=rows))
    save(a.output/'SMALL-COMPONENT-ONLY.json',dict(scope='Two copies of the SAME genuine 6-mm component record, postprocessing identity smoke test ONLY; not mesh-convergence evidence',
        source=str(a.recording),reconstructed_frequencies_hz=cfg['frequencies_hz'],elapsed_s=time.perf_counter()-tick,
        full_plate_simulations=0,synthetic_waveforms_generated=False,runpod_operations=0))
    print('Genuine component postprocessing smoke complete',time.perf_counter()-tick,flush=True)
if __name__=='__main__':main()
