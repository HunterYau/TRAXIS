"""Rendering benchmark from an EXISTING recorded 6-mm component, no PDE."""
import argparse,json,shutil,time
from pathlib import Path
import numpy as np


def main():
    import h5py
    from traxis.defect_accelerated_time import burst_sources
    from traxis.defect_fullplate_runtime import reconstruct_study
    from traxis.defect_scientific_post import figures
    from traxis.defect_parallel_figures import figures as parallel
    from traxis.defect_cached_forms import file_sha
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    data=json.loads((a.input/'component-recording-config.json').read_bytes());cfg=data['config'];N=data['N'];H=data['H_s'];src,forcing=burst_sources(cfg,N,H);cfg['recording']['animations']=False
    # Both labels intentionally copy ONE saved component: this is a renderer
    # identity test, never claimed as two different converged meshes.
    cfg['meshes']=[dict(cfg['meshes'][0],id='component-original'),dict(cfg['meshes'][0],id='component-identical-copy')]
    original=a.input/'structured'
    with np.load(original/'phase-0/waveforms.npz') as z:kernel=z['waveform_v']
    waves=reconstruct_study(kernel[None],forcing,np.array([1.,0.]),[0])
    for mode in ('sequential','parallel'):
        run=a.output/mode
        for mesh in cfg['meshes']:
            folder=run/'runs'/mesh['id'];folder.mkdir(parents=True,exist_ok=True);shutil.copyfile(original/'reconstructed-fields.h5',folder/'reconstructed-fields.h5')
            for f,v in waves.items():
                v=v.copy();v[:,0]=src[f];dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);np.savez(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v)
    t=time.perf_counter();figures(a.output/'sequential',cfg);serial=time.perf_counter()-t
    t=time.perf_counter();profile=parallel(a.output/'parallel',cfg,workers=2);concurrent=time.perf_counter()-t
    pngs=sorted((a.output/'sequential/figures').glob('*.png'));same={p.name:file_sha(p)==file_sha(a.output/'parallel/figures'/p.name) for p in pngs}
    if not all(same.values()):raise ArithmeticError('Parallel rendering changed actual pixels')
    result=dict(scope='Existing 6-mm/512-step saved component renderer test, animations disabled; NOT plate convergence',source=str(a.input),source_field_sha256=file_sha(original/'reconstructed-fields.h5'),sequential_s=serial,parallel_s=concurrent,speedup=serial/concurrent,png_bitwise=same,profile=profile,full_plate_transients=0,new_component_transients=0,RunPod_operations=0)
    (a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
