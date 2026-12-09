"""Read-only location/independent tracking audit and future observation preflight."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from traxis.config import Material
from traxis.modal_arrival import packet_track
from traxis.modal_pipeline import polarization_histories,analysis_window
from traxis.modal_recording import append_modal_observations
from examples.qualify_modal_arrivals import clean


def main():
    import h5py,psutil
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    if out.exists() or out.resolve().is_relative_to(a.run.resolve()):raise ValueError('Use a fresh separate audit folder')
    out.mkdir(parents=True);state=json.loads((a.run/'prepared.json').read_bytes());cfg=state['config'];result=dict(requests=[],tracks=[],future_plans=[],new_plate_steps=0,RunPod_operations=0)
    for mesh in ('coarse','fine'):
        folder=a.run/'runs'/mesh;meta=json.loads((folder/'phase-0/science/probe-metadata.json').read_bytes())
        with np.load(a.run/'meshes'/mesh/'mesh.npz',allow_pickle=False) as z:points=z['host_points_m'];cells=z['host_cells']
        top=np.flatnonzero(abs(points[:,2]-points[:,2].max())<1e-13);tree=cKDTree(points[top,:2]);c=np.asarray(cfg['geometry']['defect_center_xy_m']);span=cfg['recording']['roi_halfwidth_m'];ng=cfg['recording']['roi_grid'];axes=[np.linspace(v-span,v+span,ng) for v in c]
        grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,2);sources=np.array([p['center_xy_m'] for p in cfg['ports']]);line=np.c_[np.linspace(sources[:,0].min(),sources[:,0].max(),cfg['recording']['line_nodes']),np.full(cfg['recording']['line_nodes'],sources[0,1])]
        target=np.vstack([grid,line]);distance,j=tree.query(target);nodes=top[j];lookup={v:i for i,v in enumerate(meta['host_node_ids'])};seen={};records=[]
        for i,(requested,node,d) in enumerate(zip(target,nodes,distance)):
            records.append(dict(kind='ROI' if i<len(grid) else 'line',requested_xy_m=requested.tolist(),actual_xyz_m=points[node].tolist(),distance_m=float(d),host_node_id=int(node),
                recorded_column_index=lookup.get(int(node)),duplicate_request_of=seen.get(int(node)),omitted_from_saved_unique_nodes=int(node) not in lookup));seen.setdefault(int(node),i)
        result['requests'].append(dict(mesh=mesh,requested_points=len(records),unique_selected_nodes=len(seen),duplicate_requests=len(records)-len(seen),maximum_selection_distance_m=float(distance.max()),
            missing_unique_nodes=sum(v['omitted_from_saved_unique_nodes'] for v in records),records=records))
        with h5py.File(folder/'reconstructed-fields.h5') as h:
            xyz=h['coordinates_m'][:];t=h['time_s'][:]
            for fc in cfg['frequencies_hz']:
                u=h[str(fc)]['displacement_m'][:]
                for name,lo,hi in (('upstream',.17,.231),('downstream',.269,.33)):
                    ids=np.flatnonzero((xyz[:,0]>=lo)&(xyz[:,0]<=hi)&(abs(xyz[:,1]-.25)<1e-12));ids=ids[np.argsort(xyz[ids,0])];x=xyz[ids,0]
                    proxy,info=polarization_histories(t,u[:,ids,:]*analysis_window(t,80e-6)[:,None,None],fc)
                    for j,mode in enumerate(('S0','A0')):
                        track=packet_track(x,t,proxy[:,:,j],interval=(0.,80e-6));result['tracks'].append(dict(mesh=mesh,frequency_hz=fc,region=name,mode=mode,track=track,
                            polarization=info,independent_of_fitted_wavenumbers=True,limitations='Forward-polarization proxy tracking; backward/oblique waves leak. It does not independently prove modal separation.'))
        # Observation assembly only on the archived coordinates/connectivity.
        # No K/M assembly, stability solve, physical state or time step.
        config=json.loads(Path('configs/research/modal-history-recording.example.json').read_bytes())['recording']['modal_histories'];config['enabled']=True
        forecast=points.nbytes+cells.nbytes+3*len(points)*20+256*2**20
        if forecast>.5*psutil.virtual_memory().available:raise MemoryError('Observation-only preflight exceeds local available-memory budget')
        host=SimpleNamespace(points_m=points,hexahedra=cells,element_nodes=cells,geometry_points_m=points,geometry_elements=cells,order=2,geometry_order=2);n=3*len(points)
        plate=SimpleNamespace(host_mesh=host,host_material=Material(**cfg['host_material']),hmap=sparse.eye(n,format='csr'),n=n);tick=time.perf_counter();R,m=append_modal_observations(plate,sparse.csr_matrix((0,n)),dict(units=[]),config);elapsed=time.perf_counter()-tick;columns=R.shape[0];samples=58801
        result['future_plans'].append(dict(mesh=mesh,assembly_only_s=elapsed,extra_columns=columns,extra_observer_nnz=R.nnz,estimated_uncompressed_bytes_per_run=samples*columns*8,
            extra_GPU_ring_buffer_bytes=cfg['recording']['buffer_steps']*columns*8,source='Actual archived Q2 mesh observation-only assembly; no physical simulation or final higher-order memory-fit claim',metadata=m['modal_histories']))
        del R,plate,host,points,cells
        print('LOCATION/TRACKING/OBSERVATION AUDIT',mesh,'complete',flush=True)
    (out/'results.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
