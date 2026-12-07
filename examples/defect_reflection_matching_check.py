"""Independent 35-mm mass-only patches at actual production positions.

No plate assembly/transients, GPU work, or remote operations. Detect rounding
splits and independently check complete reflection-inverse reconstruction.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,gc,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree


def fixture(center,defect=False):
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_contact_coupon_research import base_patches
    from traxis.defect_atlas_extrusion import extrude_atlas
    from traxis.defect_mass_only_component import assemble
    cfg=json.loads(Path('configs/research/defect-h100-vram-two-mesh.json').read_bytes());mesh=cfg['meshes'][1]
    cfg['ports']=[] if defect else [dict(id='test',surface='top',center_xy_m=list(center),driven=False)]
    material=PiezoMaterial.from_profile(read_profile(Path(cfg['material_profile'])))
    scale=(.015 if defect else .0035)/.0008;patches,count,_=base_patches(material,.0175/scale);patches*=scale
    h=extrude_atlas(patches,6,mesh['host_z_m'],budget_bytes=1_000_000_000)
    b=extrude_atlas(patches[:count],6,mesh['pzt_z_m'],budget_bytes=1_000_000_000)
    if defect:
        from traxis.defect_component_transfer_research import recessed_host
        h=recessed_host(h,.0015)
    h.points_m[:,:2]+=center
    if np.ptp(h.points_m[:,:2],axis=0).max()>.03500001:raise ValueError('Bounded mass patch only')
    return assemble(h,b,cfg)[0]


def legacy_failures(xyz,center):
    delta=xyz.copy();delta[:,:2]-=center;keys=np.round(np.c_[abs(delta[:,:2]),delta[:,2]],13)
    _,labels=np.unique(keys,axis=0,return_inverse=True);bad=[]
    for g in np.unique(labels):
        ids=np.flatnonzero(labels==g);point=delta[ids[0]]
        expected=(1 if abs(point[0])<1e-12 else 2)*(1 if abs(point[1])<1e-12 else 2)
        if len(ids)!=expected:bad.append(dict(ids=ids.tolist(),relative_coordinates=delta[ids].tolist()))
    tree=cKDTree(delta);distances=[]
    for sx,sy in ((-1,1),(1,-1),(-1,-1)):
        target=delta.copy();target[:,:2]*=[sx,sy];distance,_=tree.query(target);distances.append(float(distance.max()))
    return bad,distances


def main():
    import psutil
    from scipy import sparse
    from traxis.defect_substructured_mass import scalar_coordinates
    from traxis.defect_reflection_mass import reflection_blocks
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--verify',action='store_true');args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Small mass-only patch needs local headroom')
    rows=[];mass_rows=[]
    for center,defect in [((.0175,.0175),False),((.15,.25),False),((.35,.25),False),((.25,.25),True)]:
        tick=time.perf_counter();p=fixture(np.asarray(center),defect);leaf=p.mass[0];xyz=scalar_coordinates(p)
        factors=[('core',leaf.matrix,xyz[leaf.reference.retained[leaf.core]])]+[(f'plane-{j}',r.a,xyz[r.ids[:,0]]) for j,r in enumerate(leaf.reference.parts)]
        rhs=np.random.default_rng(44).normal(size=(leaf.n,3));reference=leaf.solve(rhs) if args.verify else None
        for name,A,xy in factors:
            bad,distances=legacy_failures(xy,np.asarray(center));record=dict(center=center,defect=defect,factor=name,n=A.shape[0],legacy_bad_groups=len(bad),maximum_reflection_distance_m=distances)
            if bad:
                tag=f'{len(rows)}';sparse.save_npz(args.output/(tag+'-matrix.npz'),A);np.savez(args.output/(tag+'-coords.npz'),xyz=xy,center=center)
                record['example_split']=bad[0];record['saved_fixture']=tag
            if args.verify:
                Q,inv,report=reflection_blocks(A,xy,np.asarray(center))
                def solve(value,Q=Q,inv=inv):
                    return sum((q@(v@(q.T@value)) for q,v in zip(Q,inv)),np.zeros_like(value))
                probe=np.random.default_rng(45).normal(size=(A.shape[0],3));wanted=sparse.linalg.splu(A.tocsc()).solve(probe)
                error=float(np.linalg.norm(solve(probe)-wanted)/np.linalg.norm(wanted))
                if error>2e-11:raise ArithmeticError(('Independent factor inverse mismatch',record,error))
                record.update(factor_relative_error=error,certificate=report)
                if name=='core':leaf.factor=SimpleNamespace(solve=solve)
                else:leaf.reference.parts[int(name.split('-')[1])].factor=SimpleNamespace(solve=solve)
            rows.append(record);print(record,flush=True)
        if args.verify:
            result=leaf.solve(rhs);error=float(np.linalg.norm(result-reference)/np.linalg.norm(reference));residual=float(np.linalg.norm(p.scalar_mass@result-rhs)/np.linalg.norm(rhs))
            if max(error,residual)>2e-11:raise ArithmeticError(('Coupled consistent mass mismatch',error,residual))
            mass_rows.append(dict(center=center,defect=defect,scalar_dofs=leaf.n,relative_error=error,matrix_residual=residual));print('COMPLETE MASS',mass_rows[-1],flush=True)
        print('PATCH seconds',time.perf_counter()-tick,flush=True);del p,leaf,xyz,factors,A,xy;gc.collect()
        (args.output/'diagnosis.json').write_text(json.dumps(dict(rows=rows,complete_mass=mass_rows,scope=__doc__,full_plate_steps=0,RunPod_operations=0),indent=2)+'\n')

if __name__=='__main__':main()
