"""Geometry-only diagnostic pencils, not a new global stability certificate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from examples.defect_acceleration_check import save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_launch_geometry import make_mesh
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.config import Material
    from traxis.defect_component_optimized import isotropic_tensor
    from traxis.spectral_piezoelectric import element_matrices,basis
    import psutil
    cfg=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes());C=isotropic_tensor(Material(**cfg['host_material']));mat=SimpleNamespace(stress_charge=(C,np.zeros((3,6)),np.zeros((3,3))),density_kg_m3=cfg['host_material']['density_kg_m3']);rows=[]
    for mesh in cfg['meshes']:
        if psutil.virtual_memory().available<2.5*2**30:raise MemoryError('Assembly-only geometry workspace headroom insufficient')
        h,b=make_mesh(cfg,mesh);_,grad0,_=basis(2,1);scores=[]
        for first in range(0,len(h.hexahedra),512):
            ids=h.hexahedra[first:first+512];xyz=h.points_m[ids];J=np.einsum('qai,eij->eqaj',grad0,xyz-xyz[:,:1]);scores.extend(np.linalg.svd(J[:,0],compute_uv=False)[:,-1])
        chosen=np.argsort(scores)[:24];seen=set();cases=[]
        for idx in chosen:
            xyz=h.points_m[h.hexahedra[idx]];xyz-=xyz[0];key=np.round(xyz,12).tobytes()
            if key in seen:continue
            seen.add(key);K,ms,*_=element_matrices(xyz,mat,2,6);M=sparse.block_diag([ms]*3).toarray();_,ref,w=basis(2,6);J=ref@xyz;det=np.linalg.det(J);g=np.linalg.inv(J)@ref;Bz=np.zeros((len(w),6,81));Bz[:,4,:27]=g[:,2];Bz[:,3,27:54]=g[:,2];Bz[:,2,54:]=g[:,2];Z=np.einsum('qji,jk,qkl,q->il',Bz,C,Bz,w*det,optimize=True);ev=eigh(K,M,eigvals_only=True);H=350e-6/35280;regular=eigh(K,M+H*H/4*Z,eigvals_only=True);cases.append(dict(element=int(idx),extent_m=np.ptp(xyz,axis=0).tolist(),ordinary_local_LF2_cutoff_ns=2/np.sqrt(ev[-1])*1e9,IMEX_H_ns=H*1e9,IMEX_local_score=float(H*H*regular[-1]),IMEX_local_sufficient_pass=bool(H*H*regular[-1]<4),vertical_rayleigh_fraction_at_highest_mode=float((eigh(K,M,subset_by_index=(80,80))[1][:,0]@Z@eigh(K,M,subset_by_index=(80,80))[1][:,0])/ev[-1])))
        row=dict(mesh=mesh['id'],sampled_elements=cases,host_elements=len(h.hexahedra),selection='24 smallest center-Jacobian singular values, unique relative geometries only');rows.append(row);save(a.output/'qualification.json',dict(rows=rows,scope='Sampled complete-layout element geometry pencils only. A failing local sufficient bound is NOT proof of global instability; not a replacement stability certificate',full_plate_steps=0,component_steps=0,RunPod_operations=0));print('DIRECTIONAL ELEMENTS',mesh['id'],[(round(c['ordinary_local_LF2_cutoff_ns'],3),round(c['IMEX_local_score'],3)) for c in cases],flush=True);del h,b;gc.collect()

if __name__=='__main__':main()
