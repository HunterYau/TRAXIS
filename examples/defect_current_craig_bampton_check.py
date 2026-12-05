"""Actual 7x0.2-mm geometry: coupled-mass Craig--Bampton adaptation.

Only the independent bounded 9-mm coupon; analytical all-mode 350-us check.
No production PZT truncation, plate propagation or RunPod operations.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh,cho_factor,cho_solve,cholesky,solve_triangular,qr
from scipy.sparse.linalg import splu
from examples.defect_current_geometry_time_check import make_coupon
from examples.defect_targeted_modes import DrivenModal
from examples.defect_acceleration_check import save
from traxis.defect_modal_validation import ModalCoupon
from traxis.stable_modal_norm_research import stable_compare

def basis(model,order):
    nb=len(model.body.points_m);a=model.body_tensor.assemble(*model.pzt_material.stress_charge,model.pzt_material.density_kg_m3);bi=a.coupling[:,model.inside];K=a.stiffness.toarray()+bi@splu(model.di).solve(bi.T.toarray());M=a.mass.toarray();lower=np.flatnonzero(abs(model.body.points_m[:,2])<1e-14);b=np.concatenate([lower+axis*nb for axis in range(3)]);i=np.setdiff1d(np.arange(3*nb),b);Kii=K[np.ix_(i,i)];Mii=M[np.ix_(i,i)];cf=cho_factor(Kii,lower=True);psi=-cho_solve(cf,K[np.ix_(i,b)]);ev,V=eigh(Kii,Mii);count=32
    while count<len(ev) and abs(ev[count]/ev[count-1]-1)<1e-7:count+=1
    L=cholesky(Mii,lower=True);phi=V[:,:count];extra=[];g=np.asarray(a.coupling@model.psi)
    if order>=0:extra.append(cho_solve(cf,g[i])[:,None])
    xy=model.body.points_m[b%nb,:2]/.0035;axes=b//nb;patterns=np.column_stack([(xy[:,0]**j)*(xy[:,1]**k)*(axes==axis) for axis in range(3) for j in range(5) for k in range(5-j)]);mass_force=(M[np.ix_(i,b)]+Mii@psi)@patterns
    for _ in range(max(0,order)):
        vector=cho_solve(cf,mass_force);extra.append(vector);mass_force=Mii@vector
    if extra:
        white=L.T@np.column_stack(extra);norms=np.linalg.norm(white,axis=0);white=white[:,norms>0]/norms[norms>0];old=L.T@phi
        for _ in range(2):white-=old@(old.T@white)
        Q,R,piv=qr(white,mode='economic',pivoting=True);rank=int(np.sum(abs(np.diag(R))>1e-9));Q=Q[:,:rank]
        for _ in range(2):Q-=old@(old.T@Q)
        Q,_=qr(Q,mode='economic');phi=np.c_[phi,solve_triangular(L.T,Q,lower=False)]
    fixed=model.boundary_indices()[-1];hostfree=np.setdiff1d(np.arange(3*model.nh),fixed);trace=model.t[b][:,hostfree];projection=sparse.hstack([sparse.eye(model.nd,format='csr')[:,hostfree],sparse.csr_matrix((model.nd,phi.shape[1]))],format='lil');lift=psi@trace
    for local,bodyrow in enumerate(i):
        r=model.t.getrow(bodyrow)
        if r.nnz!=1 or r.indices[0]<3*model.nh:raise ValueError('Independent PZT interior needed')
        projection[r.indices[0]]=np.r_[lift[local],phi[local]]
    Tb=np.zeros((3*nb,len(b)+phi.shape[1]));Tb[b,:len(b)]=np.eye(len(b));Tb[i,:len(b)]=psi;Tb[i,len(b):]=phi;kr=Tb.T@K@Tb;mr=Tb.T@M@Tb;gr=Tb.T@g;interfaces=[]
    for f in range(50000,300001,50000):
        D=K-(2*np.pi*f)**2*M;Dr=kr-(2*np.pi*f)**2*mr;full=D[np.ix_(b,b)]-D[np.ix_(b,i)]@np.linalg.solve(D[np.ix_(i,i)],D[np.ix_(i,b)]);red=Dr[:len(b),:len(b)]-Dr[:len(b),len(b):]@np.linalg.solve(Dr[len(b):,len(b):],Dr[len(b):,:len(b)]);interfaces.append(dict(frequency_hz=f,full_port_force_relative_error=float(np.linalg.norm(red-full)/np.linalg.norm(full))))
    return projection.tocsr(),dict(inertia_response_orders=order,requested_modes=32,cluster_complete_modes=count,retained_internal_coordinates=phi.shape[1],joint_dofs=projection.shape[1],host_free_dofs=len(hostfree),interface_mass_cross_norm=float(np.linalg.norm(mr[:len(b),len(b):])),coupled_mass_retained=True,interface_rows=interfaces,mass_orthogonality=float(np.linalg.norm(phi.T@Mii@phi-np.eye(phi.shape[1]))))

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);model=make_coupon();free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);P=sparse.eye(model.nd,format='csr')[:,free];ref=ModalCoupon(model,P);drive_ref=DrivenModal(model,P);references={(f,m):ref.coefficients(f,m) for f in range(50000,300001,50000) for m in ('S0','A0')};rows=[]
    for order in (-1,0,1,2):
        tick=time.perf_counter();projection,meta=basis(model,order);candidate=ModalCoupon(model,projection);driven=DrivenModal(model,projection);metrics=[]
        for (f,m),reference in references.items():metrics.append(dict(frequency_hz=f,observable=m,metric=stable_compare(reference,candidate.coefficients(f,m),target=2e-6,cache=a.output/'norm-cache')))
        for f in range(50000,300001,50000):
            for total in (False,True):metrics.append(dict(frequency_hz=f,observable='terminal_charge' if total else 'mechanical_charge',metric=stable_compare(drive_ref.coefficients(f,total),driven.coefficients(f,total),target=2e-6,cache=a.output/'norm-cache')))
        worst=max(r['metric']['upper_percent'] for r in metrics);rows.append(dict(configuration=meta,metrics=metrics,worst_upper_percent=worst,component_passed=worst<.1,setup_and_verification_s=time.perf_counter()-tick,cutoff_s=candidate.report['ordinary_cfl_s']));save(a.output/'qualification.json',dict(rows=rows,exact_dofs=P.shape[1],geometry='7x0.2-mm full-circle NCE51 on independent 9x9-mm coupon, coarse n=1 spatial body; no production-mesh qualification',recording_s=350e-6,all_six_frequencies=True,full_plate_steps=0,runpod_operations=0));print('CURRENT-GEOMETRY CB',order,'internal',meta['retained_internal_coordinates'],'joint',meta['joint_dofs'],'worst %',worst,flush=True)
        if worst<.1 and max(r['full_port_force_relative_error'] for r in meta['interface_rows'])<.001:break
        del candidate,driven,projection;gc.collect()

if __name__=='__main__':main()
