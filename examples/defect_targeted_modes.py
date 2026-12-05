"""Current 7-mm PZT: mass-compatible enriched-mode component qualification.

Only the bounded 9-mm all-mode coupon. No production mesh/solver changes.
Extra internal eigenvectors extend the preserved degree-6/32-mode basis;
every physical interface coordinate and the original coupled mass are kept.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,json,gc
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh,qr
from scipy.sparse.linalg import splu
from examples.defect_current_geometry_time_check import make_coupon,reduction_projection
from examples.defect_acceleration_check import save
from traxis.defect_modal_validation import ModalCoupon,hann_coefficients
from traxis.stable_modal_norm_research import stable_compare

class DrivenModal:
    def __init__(self,model,P):
        self.model=model;self.p=P;di=splu(model.di);bi=P.T@model.bi;g=np.asarray(P.T@model.g);K=(P.T@model.k@P).toarray()+bi@di.solve(bi.T.toarray());M=(P.T@model.m@P).toarray();ev,self.U=eigh((K+K.T)/2,M);self.omega=np.sqrt(ev);self.obs=self.U.T@g;self.force=-self.U.T@g
    def coefficients(self,f,total=False):
        return hann_coefficients(self.omega,-self.obs if total else self.obs,self.force,np.zeros_like(self.force),self.model.cap if total else 0.,f)

def enriched_projection(model,R,basis,retained):
    a=model.body_tensor.assemble(*model.pzt_material.stress_charge,model.pzt_material.density_kg_m3);ids=basis.allowed[basis.i];M=a.mass[ids][:,ids].toarray();bi=a.coupling[ids][:,model.inside];K=a.stiffness[ids][:,ids].toarray()+bi@splu(model.di).solve(bi.T.toarray());ev,V=eigh((K+K.T)/2,M)
    count=min(retained,len(ev))
    while count<len(ev) and abs(ev[count]/ev[count-1]-1)<1e-7:count+=1
    old,_=qr(basis.whiten(basis.t[basis.i,basis.nb:].toarray()),mode='economic');candidate=basis.whiten(V[:,:count])
    for _ in range(2):candidate-=old@(old.T@candidate)
    Q,T,piv=qr(candidate,mode='economic',pivoting=True);rank=int(np.sum(abs(np.diag(T))>1e-8));Q=Q[:,:rank]
    for _ in range(2):Q-=old@(old.T@Q)
    Q,_=qr(Q,mode='economic');extra=basis.unwhiten(Q);new=sparse.lil_matrix((model.nd,rank))
    for j,bodyrow in enumerate(ids):
        row=model.t.getrow(bodyrow)
        if row.nnz!=1 or row.indices[0]<3*model.nh:raise ArithmeticError('Interior map contract failed')
        new[row.indices[0]]=extra[j]
    projection=sparse.hstack([R,new.tocsr()],format='csr');orth=np.linalg.norm(extra.T@M@extra-np.eye(rank));cross=np.linalg.norm(old.T@basis.whiten(extra))
    if max(orth,cross)>2e-9:raise ArithmeticError('Added modal mass compatibility failed')
    return projection,dict(requested_internal_modes=retained,cluster_complete_count=count,added_independent_modes=rank,new_joint_dofs=projection.shape[1],mass_orthogonality=orth,mass_cross_residual=cross,highest_retained_internal_hz=float(np.sqrt(ev[count-1])/(2*np.pi)))

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);model=make_coupon();free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);P=sparse.eye(model.nd,format='csr')[:,free];ref=ModalCoupon(model,P);drive_ref=DrivenModal(model,P);R,basis=reduction_projection(model);references={(f,m):ref.coefficients(f,m) for f in range(50000,300001,50000) for m in ('S0','A0')};rows=[]
    for retained in (64,128,256):
        tick=time.perf_counter();projection,meta=enriched_projection(model,R,basis,retained);candidate=ModalCoupon(model,projection);driven=DrivenModal(model,projection);metrics=[]
        for (f,m),reference in references.items():metrics.append(dict(frequency_hz=f,observable=m,metric=stable_compare(reference,candidate.coefficients(f,m),target=2e-6,cache=a.output/'norm-cache')))
        for f in range(50000,300001,50000):
            for total in (False,True):metrics.append(dict(frequency_hz=f,observable='terminal_charge' if total else 'mechanical_charge',metric=stable_compare(drive_ref.coefficients(f,total),driven.coefficients(f,total),target=2e-6,cache=a.output/'norm-cache')))
        worst=max(m['metric']['upper_percent'] for m in metrics);rows.append(dict(meta=meta,metrics=metrics,worst_upper_percent=worst,passed=worst<.1,setup_and_verification_s=time.perf_counter()-tick,actual_joint_cutoff_s=candidate.report['ordinary_cfl_s'],exact_joint_cutoff_s=ref.report['ordinary_cfl_s']));save(a.output/'qualification.json',dict(rows=rows,geometry='9x9-mm component, 7x0.2-mm full-circle PZT; n=1 discretization, not finalized coarse/fine mesh',exact_dofs=P.shape[1],base_reduced_dofs=R.shape[1],recording_s=350e-6,all_six_frequencies=True,full_plate_simulations=0,runpod_operations=0));print('ENRICHED',retained,'dofs',projection.shape[1],'worst',worst,'%',flush=True)
        if worst<.1:break
        del projection,candidate,driven;gc.collect()

if __name__=='__main__':main()
