"""All-mode current-PZT-geometry coupon qualification, CPU only.

Independent 9x9-mm bonded coupon, 7x0.2-mm full-circle PZT. Not a plate
transient, not qualification of the much finer production discretization.
Original solver/basis implementations are reused without changing them.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np
from scipy import sparse
from traxis.defect_component_optimized import StructuredDefectComponent
from examples.defect_acceleration_check import save


class CurrentCoupon(StructuredDefectComponent):
    def boundary_indices(self,parity='even'):
        if parity!='even':raise ValueError('Full-circle coupon has no quarter odd solve')
        extent=np.max(abs(self.host.points_m[:,:2]),axis=0);edge=np.flatnonzero(np.any(abs(abs(self.host.points_m[:,:2])-extent)<1e-12,axis=1))
        rows=np.concatenate([edge+c*self.nh for c in range(3)]);mapping=self.hmap[rows].tocsr()
        if np.any(np.diff(mapping.indptr)!=1):raise ValueError('Independent exterior boundary required')
        fixed=mapping.indices;return edge,fixed,np.array([],int),fixed


def make_coupon():
    from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.config import Material
    root=Path(__file__).resolve().parents[1];pm=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    scale=.0035/.0008;patches,count,_=base_patches(pm,.0045/scale);patches*=scale
    h=mesh_from_patches(patches,1,[0.,.003175]);b=mesh_from_patches(patches[:count],1,[0.,.0001,.0002])
    return CurrentCoupon(h,b,Material(),pm)


def reduction_projection(model,enriched=False):
    from traxis.fine_pzt_reduction_research import SparseMassLiftBasis
    basis=SparseMassLiftBasis(model,degree=6,modes=32,full_static=True,shifts=(0.,50000.,100000.,150000.,200000.,250000.,300000.,400000.) if enriched else (0.,100000.,250000.))
    fixed=model.boundary_indices()[-1];host_free=np.setdiff1d(np.arange(3*model.nh),fixed);nh=len(host_free);nr=basis.nr
    contact=model.t[basis.allowed[basis.b]][:,host_free]
    J=sparse.bmat([[contact,sparse.csr_matrix((basis.nb,nr))],[sparse.csr_matrix((nr,nh)),sparse.eye(nr)]],format='csr')
    R=sparse.hstack([sparse.eye(model.nd,format='csr')[:,host_free],sparse.csr_matrix((model.nd,nr))],format='lil')
    for local,row in enumerate(basis.allowed):
        a=model.t.getrow(row)
        if a.nnz==1 and a.indices[0]>=3*model.nh:R[a.indices[0]]=basis.t.getrow(local)@J
    R=R.tocsr()
    if R[fixed].nnz:raise ArithmeticError('Reduction changed boundary constraints')
    return R,basis


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--factorized-only',action='store_true');ap.add_argument('--enriched-only',action='store_true');args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_modal_validation import ModalCoupon
    from traxis.defect_method_qualification import DiscreteBurst,matched_step,compare
    from traxis.stable_modal_norm_research import stable_compare
    model=make_coupon();free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);P=sparse.eye(model.nd,format='csr')[:,free]
    modal=ModalCoupon(model,P);print('Current-geometry all-mode coupon',len(modal.omega),'DOFs; cutoff',modal.report['ordinary_cfl_s']*1e9,'ns',flush=True)
    references={(f,m):modal.coefficients(f,m) for f in range(50000,300001,50000) for m in ('S0','A0')};rows=[]
    trials=[('lf2',2,2),('lf2',3,2),('lf2',3.5,2),('fourth',4,2),('fourth',5,2),('fourth',6,2),('cheb4',8,3),('cheb4',10,4),('cheb4',20,8)]
    if args.factorized_only:trials=[('fourth',6,2),('cheb4',8,3),('cheb4',10,4),('cheb4',20,8)]
    if args.enriched_only:trials=[]
    for method,target_ns,stages in trials:
        if args.factorized_only:
            from traxis.defect_accelerated_time import FactorizedBurst
            H=350e-6/(int(np.ceil(350e-6/(target_ns*1e-9)/840))*840);d=FactorizedBurst(modal,H,method,stages=stages)
        else:H=matched_step(target_ns*1e-9);d=DiscreteBurst(modal,H,method,stages=stages)
        row=dict(method=method,requested_ns=target_ns,H_s=H,stages=stages,stability=d.report,metrics=[])
        if d.stable:
            for (f,m),ref in references.items():
                metric=compare(ref,d.coefficients(f,m));row['metrics'].append(dict(frequency_hz=f,mode=m,metric=metric))
            row['worst_upper_percent']=max(r['metric']['upper_percent'] for r in row['metrics']);row['preferred_pass']=row['worst_upper_percent']<.1
        rows.append(row);save(args.output/('factorized-temporal.json' if args.factorized_only else 'temporal.json'),dict(rows=rows,geometry='9x9-mm coupon, full-circle 7x0.2-mm PZT, 3.175-mm host',modal=modal.report,scope='All-mode 350-us analytical discrete/continuous component qualification; not current production mesh qualification',full_plate_simulations=0,runpod_operations=0))
        print('Temporal',method,target_ns,row.get('worst_upper_percent'),'%',flush=True)
    if args.factorized_only:return
    tick=time.perf_counter();R,basis=reduction_projection(model,args.enriched_only);reduced=ModalCoupon(model,R);metrics=[]
    for (f,m),ref in references.items():metrics.append(dict(frequency_hz=f,mode=m,metric=stable_compare(ref,reduced.coefficients(f,m),target=2e-6,cache=args.output/'norm-cache')))
    save(args.output/('pzt-reduction-enriched.json' if args.enriched_only else 'pzt-reduction.json'),dict(actual_basis_interior_rank=basis.nr,fixed_interface_modes_requested=32,degree=6,full_static_ports=True,exact_dofs=P.shape[1],reduced_dofs=R.shape[1],metrics=metrics,
        worst_upper_percent=max(r['metric']['upper_percent'] for r in metrics),setup_and_verification_s=time.perf_counter()-tick,
        actual_body_nodes=len(model.body.points_m),current_physical_PZT_geometry=True,production_PZT_resolution_qualified=False,full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
