"""Fine 6-mm component qualification. Never constructs or marches a plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,json,gc,hashlib
from pathlib import Path
import numpy as np
import psutil
from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
from traxis.fine_pzt_reduction_research import FineCoupledCMS
from traxis.defect_workload_research import ThicknessSubspace
from traxis.defect_fine_transient_reference import FineTransientReference
from traxis.defect_modal_validation import ModalCoupon
from traxis.stable_modal_norm_research import stable_compare
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed'],default='intact');p.add_argument('--small',action='store_true')
    p.add_argument('--variant',choices=['reference','hp7','cms','combined'],default='reference');p.add_argument('--modes',type=int,default=96)
    p.add_argument('--frequencies',type=int,nargs='+',default=FREQUENCIES);args=p.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    if any(f not in FREQUENCIES for f in args.frequencies):raise ValueError('Six verification frequencies only')
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ('traxis/defect_fine_transient_reference.py','traxis/fine_pzt_reduction_research.py','examples/defect_unified_fine_transient.py')}
    out.mkdir(parents=True,exist_ok=True);path=out/f'{args.geometry}-{args.variant}-{args.modes}'
    if path.with_suffix('.json').exists():
        previous=json.loads(path.with_suffix('.json').read_bytes())
        if previous['small']!=args.small or {r['frequency_hz'] for r in previous['rows']}!=set(args.frequencies) or previous.get('source_sha256')!=source_hashes:
            raise ValueError('Existing result has different inputs/source provenance; preserve it and choose a new output directory')
        print('Checkpoint complete',path,flush=True);return
    if psutil.virtual_memory().available<(1 if args.small else 4.8)*2**30:raise MemoryError('Fine-component factor requires 4.8 GiB free')
    tick=time.perf_counter();model=fixture(args.geometry,args.small)
    if args.variant=='reference':projection=DiagonalVoltageSubspace(model).homogeneous()[0]
    elif args.variant=='hp7':
        from scipy import sparse
        DiagonalVoltageSubspace(model)  # eligibility guards for all operators
        hs=ThicknessSubspace(model,[dict(lo=.000740625,hi=.001975,degree=7)])
        base,keep=hs.homogeneous()
        labels=[hs.labels[c] for c in keep];by={l:j for j,l in enumerate(labels)}
        perm=np.array([by[(l[0],(1,0,2)[l[1]],(l[2][1],l[2][0]),*l[3:])] for l in labels])
        rows=[];cols=[];values=[];done=set();col=0
        for i,j in enumerate(perm):
            if i in done:continue
            ids=[i] if i==j else [i,int(j)];rows.extend(ids);cols.extend([col]*len(ids));values.extend([1/np.sqrt(len(ids))]*len(ids));done.update(ids);col+=1
        q=sparse.coo_matrix((values,(rows,cols)),shape=(len(labels),col)).tocsc();projection=base@q
        del hs,base
    else:
        from traxis.defect_unified_solver import guard_basis_cache
        cache=ROOT/'outputs/defect-optimization-audit/basis-full-static-v2' if not args.small else out/'small-body-basis'
        guard_basis_cache(model,cache)
        study=FineCoupledCMS(model,full_static=True,host_degree=7 if args.variant=='combined' else None,
            cache=cache)
        k,m=study.matrices();q,report=study.voltage_sector(k,m);projection=study.r@q
        del study,k,m;gc.collect()
    print('fine component eigensystem',args.geometry,args.variant,projection.shape[1],'DOFs',flush=True)
    verifier=FineTransientReference(model,projection,modes=args.modes);print('spectrum checked',verifier.report,flush=True)
    arrays={};rows=[];oracle=ModalCoupon(model,projection) if args.small else None
    for f in args.frequencies:
        for mode in ('S0','A0'):
            coeff,report=verifier.coefficients(f,mode)
            if oracle is not None:
                check=stable_compare(oracle.coefficients(f,mode),coeff,target=1e-6)
                report['all_mode_oracle_comparison']=check
                if check['error_norm']>report['absolute_voltage_l2_tail_bound']+check['error_norm_uncertainty']:
                    raise ArithmeticError('Independent all-mode error exceeds the computed tail certificate')
            for key in ('omega','sine','cosine','natural_omega','natural_sine','duration_s'):arrays[f'{f}_{mode}_{key}']=getattr(coeff,key)
            rows.append(dict(frequency_hz=f,mode=mode,**report));print(f,mode,'L2 tail bound',report['absolute_voltage_l2_tail_bound'],flush=True)
    np.savez_compressed(path.with_suffix('.npz'),**arrays)
    save(path.with_suffix('.json'),dict(rows=rows,verifier=verifier.report,small=args.small,total_s=time.perf_counter()-tick,source_sha256=source_hashes,
        peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
