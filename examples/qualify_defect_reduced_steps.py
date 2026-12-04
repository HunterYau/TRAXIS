"""Independent reduced-component LF2 step tuning; all accuracy costs included."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,json,time
import psutil
from pathlib import Path
from examples.qualify_defect_methods import load,metrics
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_unified_gpu_audit import refined_small
from examples.defect_optimization_check import save
from traxis.fine_pzt_reduction_research import FineCoupledCMS,ProjectedExactComponent
from traxis.defect_modal_validation import ModalCoupon
from traxis.defect_method_qualification import DiscreteBurst,matched_step,compare,difference


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    if psutil.virtual_memory().available<1.2*2**30:raise MemoryError('Component plan needs 1.2 GiB free RAM')
    refs={g:load(out/f'{g}-exact.npz') for g in ('intact','recessed')};rows=[]
    for name in ('hp5','hp7','pzt2','pzt3','pzt4','pzt5','pzt6'):
        path=out/f'{name}-retimed.json'
        if path.exists():rows.append(json.loads(path.read_bytes()));continue
        spatial=json.loads((out/f'{name}-errors.json').read_bytes());oracles={};continuous={};attempts=[]
        for g in refs:
            model=refined_small(g)
            op=FineCoupledCMS(model,degree=int(name[3:]),full_static=True,cache=out/f'basis-{g}-{name}') if name.startswith('pzt') else ProjectedExactComponent(model,host_degree=int(name[2:]))
            oracles[g]=ModalCoupon(model,op.r);continuous[g]=load(out/f'{g}-{name}.npz')
            del op;gc.collect()
        cutoff=min(2/o.omega[-1] for o in oracles.values())
        threshold=.1 if spatial['preferred_pass'] else 1.
        worst=max(spatial['rows'],key=lambda r:r['upper_percent']);key=(worst['frequency_hz'],worst['mode'])
        spatial_by={(r['geometry'],r['frequency_hz'],r['mode']):r for r in spatial['rows']}
        winner=None
        for fraction in (.98,.7,.5,.35,.2,.1):
            H=matched_step(cutoff*fraction);ds={g:DiscreteBurst(o,H,'lf2') for g,o in oracles.items()}
            pair={g:d.coefficients(*key) for g,d in ds.items()}
            if worst['geometry']=='defect_difference':
                exact=difference(continuous['intact'][key],continuous['recessed'][key]);value=difference(pair['intact'],pair['recessed'])
            else:exact=continuous[worst['geometry']][key];value=pair[worst['geometry']]
            probe=compare(exact,value);bound=probe['upper_percent']+worst['upper_percent']
            attempts.append(dict(H_s=H,fraction=fraction,screen_temporal=probe,
                spatial_plus_temporal_bound_percent=bound,screen=key,threshold_percent=threshold))
            print('RETIME',name,H*1e9,'ns','screen bound',bound,'gate',threshold,flush=True)
            if bound>=threshold:continue
            candidate={g:{(f,m):d.coefficients(f,m) for f in FREQUENCIES for m in ('S0','A0')} for g,d in ds.items()}
            label=f'{name}-retimed-{fraction}'
            temporal=metrics(out,label+'-temporal',continuous,candidate)
            complete=metrics(out,label+'-complete',refs,candidate)
            # Do not accept accidental cancellation between spatial and temporal
            # errors. Require the per-observable triangle bound as well.
            triangle=max(r['upper_percent']+spatial_by[r['geometry'],r['frequency_hz'],r['mode']]['upper_percent'] for r in temporal['rows'])
            if triangle>=threshold:continue
            winner=dict(name=name,H_s=H,threshold_percent=threshold,triangle_upper_percent=triangle,
                temporal=temporal,complete=complete,stability={g:d.report for g,d in ds.items()})
            from examples.qualify_defect_methods import archive
            for g in refs:archive(out/f'{g}-{name}-retimed.npz',candidate[g])
            break
        result=dict(name=name,winner=winner,attempts=attempts,continuous_spatial=spatial)
        save(path,result);rows.append(result);del oracles;gc.collect()
    save(out/'retimed-summary.json',dict(rows=rows,independent_methods=True,
        acceptance='Raw total and defect-voltage L2 plus spatial/temporal triangle allowance',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
