"""Compare saved fine component series and include explicit omitted-mode bounds."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.stable_modal_norm_research import stable_compare


FIELDS=('omega','sine','cosine','natural_omega','natural_sine','duration_s')


def subtract(a,b):
    return SimpleNamespace(omega=np.r_[a.omega,b.omega],sine=np.r_[-a.sine,b.sine],cosine=np.r_[-a.cosine,b.cosine],
        natural_omega=np.r_[a.natural_omega,b.natural_omega],natural_sine=np.r_[-a.natural_sine,b.natural_sine],duration_s=a.duration_s)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--modes',type=int,default=512);p.add_argument('--partial',action='store_true');args=p.parse_args()
    directory=args.input.resolve();out=args.output.resolve()
    if not directory.is_relative_to(ROOT/'outputs') or not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project results required')
    out.mkdir(parents=True,exist_ok=True);cache={};meta={};rows=[]
    def load(geom,variant,f,mode):
        key=(geom,variant)
        path=directory/f'{geom}-{variant}-{args.modes}'
        if key not in cache:
            if not path.with_suffix('.json').exists():return None
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:cache[key]={k:z[k].copy() for k in z.files}
            meta[key]=json.loads(path.with_suffix('.json').read_bytes())
        arrays=cache[key];c=SimpleNamespace(**{field:arrays[f'{f}_{mode}_{field}'] for field in FIELDS})
        r=next(r for r in meta[key]['rows'] if r['frequency_hz']==f and r['mode']==mode)
        return c,r['absolute_voltage_l2_tail_bound']
    for variant in ('hp7','cms','combined'):
        for f in FREQUENCIES:
            path=out/f'{variant}-{f}.json'
            if path.exists():rows.extend(json.loads(path.read_bytes())['rows']);continue
            records=[]
            for mode in ('S0','A0'):
                data={(g,v):load(g,v,f,mode) for g in ('intact','recessed') for v in ('reference',variant)}
                for observable in ('intact','recessed','defect'):
                    geoms=('intact','recessed') if observable=='defect' else (observable,)
                    if any(data[g,v] is None for g in geoms for v in ('reference',variant)):
                        if args.partial:continue
                        raise ValueError('Fine component evidence incomplete')
                    if observable=='defect':
                        a=subtract(data['intact','reference'][0],data['recessed','reference'][0]);b=subtract(data['intact',variant][0],data['recessed',variant][0])
                    else:a,b=data[observable,'reference'][0],data[observable,variant][0]
                    ra=sum(data[g,'reference'][1] for g in geoms);rb=sum(data[g,variant][1] for g in geoms)
                    metrics=stable_compare(a,b,target=2e-7,cache=out/'norm-cache')
                    denominator=metrics['reference_norm']-metrics['reference_norm_uncertainty']-ra
                    upper=100*(metrics['error_norm']+metrics['error_norm_uncertainty']+ra+rb)/denominator if denominator>0 else float('inf')
                    lower=100*max(0.,metrics['error_norm']-metrics['error_norm_uncertainty']-ra-rb)/(metrics['reference_norm']+metrics['reference_norm_uncertainty']+ra)
                    row=dict(variant=variant,frequency_hz=f,mode=mode,observable=observable,
                        finite_series_error_percent=metrics['relative_l2_percent'],full_mesh_lower_percent=lower,full_mesh_upper_percent=upper,
                        reference_tail_bound=ra,candidate_tail_bound=rb,preferred_pass=upper<.1,overall_pass=upper<1.,norm=metrics,
                        qualification='Full original fine spatial mesh; continuous 350-us component waveform; numerical tail certificate')
                    records.append(row);print(variant,f,mode,observable,'raw',row['finite_series_error_percent'],'upper',upper,'%',flush=True)
            if records:
                # Partial exploratory results must not masquerade as completed checkpoints.
                if len(records)==6:save(path,dict(rows=records))
                rows.extend(records)
    save(out/('partial-summary.json' if args.partial else 'summary.json'),dict(rows=rows,complete=len(rows)==108,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        qualification_scope='Given lossless fine component, both symmetry-equivalent voltage modes, six Hann bursts, 350 us; not a production LTS certificate'))


if __name__=='__main__':main()
