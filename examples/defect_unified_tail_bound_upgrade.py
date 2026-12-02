"""Analytically tighten saved tail norms; never reruns an eigensystem or model."""
import argparse,json,hashlib,shutil
from pathlib import Path
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save
from traxis.defect_fine_transient_reference import transient_tail_l2_bound


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    source=args.input.resolve();out=args.output.resolve()
    if not source.is_relative_to(ROOT/'outputs') or not out.is_relative_to(ROOT/'outputs') or source==out:raise ValueError('Separate project output folders required')
    out.mkdir(parents=True,exist_ok=True)
    for path in source.glob('*-512.json'):
        d=json.loads(path.read_bytes());f0=d['verifier']['tail_floor_hz'];floor=(2*__import__('numpy').pi*f0)**2
        for r in d['rows']:
            r['original_triangle_l2_bound']=r['absolute_voltage_l2_tail_bound']
            r['absolute_voltage_l2_tail_bound']=transient_tail_l2_bound(r['natural_amplitude_tail_bound_v'],r['carrier_amplitude_remainder_bound_v'],floor,r['frequency_hz'],r['recording_s'])
        data=path.with_suffix('.npz');shutil.copyfile(data,out/data.name)
        d['coefficient_archive_sha256']=hashlib.sha256(data.read_bytes()).hexdigest()
        d['bound_revision']='Exact disjoint-window sum of squares and individual oscillatory norms; original coefficient bytes preserved'
        save(out/path.name,d)
        assert hashlib.sha256((out/data.name).read_bytes()).hexdigest()==d['coefficient_archive_sha256']
    print('Analytic tail-bound upgrade complete, spectra and coefficients unchanged')


if __name__=='__main__':main()
