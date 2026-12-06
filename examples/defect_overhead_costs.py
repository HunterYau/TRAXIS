"""Collect ACTUAL saved stage costs; never estimate missing measurements."""
import argparse,csv,json
from pathlib import Path


def collect(out):
    import h5py
    from examples.defect_h100_study import save,sha
    out=Path(out);rows=[];preparation=out/'prepared.json';state=json.loads(preparation.read_bytes()) if preparation.exists() else None
    if state:
        for case in state['cases']:
            mid=case['mesh'];folder=out/'runs'/mid;row=dict(mesh=mid,mechanical_dofs=case['n'],preparation_total_s=case['total_preparation_s'],cpu_initialization_s=case['assembly_s'],stability_s=case['stability_screening_s'],structured_mass_setup_s=case.get('structured_mass_preprocessing_s'))
            for file,key in (('operator-metadata.json','operator'),('phase-0/status.json','propagation'),('phase-0/science/recording-status.json','recording')):
                if (folder/file).exists():row[key]=json.loads((folder/file).read_bytes())
            file=folder/'reconstructed-fields.h5'
            if file.exists():
                with h5py.File(file) as f:
                    if bool(f.attrs.get('complete',False)):row['reconstruction']=json.loads(f.attrs['performance_json']) if 'performance_json' in f.attrs else dict(total_s=float(f.attrs['postprocessing_s']))
            rows.append(row)
    render=out/'figures/render-performance.json';report=dict(cases=rows,rendering=json.loads(render.read_bytes()) if render.exists() else None,qualification='Actual saved measurements only; unavailable stages remain absent. Nested timers overlap. Propagation elapsed includes recording; writer time may overlap GPU work. No H100 speed inferred.')
    save(out/'performance-breakdown.json',report)
    fields=('mesh','mechanical_dofs','preparation_total_s','cpu_initialization_s','stability_s','structured_mass_setup_s')
    with (out/'performance-breakdown.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in rows)
    manifest=out/'results-manifest.json'
    if manifest.exists():
        data=json.loads(manifest.read_bytes())
        for name in ('performance-breakdown.json','performance-breakdown.csv'):data['files'][name]=dict(sha256=sha(out/name),bytes=(out/name).stat().st_size)
        save(manifest,data)
    return report


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();collect(a.output)

if __name__=='__main__':main()
