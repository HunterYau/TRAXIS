"""Frozen 6-mm PZT-only reduction qualification. No plate or cloud entrypoint."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import psutil
from traxis.fine_pzt_reduction_research import FineCoupledCMS
from traxis.fine_pzt_basis_variants import FinePZTVariant,OPTIONS
from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
from traxis.fine_pzt_qualification import BoundedFineTransient
from traxis.stable_modal_norm_research import stable_compare
from examples.qualify_defect_methods import PeakMemory,load
from examples.defect_unified_transient_compare import subtract
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


def transient(out,geometry,degree,variant='degree6',target=512):
    path=out/f'{geometry}-{variant}-{target}'
    if path.with_suffix('.json').exists():print('Complete checkpoint retained',path,flush=True);return
    available=psutil.virtual_memory().available
    # Previous exact frozen runs peaked at 3.55 GB RSS. One geometry at a time,
    # deleting assembly helpers before eigenanalysis, keeps planned peak below
    # 4 GiB. No accuracy/precision/mesh reduction is used to fit memory.
    warm=(out/f'eigen-{geometry}-{variant}.json').exists()
    # Measured cold modal32 peak: 2.35 GiB (intact), 1.99 GiB (recessed).
    # A checked eigencheckpoint skips initial ARPACK workspaces; extension
    # vectors are disk-backed/reclaimable. No verification modes are dropped.
    required=(2.8 if warm else 4.2)*2**30
    if available<required:raise MemoryError(f'Need {required/2**30:.1f} GiB currently free for this component stage')
    tick=time.perf_counter()
    with PeakMemory() as mem:
        t=time.perf_counter();model=fixture(geometry);assembly_s=time.perf_counter()-t
        print('Frozen component assembled',geometry,model.nd,'DOFs',flush=True)
        if variant=='reference':
            t=time.perf_counter();projection=DiagonalVoltageSubspace(model).homogeneous()[0]
            setup_s=time.perf_counter()-t;study_report=dict(exact_reference=True);symmetry=dict(exact_voltage_sector=True)
        else:
            t=time.perf_counter();study=FinePZTVariant(model,variant=variant,cache=out/f'basis-{variant}')
            setup_s=time.perf_counter()-t;k,m=study.matrices();q,symmetry=study.voltage_sector(k,m)
            projection=study.r@q;study_report=study.report
            del study,k,m,q;gc.collect()
        save(out/f'{geometry}-{variant}-{target}-setup.json',dict(assembly_s=assembly_s,setup_s=setup_s,model=model.report,
            study=study_report,symmetry=symmetry,projection_dofs=projection.shape[1],available_before_bytes=available))
        print('Frozen all-mode/tail verifier',geometry,projection.shape[1],'DOFs',flush=True)
        verifier=BoundedFineTransient(model,projection,modes=512,checkpoint=out/f'eigen-{geometry}-{variant}')
        if target>512:
            from traxis.fine_pzt_spectral_extension import extend_spectrum,trusted_verification_prefix
            extend_spectrum(verifier,target,out/f'eigen-{geometry}-{variant}-extended')
            trusted_verification_prefix(verifier)
        print('Spectrum/inertia checked',geometry,verifier.report,flush=True)
        save(out/f'spectrum-{geometry}-{variant}-{target}-checked.json',dict(verifier=verifier.report,
            fingerprint=verifier.fingerprint,lam_sha256=hashlib.sha256(verifier.lam.tobytes()).hexdigest()))
        arrays={};rows=[]
        for f in FREQUENCIES:
            for mode in ('S0','A0'):
                piece=out/f'coeff-{geometry}-{variant}-{target}-checked-{f}-{mode}'
                fields=('omega','sine','cosine','natural_omega','natural_sine','duration_s')
                lam_hash=hashlib.sha256(verifier.lam.tobytes()).hexdigest()
                if piece.with_suffix('.json').exists():
                    previous=json.loads(piece.with_suffix('.json').read_bytes())
                    if previous['fingerprint']!=verifier.fingerprint or previous['lam_sha256']!=lam_hash:
                        raise ValueError('Existing coefficient checkpoint has different checked spectrum')
                    if hashlib.sha256(piece.with_suffix('.npz').read_bytes()).hexdigest()!=previous['npz_sha256']:
                        raise ValueError('Coefficient checkpoint checksum failed')
                    with np.load(piece.with_suffix('.npz')) as z:data={key:z[key].copy() for key in fields}
                    report=previous['report']
                else:
                    coeff,report=verifier.coefficients(f,mode);data={key:getattr(coeff,key) for key in fields}
                    np.savez_compressed(piece.with_suffix('.npz'),**data)
                    save(piece.with_suffix('.json'),dict(report=report,fingerprint=verifier.fingerprint,lam_sha256=lam_hash,
                        npz_sha256=hashlib.sha256(piece.with_suffix('.npz').read_bytes()).hexdigest()))
                for key in fields:arrays[f'{f}_{mode}_{key}']=data[key]
                rows.append(dict(frequency_hz=f,mode=mode,**report))
                print(geometry,f,mode,'tail bound',report['absolute_voltage_l2_tail_bound'],flush=True)
        np.savez_compressed(path.with_suffix('.npz'),**arrays)
        result=dict(rows=rows,verifier=verifier.report,geometry=geometry,degree=degree,variant=variant,small=False,
            total_s=time.perf_counter()-tick,assembly_s=assembly_s,operator_setup_s=setup_s,
            coefficient_archive_sha256=hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest(),
            source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                ('traxis/fine_pzt_reduction_research.py','traxis/defect_fine_transient_reference.py',
                 'traxis/fine_pzt_qualification.py','traxis/fine_pzt_basis_variants.py',
                 'traxis/fine_pzt_spectral_extension.py','examples/qualify_fine_pzt_modes.py')},
            full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    result['memory']=mem.report();save(path.with_suffix('.json'),result)


def compare(out,degree,variant='degree6',target=512):
    exact=ROOT/'outputs/defect-unified-transient/fine-transient-v3' if target==512 else out
    refs={g:load(exact/f'{g}-reference-{target}.npz') for g in ('intact','recessed')}
    cand={g:load(out/f'{g}-{variant}-{target}.npz') for g in refs}
    def tails(folder,name):
        data=json.loads((folder/f'{name}.json').read_bytes())
        path=folder/f'{name}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=data['coefficient_archive_sha256']:
            raise ArithmeticError('Modal archive hash failed')
        return {(r['frequency_hz'],r['mode']):r['absolute_voltage_l2_tail_bound'] for r in data['rows']}
    ra={g:tails(exact,f'{g}-reference-{target}') for g in refs};rb={g:tails(out,f'{g}-{variant}-{target}') for g in refs}
    rows=[]
    for f in FREQUENCIES:
        checkpoint=out/f'comparison-{variant}-{target}-{f}.json'
        if checkpoint.exists():rows.extend(json.loads(checkpoint.read_bytes())['rows']);continue
        records=[]
        for mode in ('S0','A0'):
            key=f,mode
            for observable in ('intact','recessed','defect'):
                geoms=tuple(refs) if observable=='defect' else (observable,)
                a=subtract(refs['intact'][key],refs['recessed'][key]) if observable=='defect' else refs[observable][key]
                b=subtract(cand['intact'][key],cand['recessed'][key]) if observable=='defect' else cand[observable][key]
                metric=stable_compare(a,b,target=2e-7,cache=out/'norm-cache')
                ta=sum(ra[g][key] for g in geoms);tb=sum(rb[g][key] for g in geoms)
                denominator=metric['reference_norm']-metric['reference_norm_uncertainty']-ta
                upper=100*(metric['error_norm']+metric['error_norm_uncertainty']+ta+tb)/denominator
                lower=100*max(0,metric['error_norm']-metric['error_norm_uncertainty']-ta-tb)/(metric['reference_norm']+metric['reference_norm_uncertainty']+ta)
                row=dict(frequency_hz=f,mode=mode,observable=observable,resolved_percent=metric['relative_l2_percent'],
                    upper_percent=upper,lower_percent=lower,reference_tail=ta,candidate_tail=tb,norm=metric,
                    preferred_pass=upper<.1)
                records.append(row);print(f,mode,observable,'resolved',row['resolved_percent'],'upper',upper,flush=True)
        save(checkpoint,dict(rows=records));rows.extend(records)
    save(out/f'comparison-{variant}-{target}.json',dict(rows=rows,complete=len(rows)==36,
        preferred_pass=all(r['preferred_pass'] for r in rows),recording_s=350e-6,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed']);p.add_argument('--degree',type=int,default=6,choices=[6])
    p.add_argument('--variant',choices=['reference',*OPTIONS],default='degree6')
    p.add_argument('--modes',type=int,choices=[512,1024,2048],default=512)
    p.add_argument('--phase',choices=['transient','compare'],default='transient');a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    out.mkdir(parents=True,exist_ok=True)
    if a.phase=='compare':compare(out,a.degree,a.variant,a.modes)
    elif a.geometry is None:p.error('--geometry required for transient')
    else:transient(out,a.geometry,a.degree,a.variant,a.modes)


if __name__=='__main__':main()
