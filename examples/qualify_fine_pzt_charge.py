"""350-us fine-mesh compliant-component electrode charge qualification."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from traxis.fine_pzt_driven_qualification import FineDrivenCharge
from traxis.fine_pzt_basis_variants import FinePZTVariant,OPTIONS
from traxis.defect_observable_symmetry import DiagonalVoltageSubspace
from traxis.stable_modal_norm_research import stable_compare
from examples.qualify_defect_methods import PeakMemory
from examples.defect_unified_transient_compare import subtract
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


FIELDS=('omega','sine','cosine','natural_omega','natural_sine','duration_s')


def run(out,geometry,variant,modes=512,frequencies=FREQUENCIES):
    path=out/f'charge-{geometry}-{variant}-{modes}'
    if path.with_suffix('.json').exists():print('Charge checkpoint retained',path,flush=True);return
    # Smaller overlapping verification windows avoid the k=512 ARPACK
    # workspaces. Inertia still certifies >=512 gap-free modes and ALL
    # remaining modes enter the same tail bound; accuracy is not relaxed.
    if psutil.virtual_memory().available<2.8*2**30:raise MemoryError('Need 2.8 GiB for windowed fine charge verification')
    tick=time.perf_counter()
    with PeakMemory() as mem:
        model=fixture(geometry);mark=time.perf_counter()
        if variant=='reference':
            projection=DiagonalVoltageSubspace(model).homogeneous()[0];basis_report=dict(exact=True)
        else:
            study=FinePZTVariant(model,variant=variant,cache=out/f'basis-{variant}')
            k,m=study.matrices();q,sym=study.voltage_sector(k,m);projection=study.r@q;basis_report=study.report
            del study,k,m,q;gc.collect()
        setup_s=time.perf_counter()-mark
        verifier=FineDrivenCharge(model,projection,modes=128,checkpoint=out/f'eigen-charge-{geometry}-{variant}-initial128')
        from traxis.fine_pzt_spectral_extension import extend_spectrum
        extend_spectrum(verifier,512,out/f'eigen-charge-{geometry}-{variant}-extended',block=128,capacity=768)
        if modes>512:
            extend_spectrum(verifier,modes,out/f'eigen-charge-{geometry}-{variant}-extended{modes}',block=128,capacity=modes+768,
                advances=(.45,.25,.05,.35,.1,.02))
        print('Charge spectrum/inertia checked',geometry,variant,verifier.report['tail_floor_hz'],flush=True)
        arrays={};rows=[]
        for f in frequencies:
            records,report=verifier.charge_coefficients(f)
            for channel,r in records.items():
                for field in FIELDS:arrays[f'{f}_{channel}_{field}']=getattr(r,field)
            rows.append(dict(frequency_hz=f,**report));print('Charge coefficients',geometry,variant,f,'tail',report['absolute_charge_l2_tail_bound'],flush=True)
        np.savez_compressed(path.with_suffix('.npz'),**arrays)
        result=dict(rows=rows,verifier=verifier.report,verifier_fingerprint=verifier.fingerprint,operator_setup_s=setup_s,basis=basis_report,
            total_s=time.perf_counter()-tick,coefficient_archive_sha256=hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest(),
            mechanical_boundary='Original compliant frozen aluminum component, not a clamped isolated PZT',
            electrode='Unit prescribed upper voltage, lower electrode grounded; Qtop=C*V-g.T*u',
            capacitance_modeled_sector_f=model.cap,charge_scale_to_full_symmetric_component=4,
            full_symmetric_component_capacitance_f=4*model.cap,
            charge_units='Coulomb in original quarter-symmetry sector; multiply by 4 for full component, errors unchanged',
            requested_verification_modes=modes,frequencies_hz=list(frequencies),
            full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    result['memory']=mem.report();save(path.with_suffix('.json'),result)


def compare(out,variant,modes=512):
    meta={};values={};rows=[];levels={}
    for g in ('intact','recessed'):
        for v in ('reference',variant):
            path=out/f'charge-{g}-{v}-512';m=json.loads(path.with_suffix('.json').read_bytes())
            if hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()!=m['coefficient_archive_sha256']:
                raise ArithmeticError('Charge archive checksum failed')
            meta[g,v]={r['frequency_hz']:r for r in m['rows']}
            for f in meta[g,v]:levels[g,v,f]=512
            with np.load(path.with_suffix('.npz')) as z:values[g,v]={k:z[k].copy() for k in z.files}
            if modes>512:
                refined=out/f'charge-{g}-{v}-{modes}';extra=json.loads(refined.with_suffix('.json').read_bytes())
                if hashlib.sha256(refined.with_suffix('.npz').read_bytes()).hexdigest()!=extra['coefficient_archive_sha256']:
                    raise ArithmeticError('Tightened charge archive checksum failed')
                original_fingerprint=json.loads((out/f'eigen-charge-{g}-{v}-initial128.json').read_bytes())['fingerprint']
                if original_fingerprint!=extra['verifier_fingerprint']:
                    raise ArithmeticError('Charge verification changed the physical matrices')
                meta[g,v].update({r['frequency_hz']:r for r in extra['rows']})
                for r in extra['rows']:levels[g,v,r['frequency_hz']]=modes
                with np.load(refined.with_suffix('.npz')) as z:values[g,v].update({k:z[k].copy() for k in z.files})
    def coeff(g,v,f,channel):
        a=values[g,v]
        return SimpleNamespace(**{field:a[f'{f}_{channel}_{field}'] for field in FIELDS})
    for f in FREQUENCIES:
        if len({levels[g,v,f] for g in ('intact','recessed') for v in ('reference',variant)})!=1:
            raise ArithmeticError('Unequal reference/candidate verification frequency coverage')
        for channel in ('mechanical_charge','full_electrode_charge'):
            for observable in ('intact','recessed','defect'):
                geoms=('intact','recessed') if observable=='defect' else (observable,)
                data={v:subtract(coeff('intact',v,f,channel),coeff('recessed',v,f,channel)) if observable=='defect' else coeff(observable,v,f,channel) for v in ('reference',variant)}
                metric=stable_compare(data['reference'],data[variant],target=2e-7,cache=out/'charge-norm-cache')
                ra=sum(meta[g,'reference'][f]['absolute_charge_l2_tail_bound'] for g in geoms)
                rb=sum(meta[g,variant][f]['absolute_charge_l2_tail_bound'] for g in geoms)
                denominator=metric['reference_norm']-metric['reference_norm_uncertainty']-ra
                upper=100*(metric['error_norm']+metric['error_norm_uncertainty']+ra+rb)/denominator if denominator>0 else float('inf')
                row=dict(frequency_hz=f,channel=channel,observable=observable,resolved_percent=metric['relative_l2_percent'],
                    upper_percent=upper,preferred_pass=upper<.1,norm=metric,reference_tail=ra,candidate_tail=rb,
                    verification_modes_requested=levels['intact','reference',f])
                rows.append(row);print('Charge comparison',f,channel,observable,row['resolved_percent'],upper,flush=True)
        save(out/f'charge-comparison-{variant}-{modes}-checkpoint.json',dict(rows=rows,complete=False))
    suffix='' if modes==512 else f'-{modes}'
    save(out/f'charge-comparison-{variant}{suffix}.json',dict(rows=rows,complete=len(rows)==36,
        preferred_pass=all(r['preferred_pass'] for r in rows),recording_s=350e-6,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed']);p.add_argument('--variant',choices=['reference',*OPTIONS],default='modal32')
    p.add_argument('--modes',type=int,default=512,choices=[512,1536,2048])
    p.add_argument('--frequencies',type=int,nargs='+',choices=list(FREQUENCIES))
    p.add_argument('--compare',action='store_true');a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    if a.compare:compare(out,a.variant,a.modes)
    elif a.geometry:run(out,a.geometry,a.variant,a.modes,a.frequencies or FREQUENCIES)
    else:p.error('--geometry or --compare required')


if __name__=='__main__':main()
