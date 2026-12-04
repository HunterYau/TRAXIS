"""Read-only modal-band diagnosis of saved fine component voltage series."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from examples.qualify_defect_methods import load
from examples.defect_unified_transient_compare import subtract
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save
from traxis.stable_modal_norm_research import stable_compare


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    original=ROOT/'outputs/defect-unified-transient/fine-transient-v3';f=200000;mode='S0'
    refs={g:load(original/f'{g}-reference-512.npz')[f,mode] for g in ('intact','recessed')}
    new={g:load(out/f'{g}-degree6-512.npz')[f,mode] for g in refs}
    full=stable_compare(subtract(refs['intact'],refs['recessed']),subtract(new['intact'],new['recessed']),target=2e-7,cache=out/'diagnostic-norm-cache')
    def band(r,lo,hi):
        mask=(r.natural_omega/(2*np.pi)>=lo)&(r.natural_omega/(2*np.pi)<hi)
        w=r.natural_omega[mask];s=r.natural_sine[mask]
        return SimpleNamespace(omega=w,sine=s,cosine=np.zeros(len(w)),natural_omega=w,natural_sine=s,duration_s=r.duration_s)
    rows=[]
    for lo,hi in ((0.,1e6),(1e6,3e6),(3e6,6e6),(6e6,7e6)):
        x=subtract(band(refs['intact'],lo,hi),band(refs['recessed'],lo,hi))
        y=subtract(band(new['intact'],lo,hi),band(new['recessed'],lo,hi))
        metric=stable_compare(x,y,target=2e-7,cache=out/'diagnostic-norm-cache')
        rows.append(dict(frequency_band_hz=[lo,hi],error_as_percent_of_complete_reference=100*metric['error_norm']/full['reference_norm'],
            note='Band error norms are diagnostic and must not be added as independent energies'))
    harmonic={g:100*abs(new[g].sine[-3]-refs[g].sine[-3])/abs(refs[g].sine[-3]) for g in refs}
    shifts=[]
    for g in refs:
        base=refs[g].natural_omega
        for variant in ('degree6','modal32'):
            candidate=load(out/f'{g}-{variant}-512.npz')[f,mode].natural_omega
            n=min(len(base),len(candidate));relative=100*(candidate[:n]/base[:n]-1)
            if relative.min() < -2e-6:raise ArithmeticError('Ritz ordering violated beyond numerical allowance')
            for lo,hi in ((0.,1e6),(1e6,3e6),(3e6,6e6)):
                mask=(base[:n]/(2*np.pi)>=lo)&(base[:n]/(2*np.pi)<hi)
                shifts.append(dict(geometry=g,variant=variant,band_hz=[lo,hi],
                    maximum_ordered_frequency_shift_percent=float(np.max(relative[mask])),
                    rms_ordered_frequency_shift_percent=float(np.sqrt(np.mean(relative[mask]**2))),
                    interpretation='Sorted Ritz eigenvalues; not an eigenvector-based physical mode match'))
    save(out/'ringdown-spectral-shifts.json',dict(rows=shifts))
    save(out/'ringdown-diagnosis.json',dict(excitation_hz=f,mode=mode,resolved_defect_percent=full['relative_l2_percent'],
        harmonic_voltage_error_percent=harmonic,bands=rows,full_plate_simulations=0,runpod_operations=0,
        scope='Retained finite series only, not an omitted-tail or full-waveform certificate'))
    print(json.dumps(dict(harmonic=harmonic,bands=rows),indent=2))


if __name__=='__main__':main()
