"""Archive actual LOCAL component measurements; never fabricate plate results."""
import argparse,json,csv,shutil,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--input',type=Path,default=ROOT/'outputs/defect-acceleration-v2/run-001');ap.add_argument('--output',type=Path,default=ROOT/'docs/evidence/defect-acceleration-v2');a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    files={'exact-operator-n4.json':'n4-v4/operator-check.json','mass-alternatives.json':'mass-profile/profile.json','native-spsv.json':'spsv-profile/profile.json','mass-halo-sweep.json':'local-inverse-sweep/profile.json','packed-tensor-and-combined.json':'packed-and-combined/profile.json','preconditioner-precision.json':'preconditioner-storage/profile.json','changing-state-n1.json':'transient-n1/transient-check.json','changing-state-n4.json':'transient-n4/transient-check.json','full-duration-exact.json':'full-duration-components/summary.json','full-duration-fourth.json':'polynomial-gpu-002/summary.json','polynomial-gpu-timings.json':'polynomial-gpu-002/timings.json','current-geometry-temporal.json':'current-geometry-time/temporal.json','current-geometry-factorized.json':'current-geometry-time/factorized-temporal.json','current-pzt-reduction.json':'current-geometry-time/pzt-reduction.json','current-pzt-enriched.json':'current-geometry-time/pzt-reduction-enriched.json','final-integration.json':'final-integration/final-integration.json','fine-contact-integration.json':'fine-contact-integration/final-integration.json','recording-restart.json':'recording-final-004/recording-check.json'}
    for dest,source in files.items():shutil.copyfile(a.input/source,a.output/dest)
    from scipy.interpolate import CubicSpline
    from scipy.signal import hilbert
    from traxis.signal_comparison import waveform_metrics
    rows=[]
    for f in range(50000,300001,50000):
        ref={};pred={}
        for tag in ('intact','defective'):
            with np.load(a.input/f'full-duration-components/{tag}-reference/{f//1000}khz/waveforms.npz') as z:ref[tag]={k:z[k].copy() for k in ('time_s','voltage_v','driven_charge_c')}
            with np.load(a.input/f'polynomial-gpu-002/{tag}-fourth/{f//1000}khz/waveforms.npz') as z:pred[tag]={k:z[k].copy() for k in ('time_s','voltage_v','driven_charge_c')}
        for observable in ('intact','defective','defect-induced'):
            t=ref['intact']['time_s'];pt=pred['intact']['time_s']
            def get(bank,key):return bank['defective'][key]-bank['intact'][key] if observable=='defect-induced' else bank[observable][key]
            x=get(ref,'voltage_v')[:,1];y=CubicSpline(pt,get(pred,'voltage_v')[:,1])(t);xr=get(ref,'driven_charge_c');yr=CubicSpline(pt,get(pred,'driven_charge_c'))(t);ex=abs(hilbert(x));ey=abs(hilbert(y));carrier=np.exp(-2j*np.pi*f*t);fx=np.trapezoid(x*carrier,t);fy=np.trapezoid(y*carrier,t)
            metric=waveform_metrics(x,y);rows.append(dict(frequency_hz=f,observable=observable,**metric,envelope_l2_percent=100*np.linalg.norm(ex-ey)/np.linalg.norm(ex),envelope_pearson=np.corrcoef(ex,ey)[0,1],carrier_amplitude_difference_percent=100*(abs(fy)/abs(fx)-1),carrier_phase_difference_degree=np.angle(fy/fx,deg=True),driven_charge_error_percent=100*np.linalg.norm(xr-yr)/np.linalg.norm(xr)))
    with (a.output/'all-frequency-component-results.csv').open('w',newline='') as out:w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    before=json.loads((a.input/'before-sha256.json').read_bytes());changed=[]
    def sha(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*2**20),b''):h.update(block)
        return h.hexdigest()
    for rel,h in before.items():
        if not (ROOT/rel).exists() or sha(ROOT/rel)!=h:changed.append(rel)
    registry=json.loads((ROOT/'configs/research/component-optimization-reference.json').read_bytes());archives=registry['reference_archives']+json.loads((ROOT/'docs/evidence/defect-independent-method-qualification/manifest.json').read_bytes())['frozen_modal_archives'];frozen=[dict(path=r['path'],matches=sha(ROOT/r['path'])==r['sha256']) for r in archives]
    expected=['traxis/defect_scientific_post.py'];unexpected=[p for p in changed if p not in expected]
    preservation=dict(preexisting_files_checked=len(before),changed=changed,expected_modifications=expected,modification_reason='One-line numeric snapshot selector excludes state-layout metadata; no solver/integration change',unexpected_changes=unexpected,all_unchanged=not changed,frozen_archives=frozen,original_solver_and_LTS_unchanged=not unexpected,full_plate_simulations=0,runpod_operations=0)
    (a.output/'preservation.json').write_text(json.dumps(preservation,indent=2)+'\n')
    if unexpected or not all(f['matches'] for f in frozen):raise ArithmeticError('Unexpected original/frozen file changes')
    (a.output/'before-sha256.json').write_bytes((a.input/'before-sha256.json').read_bytes())
    print('Archived local measurements; checked preexisting files',len(before),'frozen files',len(frozen),'unexpected changes',len(unexpected))

if __name__=='__main__':main()
