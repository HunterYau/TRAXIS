"""Free-PZT datasheet check of the candidate PZT profiles against the part actually used (STEMINC SMD07T02R412WL).

Profiles: nce51 (default), sm412-fitted (v2), pzt5a (Berlincourt 1964). For each:
  * free 3-D disk (examples.q5_step4_datasheet: Q5 x Q3 disk, meshes n_in 2 and 3, z_order 3): free capacitance and
    radial resonance (lowest electrically coupled mode, short circuit); verdict on n_in 2 as before;
  * material coupling factors k31, kp, k33, k15 (thin-disk formulas, examples.q5_sm412_fit.checks);
  * coupled stable time step on the Step 4 C2 quarter slab with the nominal 30 um bond (traxis.time_step).
Acceptance (configs/pzt/steminc-smd07t02r412wl.json): capacitance 3000 pF +/-15 %, radial resonance 300 +/-10 kHz,
kp >= 0.55. Resonant impedance <= 10 ohm is not checked (needs a loss model).
python -m examples.q5_pzt_candidates <datasheet NAME|step|report>
"""
import gc
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

DOCS = Path('docs/research-results/q5-pzt-candidates'); NAMES = ('nce51', 'sm412-fitted', 'pzt5a')
SPEC = Path('configs/pzt/steminc-smd07t02r412wl.json')


def step():
    import cupy as cp
    from examples.q5_step4_bond import T30, build
    from traxis.time_step import coupled_step
    out = {}
    for mat in NAMES:
        slab, _, info, bodies = build(dict(cfg='C2', bond=T30, material=mat)); _, rep = coupled_step(slab, None, log=None)
        out[mat] = dict(stable_dt_s=rep['stable_dt_s'], limit_dt_s=rep['limit_dt_s'])
        print(mat, f"coupled stable {rep['stable_dt_s']*1e9:.4f} ns", flush=True)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'stable_step.json').write_text(json.dumps(out, indent=1))


def report():
    from examples.q5_sm412_fit import checks
    from traxis.material_config import pzt_material
    spec = json.loads(SPEC.read_text()); C0 = spec['capacitance_f']*1e9; ct = spec['capacitance_relative_tolerance']
    f0, ft = spec['radial_resonance_hz']/1e3, spec['radial_resonance_tolerance_hz']/1e3; kmin = spec['radial_coupling_kp_min']
    steps = json.loads((DOCS/'stable_step.json').read_text()); res = dict(spec=str(SPEC), materials={})
    for nm in NAMES:
        _, log = pzt_material(nm); prof = json.loads(Path(log['file']).read_text())
        s, d, e = (np.array(prof[k], float) for k in ('compliance_E_m2_n', 'd_c_n', 'relative_permittivity_T'))
        c = checks(s, d, e, float(prof['density_kg_m3']))
        ds = json.loads(Path(f'docs/research-results/q5-step4/datasheet_check_{nm}.json').read_text())['cases']
        a, b = ds['n_in=2, z_order=3'], ds['n_in=3, z_order=3']
        r = dict(profile=log['id'], k31=c['k31'], kp=c['kp'], k33=c['k33'], k15=c['k15'], poisson_12=c['poisson_12'],
                 planar_frequency_constant_hz_m=c['planar_frequency_constant_hz_m'], thin_disk_radial_khz=c['radial_resonance_7mm_thin_disk_hz']/1e3,
                 free_capacitance_nf=a['free_capacitance_nf'], free_capacitance_nf_finer=b['free_capacitance_nf'],
                 radial_resonance_khz=a['radial_resonance_khz'], radial_resonance_khz_finer=b['radial_resonance_khz'],
                 k_eff_fr_fa=a['k_eff'], coupled_stable_dt_s=steps[nm]['stable_dt_s'])
        r['pass'] = dict(capacitance=bool(abs(r['free_capacitance_nf']/C0-1) <= ct), radial_resonance=bool(abs(r['radial_resonance_khz']-f0) <= ft),
                         kp_min=bool(r['kp'] >= kmin))
        r['pass_all'] = all(r['pass'].values()); res['materials'][nm] = r
        print(nm, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    (DOCS/'candidates.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'datasheet':
        subprocess.run([sys.executable, '-m', 'examples.q5_step4_datasheet', sys.argv[2], '2x3,3x3'], check=True)
    else: {'step': step, 'report': report}[a]()
