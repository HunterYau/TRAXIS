"""Step 5 prerequisite 3: C2 slab pair, SM412-fitted vs NCE51 (both with the nominal 30 um bond, same dt / length).
Also the rejected first fit (fit A, s13/s33 kept) for the record. Metrics as Step 4 (q5_step4_bond.summary / dip).
python -m examples.q5_step5_sm412_compare
"""
import json
from pathlib import Path

import numpy as np

from examples import q5_rim_refinement as Q
from examples.q5_step4_bond import dip, per_freq, summary

S4, S5 = Path('outputs/q5-step4'), Path('outputs/q5-step5'); DOCS = Path('docs/research-results/q5-step5')


def load(p):
    r = dict(np.load(p)); r['meta'] = json.loads(str(r['meta'])); return r


def main():
    ref = load(S4/'T30.npz'); res = dict(reference='T30 (NCE51, 30 um bond)', dip_reference_hz=dip(ref)[0])
    from examples.q5_step5_coverage import spectrum_ratio
    for tag, p in (('sm412_fitted', S4/'SM412-T30.npz'), ('sm412_fitA_rejected', S5/'SM412A-T30.npz')):
        if not p.exists(): continue
        r = load(p); rows = Q.compare(r, ref)
        res[tag] = dict(vs_nce51=summary(rows), per_freq=per_freq(rows), dip_hz=dip(r)[0], dip_shift_hz=dip(r)[0]-dip(ref)[0],
                        stable_dt_s=r['meta']['stable_dt_s'], capacitance_f=r['meta']['capacitance_f'], wall_s=r['meta']['wall_s'],
                        peak_rss=r['meta']['peak_rss_bytes'], peak_device=r['meta']['peak_device_used_bytes'],
                        receiver_spectrum_ratio=spectrum_ratio(dict(volt=r['volt'], dt=r['dt']), dict(volt=ref['volt'], dt=ref['dt'])))
        s = res[tag]['vs_nce51']
        print(tag, {g: f"{100*s[g]['env_pre']:.2f}%/{100*s[g]['peakrel_pre']:.2f}%" for g in ('S0', 'A0', 'voltage')},
              'dip', res[tag]['dip_hz'], 'stable', res[tag]['stable_dt_s'], 'ratio', {k: round(v, 3) for k, v in res[tag]['receiver_spectrum_ratio'].items()})
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'sm412_vs_nce51.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
