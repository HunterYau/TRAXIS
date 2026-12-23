"""Part D1: requalify aluminium damping and electrical loading with the current SM412 PZT (sm412-fitted), against small
direct runs (registration in docs/dsm-stage6-ray-walls-protocol.md, Part D). NEW module; q5_step4_bond, aluminum_damping
and electrical_loading are unchanged.

The Step 4 C2 quarter-slab cases with material 'sm412-fitted' (as Step 4's SM412-T30): nominal bond T30, 1 V impulse,
dt 3.251658 ns, 27,678 steps (90 us), GPU, < 2 GB device memory each.
  SM412-T30       ideal source, open receiver (baseline for the post-processing)
  SM412-RXDRIVE   receiver driven (its admittance, for the receiver loading factor)
  SM412-E1-LOAD   direct circuit: 50 ohm source, 1 m coax + scope load on the receiver
  SM412-E2-AL300  direct damping C = alpha M at fc = 300 kHz
Shortcut = Step 4 post-processing of SM412-T30 (electrical_loading.apply with Fs Fr; aluminum_damping.damp_impulse).
  python -m examples.q5_effects_sm412 run [names]     GPU runs (skips existing; checks free GPU memory >= 3 GB first)
  python -m examples.q5_effects_sm412 analyze
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples import q5_step4_bond as B

OUT = Path('outputs/q5-effects-sm412'); DOCS = Path('docs/research-results/q5-effects-sm412')
SM = 'sm412-fitted'
CASES = {'SM412-T30': dict(cfg='C2', bond=B.T30, material=SM),
         'SM412-RXDRIVE': dict(cfg='C2', bond=B.T30, material=SM, mode='rxdrive'),
         'SM412-E1-LOAD': dict(cfg='C2', bond=B.T30, material=SM, mode='circuit'),
         'SM412-E2-AL300': dict(cfg='C2', bond=B.T30, material=SM, mode='alpha', fc=300e3)}
LIMIT = 1e-3                                   # registered: worst judged envelope error (pre-window and full) <= 0.1 %


def gpu_free_gb():
    import subprocess
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])/1024


def run(names=None):
    OUT.mkdir(parents=True, exist_ok=True); B.OUT = OUT; B.CASES.update(CASES)
    for nm in (names or list(CASES)):
        free = gpu_free_gb()
        if free < 3.: raise SystemExit(f'GPU free {free:.1f} GB < 3 GB: not starting {nm}')
        print(f'{nm}: GPU free {free:.1f} GB', flush=True); B.run_case(nm)


def analyze():
    from traxis import electrical_loading as E
    from traxis.aluminum_damping import damp_impulse, loss_factor
    from examples import q5_rim_refinement as Q
    R = {n: dict(np.load(OUT/f'{n}.npz')) for n in CASES if (OUT/f'{n}.npz').exists()}
    for r in R.values(): r['meta'] = json.loads(str(r['meta']))
    DT = B.DT; n = B.STEPS; nf = 4*n; tap = E.end_taper(n, DT); e = E.load_config(); res = dict(limit=LIMIT, runs={k: {q: v for q, v in r['meta'].items() if q != 'bodies'} for k, r in R.items()})
    T, RX = R['SM412-T30'], R['SM412-RXDRIVE']
    qa = E.charge_response(T['volt_act'], T['meta']['capacitance_f'][0])*tap
    qr = E.charge_response(RX['volt'][:, 0], RX['meta']['capacitance_f'][1])*tap
    f, Ya = E.admittance(qa, DT, 4., nf); _, Yr = E.admittance(qr, DT, 2., nf)
    Za, Zr = 1/np.where(f == 0, 1, Ya), 1/np.where(f == 0, 1, Yr); Za[0] = Zr[0] = np.inf
    ZL = E.load_impedance(f, e['load_capacitance_f'], e['load_resistance_ohm'])
    Fs = E.source_factor(Za, e['source_series_ohm']); Fr = E.receiver_factor(ZL, Zr); Fs[0] = Fr[0] = 1.
    keep = f <= 1e6; np.savez(OUT/'factors.npz', f=f[keep], Fs=Fs[keep], Fr=Fr[keep], config=json.dumps(e))   # for examples.dsm_effects
    tab = {}
    for fc in (100e3, 150e3, 200e3, 250e3, 300e3):
        i = int(np.argmin(abs(f-fc)))
        tab[f'{fc/1e3:.0f}kHz'] = dict(C_eff_actuator_nf=float(np.imag(Ya[i])/(2*np.pi*f[i])*1e9), C_eff_receiver_nf=float(np.imag(Yr[i])/(2*np.pi*f[i])*1e9),
                                       source_factor=[float(abs(Fs[i])), float(np.degrees(np.angle(Fs[i])))],
                                       receiver_factor=[float(abs(Fr[i])), float(np.degrees(np.angle(Fr[i])))])
    post = dict(dt=DT, disp=E.apply(T['disp'], Fs, nf), volt=E.apply(T['volt'], Fs*Fr, nf))
    s = B.summary(Q.compare(post, R['SM412-E1-LOAD'])); eff = B.summary(Q.compare(post, T))
    res['electrical'] = dict(config=e, table=tab, shortcut_vs_direct=s, effect_size_loaded_vs_ideal=eff,
                             passed=bool(s['all']['env_pre'] <= LIMIT and s['all']['env_full'] <= LIMIT))
    eta, elog = loss_factor(); D = R['SM412-E2-AL300']; fc = D['meta']['fc']
    post = dict(dt=DT, disp=damp_impulse(T['disp'], DT, fc, eta), volt=damp_impulse(T['volt'], DT, fc, eta))
    rows = [r for r in Q.compare(post, D) if r['frequency_hz'] == fc]
    m = dict(env_pre=max(r['env_pre'] for r in rows), env_full=max(r['env_full'] for r in rows), peakrel_full=max(r['peakrel_full'] for r in rows))
    eff = [r for r in Q.compare(D, T) if r['frequency_hz'] == fc]
    res['aluminum_damping'] = dict(eta=eta, fc=fc, alpha_per_s=D['meta']['alpha_per_s'], shortcut_vs_direct_at_fc=m,
                                   effect_size_damped_vs_undamped_env_full=max(r['env_full'] for r in eff),
                                   passed=bool(m['env_pre'] <= LIMIT and m['env_full'] <= LIMIT))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'requalification.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ('electrical', 'aluminum_damping')}, indent=1, default=str)[:3000]); return res


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2].split(',') if len(sys.argv) > 2 else None)
    else: analyze()
