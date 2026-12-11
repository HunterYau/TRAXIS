"""Step 4 (a)-(e) on the C2 quarter slab: bond sensitivity, C1/C2/C3 with the nominal bond, electrical loading,
aluminum damping, PZT internal damping, and the direct-simulation verification runs.

Every run: sparse Q5 x Q3 bodies (quarter actuator at the origin, half receiver at 20 mm), the bond on both PZTs,
the stored C2-z3 time step and length (dt 3.251658 ns, 27,678 steps, 90 us), CG 50/64 (damped mass operator:
count computed), residual check every 1000 steps, PeakMonitor. 1 V impulse; bursts by exact convolution.
Nominal bond (assumed, not measured salol): 30 um, coverage 1, loss factor 0.02 as a centred stiffness-
proportional dashpot matched at f_ref = 175 kHz (band centre).
python -m examples.q5_step4_bond <run [names]|analyze> [out]
"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_rim_refinement as Q

OUT = Path('outputs/q5-step4'); DOCS = Path('docs/research-results/q5-step4')
DT, STEPS = 3.251658366518472e-09, 27678
F_REF = 175e3; PZT_Q = dict(quality_factor=100., reference_frequency_hz=300e3)
LIMIT_S = 600.

T30 = dict(thickness_m=30e-6, loss_factor=.02, damper=True)
CASES = {
    'P': dict(cfg='C2', bond=None),
    'T10': dict(cfg='C2', bond=dict(T30, thickness_m=10e-6)),
    'T20': dict(cfg='C2', bond=dict(T30, thickness_m=20e-6)),
    'T30': dict(cfg='C2', bond=T30),
    'T60': dict(cfg='C2', bond=dict(T30, thickness_m=60e-6)),
    'T30-undamped': dict(cfg='C2', bond=dict(T30, damper=False)),
    'ETA01': dict(cfg='C2', bond=dict(T30, loss_factor=.01)),
    'ETA10': dict(cfg='C2', bond=dict(T30, loss_factor=.10)),
    'COV80': dict(cfg='C2', bond=dict(T30, coverage=.8)),
    'C1-T30': dict(cfg='C1', bond=T30),
    'C3-T30': dict(cfg='C3', bond=T30),
    'PZTQ': dict(cfg='C2', bond=T30, body_damping=PZT_Q),
    'RXDRIVE': dict(cfg='C2', bond=T30, mode='rxdrive'),
    'E1-LOAD': dict(cfg='C2', bond=T30, mode='circuit'),
    'E2-AL300': dict(cfg='C2', bond=T30, mode='alpha', fc=300e3),
    'E3-AL100': dict(cfg='C2', bond=T30, mode='alpha', fc=100e3),
    'SM412-T30': dict(cfg='C2', bond=T30, material='sm412-fitted'),        # Step 5 prerequisite 3
}


def build(case):
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import build_mesh, host_system
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    cfg = Q.CONFIGS[case['cfg']]; mesh = build_mesh(Q.L, cfg['h'], Q.TH, cfg['patches'])
    hm, _ = plate_material(); pm, _ = pzt_material(case.get('material')); base, fixed, info = host_system(mesh, hm)
    mode = case.get('mode', 'normal'); first = 3*len(mesh.points); bodies = []
    el = dict(normal=('voltage', 'open'), rxdrive=('voltage', 'voltage'), circuit=('voltage', 'voltage'), alpha=('voltage', 'open'))[mode]
    bk = case.get('bond')
    for (g, quad, patch), e in zip(((DiskGeometry((0., 0.), .0035, .0002, 'top', 1), 'quarter', cfg['patches'][0]),
                                    (DiskGeometry((Q.RX, 0.), .0035, .0002, 'top', 1), 'half', cfg['patches'][1])), el):
        bond = None if bk is None else load_bond(reference_frequency_hz=F_REF, log=None, **bk)
        b = build_body(mesh, patch, g, quad, pm, z_order=3, electrical=e, fixed=fixed, first_dof=first, bond=bond,
                       body_damping=case.get('body_damping')); bodies.append(b); first = b.next_dof
    p = mesh.points; eta = np.tile(9*5400*4/Q.W*np.clip((np.maximum(p[:, 0], p[:, 1])-Q.INT)/Q.W, 0, 1)**3, 3)
    probes = np.array([int(np.argmin(np.linalg.norm(p-[0., r, z], axis=1))) for z in (Q.TH, 0.) for r in Q.PROBE_R])
    slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    return slab, probes, info, bodies


def run_case(name):
    import cupy as cp
    from traxis.aluminum_damping import alpha, loss_factor
    from traxis.electrical_loading import load_config
    from traxis.peak_monitor import PeakMonitor
    case = CASES[name]; mode = case.get('mode', 'normal'); path = OUT/f'{name}.npz'
    if path.exists(): print('SKIP', name, flush=True); return
    with PeakMonitor() as mon:
        slab, probes, info, bodies = build(case); sdt = slab.stable_dt(200)
        est = STEPS*(6.5e-3 if case['cfg'] != 'C3' else 7.5e-3)*(1.15 if slab.group.C is not None else 1.)
        print(f"ESTIMATE {name}: {info['vector_dofs']:,} host + {slab.group.N:,} body DOFs, {STEPS} steps, dt {DT*1e9:.4f} ns "
              f"(stable {sdt*1e9:.4f} ns, ratio {DT/sdt:.3f}), ~{est:.0f} s, RAM < 1 GB, device < 2 GB", flush=True)
        if DT > .95*sdt: raise RuntimeError(f'{name}: dt above 0.95 x stable')
        if 'material' in case:                                  # Step 5 rule: own coupled step x safety
            from traxis.time_step import coupled_step
            coupled_step(slab, DT, policy='raise')
        if est > LIMIT_S: raise RuntimeError(f'{name}: over the time limit')
        kw = dict(probes=probes, receivers=(1, 0), residual_check_every=1000, log=lambda s: None); extra = {}
        imp = np.zeros(STEPS); imp[0] = 1.
        if mode == 'rxdrive': kw['actuator'] = 1
        if mode == 'circuit':
            e = load_config(); extra['circuit'] = e
            kw['circuit'] = dict(source_series_ohm=e['source_series_ohm'], source_scale=4.,
                                 loads={1: dict(capacitance_f=e['load_capacitance_f'], resistance_ohm=e['load_resistance_ohm'], scale=2.)})
        if mode == 'alpha':
            eta, _ = loss_factor(); a = alpha(case['fc'], eta); slab.eta = slab.eta+a; extra.update(alpha_per_s=a, eta=eta, fc=case['fc'])
        t0 = time.perf_counter(); r = slab.run(DT, imp, STEPS, **kw); wall = time.perf_counter()-t0
        resid = max(max(x['potential'], x['mass']) for x in slab.residual_log)
        meta = dict(name=name, case={k: v for k, v in case.items()}, mode=mode, host_dofs=info['vector_dofs'], body_dofs=int(slab.group.N),
                    stable_dt_s=sdt, dt_s=DT, steps=STEPS, wall_s=wall, max_cg_residual=resid, mass_cg_iterations=int(getattr(slab.group, 'it_c', slab.group.it_m)),
                    capacitance_f=[float(c) for c in slab.group.cap], bodies=[b.report for b in bodies], **extra)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta.update(mon.peaks())
    np.savez(path, disp=r.disp, volt=r.volt[:, :1], volt_act=r.volt[:, 1], dt=DT, wall_s=wall, meta=json.dumps(meta, default=str))
    print('DONE', name, f"{wall:.0f} s, stable dt {sdt*1e9:.4f} ns, residual {resid:.1e}, RSS {meta['peak_rss_bytes']/1e9:.2f} GB, "
          f"device {meta['peak_device_used_bytes']/1e9:.2f} GB", flush=True)


# ---------------------------------------------------------------- analysis
def summary(rows):
    judged = [r for r in rows if r['frequency_hz'] >= 100e3 and not r['in_dip']]
    out = {}
    for grp, pre in (('all', ''), ('S0', 'S0'), ('A0', 'A0'), ('voltage', 'receiver')):
        sel = [r for r in judged if r['quantity'].startswith(pre)]
        out[grp] = dict(env_pre=max(r['env_pre'] for r in sel), phase_pre=max(r['phase_pre'] for r in sel),
                        peakrel_pre=max(r['peakrel_pre'] for r in sel), env_full=max(r['env_full'] for r in sel),
                        peakrel_full=max(r['peakrel_full'] for r in sel))
    d = [r for r in rows if r['in_dip']]; f50 = [r for r in rows if r['frequency_hz'] == 50e3]
    out['dip_270_285_env_pre'] = max(r['env_pre'] for r in d); out['f50_env_full_frame_affected'] = max(r['env_full'] for r in f50)
    return out


def dip(rec, lo=250e3, hi=340e3):
    """Receiver-voltage spectral minimum (the ~283 kHz dip): |H(f)| of the tapered impulse response, 16x padding."""
    from traxis.electrical_loading import end_taper
    h = rec['volt'][:, 0]*end_taper(len(rec['volt']), float(rec['dt'])); nf = 16*len(h)
    f = np.fft.rfftfreq(nf, float(rec['dt'])); H = abs(np.fft.rfft(h, nf)); m = (f >= lo) & (f <= hi)
    i = np.argmin(H[m]); return float(f[m][i]), float(H[m][i]/H[(f >= 100e3) & (f <= 250e3)].max())


def per_freq(rows):
    out = {}
    for r in rows:
        k = f"{int(r['frequency_hz']/1e3)}kHz"
        grp = 'voltage' if r['quantity'].startswith('receiver') else r['quantity'][:2]
        o = out.setdefault(k, {}).setdefault(grp, dict(env_pre=0., phase_pre=0., peakrel_pre=0.))
        for q in o: o[q] = max(o[q], r[q])
    return out


def stage_analyze():
    from traxis.aluminum_damping import damp_impulse, loss_factor
    from traxis import electrical_loading as E
    R = {n: dict(np.load(OUT/f'{n}.npz')) for n in CASES if (OUT/f'{n}.npz').exists()}
    for r in R.values(): r['meta'] = json.loads(str(r['meta']))
    res = dict(runs={n: {k: v for k, v in r['meta'].items() if k not in ('bodies',)} for n, r in R.items()})
    res['bond_reports'] = {n: r['meta']['bodies'][0].get('bond') for n, r in R.items()}
    # (a) bond sensitivity vs perfect bond; dip; stable dt
    sens = {}
    for n in ('T10', 'T20', 'T30', 'T60', 'T30-undamped', 'ETA01', 'ETA10', 'COV80', 'PZTQ'):
        if n not in R or 'P' not in R: continue
        ref = 'T30' if n in ('ETA01', 'ETA10', 'COV80', 'PZTQ', 'T30-undamped') else 'P'
        rows = Q.compare(R[n], R['P']); rows2 = Q.compare(R[n], R[ref]) if ref != 'P' else None
        sens[n] = dict(vs_perfect=summary(rows), per_freq_vs_perfect=per_freq(rows), dip_hz=dip(R[n])[0],
                       dip_shift_hz=dip(R[n])[0]-dip(R['P'])[0], stable_dt_s=R[n]['meta']['stable_dt_s'])
        if rows2: sens[n].update({f'vs_{ref}': summary(rows2), f'per_freq_vs_{ref}': per_freq(rows2)})
        print(n, 'vs P', {k: f"{100*v['env_pre']:.2f}%/{100*v['peakrel_pre']:.2f}%" for k, v in sens[n]['vs_perfect'].items() if isinstance(v, dict)},
              'dip', sens[n]['dip_hz'], 'shift', sens[n]['dip_shift_hz'], flush=True)
    if 'P' in R: sens['P'] = dict(dip_hz=dip(R['P'])[0], stable_dt_s=R['P']['meta']['stable_dt_s'])
    res['bond_sensitivity'] = sens
    # C1 -> C2 -> C3 with the nominal bond
    ref = {}
    for a, b in (('C1-T30', 'T30'), ('T30', 'C3-T30'), ('C1-T30', 'C3-T30')):
        if a in R and b in R:
            s = summary(Q.compare(R[a], R[b])); ref[f'{a} vs {b}'] = s; print(a, 'vs', b, f"judged env {100*s['all']['env_pre']:.2f}% peak-rel {100*s['all']['peakrel_pre']:.2f}%", flush=True)
    res['refinement_nominal_bond'] = ref
    # (b) electrical loading: impedances, effect, verification vs E1
    if all(k in R for k in ('T30', 'RXDRIVE')):
        n = STEPS; nf = 4*n; tap = E.end_taper(n, DT); e = E.load_config()
        qa = E.charge_response(R['T30']['volt_act'], R['T30']['meta']['capacitance_f'][0])*tap
        qr = E.charge_response(R['RXDRIVE']['volt'][:, 0], R['RXDRIVE']['meta']['capacitance_f'][1])*tap
        f, Ya = E.admittance(qa, DT, 4., nf); _, Yr = E.admittance(qr, DT, 2., nf)
        Za, Zr = 1/np.where(f == 0, 1, Ya), 1/np.where(f == 0, 1, Yr); Za[0] = Zr[0] = np.inf
        ZL = E.load_impedance(f, e['load_capacitance_f'], e['load_resistance_ohm'])
        Fs = E.source_factor(Za, e['source_series_ohm']); Fr = E.receiver_factor(ZL, Zr); Fs[0] = Fr[0] = 1.
        tab = {}
        for fc in (50e3, 100e3, 150e3, 200e3, 250e3, 283e3, 300e3):
            i = int(np.argmin(abs(f-fc)))
            tab[f'{fc/1e3:.0f}kHz'] = dict(Z_actuator_ohm=[float(abs(Za[i])), float(np.degrees(np.angle(Za[i])))],
                                           C_eff_actuator_nf=float(np.imag(Ya[i])/(2*np.pi*f[i])*1e9),
                                           Z_receiver_ohm=[float(abs(Zr[i])), float(np.degrees(np.angle(Zr[i])))],
                                           C_eff_receiver_nf=float(np.imag(Yr[i])/(2*np.pi*f[i])*1e9),
                                           source_factor=[float(abs(Fs[i])), float(np.degrees(np.angle(Fs[i])))],
                                           receiver_factor=[float(abs(Fr[i])), float(np.degrees(np.angle(Fr[i])))])
        res['electrical'] = dict(config=e, table=tab)
        post = dict(dt=DT, disp=E.apply(R['T30']['disp'], Fs, nf), volt=E.apply(R['T30']['volt'], Fs*Fr, nf))
        res['electrical']['loaded_vs_ideal'] = summary(Q.compare(post, R['T30']))
        if 'E1-LOAD' in R:
            rows = Q.compare(post, R['E1-LOAD']); res['electrical']['verification_vs_E1'] = dict(summary=summary(rows), per_freq=per_freq(rows))
            print('E1 loading verification', {k: f"{100*v['env_pre']:.3f}%" for k, v in summary(rows).items() if isinstance(v, dict)}, flush=True)
    # (c) aluminum damping: verification vs E2/E3 (direct C = alpha M on the whole assembly)
    eta, elog = loss_factor(); res['aluminum_damping'] = dict(eta=eta, log=elog)
    for nm in ('E2-AL300', 'E3-AL100'):
        if nm in R and 'T30' in R:
            fc = R[nm]['meta']['fc']; a = R[nm]['meta']['alpha_per_s']
            post = dict(dt=DT, disp=damp_impulse(R['T30']['disp'], DT, fc, eta), volt=damp_impulse(R['T30']['volt'], DT, fc, eta))
            rows = Q.compare(post, R[nm]); sel = [r for r in rows if r['frequency_hz'] == fc]
            res['aluminum_damping'][nm] = dict(fc=fc, alpha=a, matched_fc=dict(env_pre=max(r['env_pre'] for r in sel), env_full=max(r['env_full'] for r in sel),
                                                                               peakrel_full=max(r['peakrel_full'] for r in sel)),
                                               all_fc_same_rate=summary(rows), damped_vs_undamped=summary(Q.compare(R[nm], R['T30'])))
            print(nm, 'matched fc', res['aluminum_damping'][nm]['matched_fc'], flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'bond_loading_damping.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'run':
        for nm in (sys.argv[2].split(',') if len(sys.argv) > 2 else CASES): run_case(nm)
    else: stage_analyze()
