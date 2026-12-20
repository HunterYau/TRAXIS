"""DSM assembly pipeline (stage 4c): maps x table x maps per frequency with the exact electrode reciprocity, time synthesis
on the 900 us period, and the v3 processing used for the direct runs.

Formulation (docs/dsm-stage4-method.md):
  V_m^sc = P(u_sc^(a), g_m) - V_m^{h,(a)} * P(u_sc^(a), g_a)
  * u_sc^(a): outgoing waves b = T a_a (a_a: regular-wave coefficients of transmitter a's voltage-driven healthy map);
  * g_m: receiver m's healthy map driven by a unit CHARGE impulse (time-domain deconvolution of the voltage-driven map by
    the band-limited Q_m^{-1}; exact over the record);
  * P(1, 2) = sum_{n, family, wave} c_n W_{n,i} b_i a2_i;
  * no 900 us wrap: map records are split at T_SPLIT (raw-record time); only the pairs (early tx x all rx) + (late tx x early
    rx) are kept (all pairs that reach outputs t <= 2 T_SPLIT); the transmitter self term is W4-filtered, cut at the
    record length and convolved with the direct healthy record V_m^{h,(a)} (causal).
"""
import json
import math
from pathlib import Path

import numpy as np

from traxis import dsm_method as dmm

BINS = np.arange(19, 423)/900e-6
PERIOD = 900e-6
T_SPLIT = 250e-6


# ------------------------------------------------------------------------------------------------------------ loading
def load_run(d):
    d = Path(d); z = np.load(d/'records.npz', allow_pickle=False); meta = json.loads(str(z['meta']))
    run = dict(dir=d, volt=z['volt'], dt=float(z['dt']), meta=meta, ids=meta['ids'], tx=meta['transmitter'], cap=meta['capacitance_f'])
    if (d/'map.npy').exists():
        run['map_meta'] = meta['map']; mn = np.load(d/'map_nodes.npz'); run['map_nodes'] = {k: mn[k] for k in mn.files}
    return run


def transmitter_w(run):
    """The transmitter's w record (slot k at (k+1) dt): its column in P order."""
    return run['volt'][:, run['ids'].index(run['tx'])]


def group_samples(run, name, *, charge=False, kernel_cache={}):
    """Map samples (samples, 3 x nodes) of one position group, component-major (x block, y block, z block); optionally
    converted to unit-charge drive."""
    mn = run['map_nodes']; idx = mn[f'group_{name}']; nn = len(mn['nodes'])
    rec = np.load(run['dir']/'map.npy', mmap_mode='r'); cols = np.r_[idx, idx+nn, idx+2*nn]
    y = np.asarray(rec[:, cols], np.float64)
    if charge:
        mm = run['map_meta']; key = (str(run['dir']), len(y))
        if key not in kernel_cache:
            nfft = 1 << int(math.ceil(math.log2(8*len(y))))
            kernel_cache[key] = dmm.charge_kernel(transmitter_w(run), run['cap'][run['ids'].index(run['tx'])], run['dt'], mm['decimation'], nfft)
        y = dmm.to_charge_driven(y, kernel_cache[key])
    return y, mn['points'][idx]


# ------------------------------------------------------------------------------------------------------------ fits
def fit_position(run, name, centre, *, charge=False, t_split=T_SPLIT, n_max_cap=None, pc=None, transform=None, bins=BINS, log=None):
    """Regular-wave coefficients of one map group at every bin, for the early / late raw-record parts (t_split) or the
    whole record (t_split None). transform: (R (2x2), map point -> plate point function) for the symmetry rotation: points are
    mapped by `transform[1]`, vectors by R. Returns dict(keys, early, late | full, residual, cond, n_inc)."""
    pc = pc or dmm.plate_cells(); y, pts = group_samples(run, name, charge=charge); nn = len(pts)
    if transform is not None:
        R, fpt = transform; pts = np.c_[fpt(pts[:, :2]), pts[:, 2]]
        vx, vy = y[:, :nn], y[:, nn:2*nn]; y = np.c_[R[0, 0]*vx+R[0, 1]*vy, R[1, 0]*vx+R[1, 1]*vy, y[:, 2*nn:]]
    xy = pts[:, :2]-np.asarray(centre, float); zi = np.where(pts[:, 2] > 1e-3, -1, 0)
    rmax = float(np.hypot(xy[:, 0], xy[:, 1]).max())
    parts = dmm.map_spectrum(y, run['map_meta'], bins, t_split=t_split)
    parts = parts if isinstance(parts, tuple) else (parts,)
    out = dict(n_inc=[], residual=[], cond=[], coef=[[] for _ in parts]); keys_all = None
    for b, f in enumerate(bins):
        wv = dmm.Waves(pc, f, run['dt']); N = dmm.n_incident(wv, rmax)
        if n_max_cap is not None: N = min(N, n_max_cap)
        A, keys = dmm.basis_columns(wv, N, xy, zi); s = np.linalg.norm(A, axis=0); s[s == 0] = 1.
        Y = np.stack([p[b] for p in parts], axis=1)          # (3 nn, parts)
        Yr = Y.reshape(3, nn, -1).reshape(3*nn, -1)
        c, *_ = np.linalg.lstsq(A/s, Yr, rcond=None); c = c/s[:, None]
        res = np.linalg.norm(A@c-Yr, axis=0)/np.maximum(np.linalg.norm(Yr, axis=0), 1e-300)
        full = np.linalg.norm(A@c.sum(1)-Yr.sum(1))/max(np.linalg.norm(Yr.sum(1)), 1e-300)
        out['n_inc'].append(N); out['residual'].append(float(full)); out['cond'].append(None)
        for j in range(len(parts)): out['coef'][j].append(dict(zip(keys, c[:, j])))
        if log and b % 50 == 0: log(f'    {name} bin {b} ({f/1e3:.1f} kHz): N {N}, residual {full:.2e}')
    return out


# ------------------------------------------------------------------------------------------------------------ table
def load_table(D=40, d=2.):
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import apply_conv, conv_table, load_T
    st, T1 = load_T(tag(D, d)); c, q = conv_table(D, d, False); Tt = apply_conv(T1, c)
    fr = np.array(st['freqs_hz'])
    if not np.allclose(fr, BINS, rtol=0, atol=1e-3): raise RuntimeError('table bins differ from the assembly bins')
    N = max(Tt); return {n: Tt[n][:, :3, :3] for n in Tt}, dict(N=N, N_rule=st.get('N'), min_q_top=float(np.nanmin(q[:, :3])))


# ------------------------------------------------------------------------------------------------------------ pairing
def scatter(T, coef, b):
    """Outgoing coefficients per (n, family): b = T_n a (3 waves)."""
    out = {}
    for (n, fam, i), v in coef.items():
        if n not in T or i != 0: continue
        a = np.array([coef.get((n, fam, j), 0.) for j in range(3)]); bb = T[n][b]@a
        for j in range(3): out[(n, fam, j)] = bb[j]
    return out


def pair(bsc, coef_rx, Wn):
    """P = sum c_n W_{n,i} b_i g_i."""
    return sum(dmm.c_n(n)*Wn[i]*v*coef_rx.get((n, fam, i), 0.) for (n, fam, i), v in bsc.items())


def W_table(pc, dt, bins=BINS):
    out = []
    for f in bins:
        wv = dmm.Waves(pc, f, dt); out.append([wv.W(0, .03, i=i) for i in range(3)])
    return np.array(out)


def assemble_single(T, Wt, inc, rxg, selfg, v_h_ma, dt, *, bins=BINS, scale=1.):
    """Per-bin V^sc spectrum pieces. inc: fit_position(tx map, voltage, split) -> coef[0] early / coef[1] late; rxg / selfg:
    fit_position(charge-driven, split) of the receiver and of the transmitter itself. Returns (P_main, P_self) per bin."""
    Pm = np.zeros(len(bins), complex); Ps = np.zeros(len(bins), complex)
    for b in range(len(bins)):
        bE = scatter(T, inc['coef'][0][b], b); bL = scatter(T, inc['coef'][1][b], b)
        gF = {k: rxg['coef'][0][b].get(k, 0.)+rxg['coef'][1][b].get(k, 0.) for k in rxg['coef'][0][b]}
        sF = {k: selfg['coef'][0][b].get(k, 0.)+selfg['coef'][1][b].get(k, 0.) for k in selfg['coef'][0][b]}
        Pm[b] = scale*(pair(bE, gF, Wt[b])+pair(bL, rxg['coef'][0][b], Wt[b]))
        Ps[b] = scale*(pair(bE, sF, Wt[b])+pair(bL, selfg['coef'][0][b], Wt[b]))
    return Pm, Ps


def to_time(Pm, Ps, v_h_ma, dt, steps, *, bins=BINS):
    """W4-filtered assembled V^sc on the record slots t = (k+1) dt, k < steps:
    y = synth(W4 P_main) - [cut_{record}(synth(W4 P_self)) (*) V_m^{h,(a)}] (causal convolution on the dt grid)."""
    from scipy.signal import fftconvolve
    from examples.dataset_step2_axisym import band_weight_v4
    W4 = band_weight_v4(bins); t = (np.arange(steps)+1)*dt
    y_main = dmm.synth(W4*Pm, bins, PERIOD, t, dt)
    rho = dmm.synth(W4*Ps, bins, PERIOD, np.r_[0., t[:-1]], dt)      # rho at t = j dt, j = 0..steps-1 (Q-sequence grid)
    y_self = fftconvolve(rho, np.asarray(v_h_ma, float)[:steps])[:steps]   # v slot k at (k+1) dt: (rho * v)[k] at (k+1) dt
    return y_main-y_self, dict(main=y_main, self=y_self)


def process(y, dt, freqs, *, prefiltered):
    """v3 processing: burst (5-cycle Hann) then the W4 band on the full record (skipped for the assembled signal, which is
    already W4-filtered on the 900 us period). Returns {fc: signal on t = (k+1) dt}."""
    from examples.dataset_step2_axisym import band_v4, bursts
    out = {}
    for fc in freqs:
        b = bursts(np.asarray(y, float), dt, [fc])[fc]; out[fc] = b if prefiltered else band_v4(b, dt)
    return out


def compare(y_asm, y_dir, dt, fc, win_end):
    from traxis.mesh_pass_metrics import windowed_errors
    t = (np.arange(len(y_dir))+1)*dt; r = windowed_errors(t, y_asm, y_dir, win_end, fc)
    keep = t < win_end
    return dict(envelope=r['envelope_relative'], phase_periods=r['phase_periods'], norm_dir=float(np.linalg.norm(y_dir[keep])))
