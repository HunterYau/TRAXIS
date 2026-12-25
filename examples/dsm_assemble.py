"""DSM assembly pipeline (stage 4c): maps x table x maps per frequency with the exact electrode reciprocity, time synthesis
on the 900 us period, and the v3-compatible processing.

Formulation (docs/dsm-stage4-method.md):
  V_m^sc = P(u_sc^(a), g_m) - V_m^{h,(a)} * P(u_sc^(a), g_a)
  * u_sc^(a): outgoing waves b = T a (a: regular-wave coefficients of transmitter a's voltage-driven healthy map at the
    recess centre);
  * g_x: PZT x's healthy map driven by a unit CHARGE impulse (the voltage-driven map convolved with the band-limited
    inverse charge sequence of x's own run);
  * P(1, 2) = sum_{n, family, wave} c_n W_{n,i} b_i g_i;
  * the 900 us wrap is avoided by splitting both maps at t_split (raw-record time) and keeping (early tx x all rx) + (late tx x
    early rx): every pair with t1 + t3 < 2 t_split (outputs up to 2 t_split are complete) while all content stays below
    t1_max + t3_max + T duration < 900 us;
  * the self term is W4-filtered, cut at the record length and convolved (causally) with the direct healthy record V_m^{h,(a)}.
Coefficient arrays: (bins, parts, n, family, wave) with family 0 = cos, 1 = sin (n = 0: cos only), zeros beyond a wave's own
k r order limit (dsm_method.n_incident_waves).
"""
import json
import math
from pathlib import Path

import numpy as np

from traxis import dsm_method as dmm

BINS = np.arange(19, 423)/900e-6
PERIOD = 900e-6
NMAX = 64
FITS = Path('outputs/dsm/fits')


# ------------------------------------------------------------------------------------------------------------ loading
def load_run(d):
    d = Path(d); z = np.load(d/'records.npz', allow_pickle=False); meta = json.loads(str(z['meta']))
    run = dict(dir=d, volt=z['volt'], dt=float(z['dt']), meta=meta, ids=meta['ids'], tx=meta['transmitter'], cap=meta['capacitance_f'])
    if (d/'map.npy').exists() or (d/'map_by_node.npy').exists():
        run['map_meta'] = meta['map']; mn = np.load(d/'map_nodes.npz'); run['map_nodes'] = {k: mn[k] for k in mn.files}
    return run


def transmitter_w(run):
    return run['volt'][:, run['ids'].index(run['tx'])]


def charge_kernel_for(run, nsamp):
    mm = run['map_meta']; nfft = 1 << int(math.ceil(math.log2(8*nsamp)))
    k = dmm.charge_kernel(transmitter_w(run), run['cap'][run['ids'].index(run['tx'])], run['dt'], mm['decimation'], nfft)
    return k, dmm.kernel_wrap(k, nsamp)


def group_samples(run, name, *, charge=False):
    """Map samples (samples, 3 x nodes) of one position group, component-major (x, y, z blocks); optionally converted to a
    unit-charge drive. Returns (y, points, kernel wrap or None)."""
    mn = run['map_nodes']; idx = mn[f'group_{name}']; nn = len(mn['nodes'])
    rec = np.load(run['dir']/'map.npy', mmap_mode='r'); cols = np.r_[idx, idx+nn, idx+2*nn]
    y = np.asarray(rec[:, cols], np.float64); wrap = None
    if charge:
        k, wrap = charge_kernel_for(run, len(y)); y = dmm.to_charge_driven(y, k)
    return y, mn['points'][idx], wrap


# ------------------------------------------------------------------------------------------------------------ fits
# Method v2 (docs/dsm-stage5-amendment1.md): None = v1 (sharp split, sharp record end); dict(ramp=Delta, end=t_window) =
# cos^2 split ramps of half-width Delta around t_split and a cos^2 taper from t_window to the record end. Set by the drivers.
MAP_V2 = None


def _fit_tag(run, name, charge, t_split, transform):
    tagx = f"{Path(run['dir']).name}_{name}_{'Q' if charge else 'V'}_{'all' if t_split is None else f'{t_split*1e6:g}us'}"
    if MAP_V2 is not None: tagx += f"_v2r{MAP_V2['ramp']*1e6:g}e{MAP_V2['end']*1e6:g}"
    return tagx+('' if transform is None else f"_{transform[2]}")


def map_windows(t, t_split, T_rec):
    """(w_early, w_late) or (w_all,) on the map sample times (v1: sharp; v2: smooth)."""
    if MAP_V2 is None:
        return (np.ones_like(t),) if t_split is None else ((t < t_split).astype(float), (t >= t_split).astype(float))
    e0 = MAP_V2['end']; we = np.ones_like(t); m = t > e0; we[m] = np.cos(.5*np.pi*np.clip((t[m]-e0)/(T_rec-e0), 0, 1))**2
    if t_split is None: return (we,)
    d = MAP_V2['ramp']; wE = np.ones_like(t); m = t > t_split-d; wE[m] = np.cos(.5*np.pi*np.clip((t[m]-t_split+d)/(2*d), 0, 1))**2
    return (wE*we, (1-wE)*we)


def fit_position(run, name, centre, *, charge=False, t_split=None, transform=None, bins=BINS, pc=None, cache=True, log=None):
    """Regular-wave coefficients of one map group at every bin: dict(coef (bins, parts, NMAX+1, 2, 3), residual (bins,),
    energy (bins,), N (bins, 3)). parts: (early, late) with t_split, else (all,). transform = (R 2x2, point map, label) for
    the symmetry rotation (points mapped, vectors rotated by R). Cached in outputs/dsm/fits."""
    return fit_positions([(run, charge)], name, centre, t_split=t_split, transform=transform, bins=bins, pc=pc, cache=cache, log=log)[0]


def fit_positions(items, name, centre, *, t_split=None, transform=None, bins=BINS, pc=None, cache=True, log=None):
    """fit_position for several (run, charge) items of the same plate / group: one basis per bin, one least-squares solve with
    all right-hand sides (the basis is the expensive part). Returns the list of fit dicts (cached per item)."""
    tags = [_fit_tag(r, name, c, t_split, transform) for r, c in items]; out = [None]*len(items); todo = []
    for j, t in enumerate(tags):
        if cache and (FITS/f'{t}.npz').exists():
            z = np.load(FITS/f'{t}.npz'); out[j] = {k: z[k] for k in z.files}
        else: todo.append(j)
    if not todo: return out
    pc = pc or dmm.plate_cells(); Ys, wraps, pts0 = [], [], None
    for j in todo:
        run, charge = items[j]; y, pts, wrap = group_samples(run, name, charge=charge); nn = len(pts)
        if transform is not None:
            R, fpt = transform[0], transform[1]; pts = np.c_[fpt(pts[:, :2]), pts[:, 2]]
            vx, vy = y[:, :nn].copy(), y[:, nn:2*nn].copy(); y[:, :nn] = R[0, 0]*vx+R[0, 1]*vy; y[:, nn:2*nn] = R[1, 0]*vx+R[1, 1]*vy
        if pts0 is None: pts0 = pts
        elif pts.shape != pts0.shape or not np.allclose(pts, pts0, rtol=0, atol=1e-9): raise ValueError('batched fits need the same map nodes')
        if MAP_V2 is None:
            parts = dmm.map_spectrum(y, run['map_meta'], bins, t_split=t_split); parts = parts if isinstance(parts, tuple) else (parts,)
        else:
            mm = run['map_meta']; ts = (np.arange(len(y))+1)*mm['decimation']*mm['dt_s']
            parts = tuple(dmm.map_spectrum(y*w[:, None], mm, bins) for w in map_windows(ts, t_split, len(run['volt'])*run['dt']))
        Ys.append(np.stack(parts, axis=-1)); wraps.append(wrap); del y              # (bins, 3 nn, parts)
    pts = pts0; xy = pts[:, :2]-np.asarray(centre, float); zi = np.where(pts[:, 2] > 1e-3, -1, 0); rmax = float(np.hypot(xy[:, 0], xy[:, 1]).max())
    P = Ys[0].shape[-1]; Y = np.concatenate(Ys, axis=-1); nb = len(bins); fam = {'c': 0, 's': 1}
    coef = np.zeros((len(todo), nb, P, NMAX+1, 2, 3), complex); res = np.zeros((len(todo), nb)); en = np.zeros((len(todo), nb)); Ns = np.zeros((nb, 3), int)
    for b, f in enumerate(bins):
        wv = dmm.Waves(pc, f, items[todo[0]][0]['dt']); N = dmm.n_incident_waves(wv, rmax)
        if max(N) > NMAX: raise ValueError('NMAX too small')
        A, keys = dmm.basis_columns_fast(wv, N, xy, zi); s = np.linalg.norm(A, axis=0); s[s == 0] = 1.
        c, *_ = np.linalg.lstsq(A/s, Y[b], rcond=None); c = c/s[:, None]; Ns[b] = N
        for q in range(len(todo)):
            cq = c[:, q*P:(q+1)*P]; yt = Y[b][:, q*P:(q+1)*P].sum(1)
            res[q, b] = np.linalg.norm(A@cq.sum(1)-yt)/max(np.linalg.norm(yt), 1e-300); en[q, b] = np.linalg.norm(yt)**2
            for jj, (n, fm, i) in enumerate(keys): coef[q, b, :, n, fam[fm], i] = cq[jj]
        if log and b % 100 == 0: log(f'    {tags[todo[0]]} (+{len(todo)-1}) bin {b} ({f/1e3:.1f} kHz): N {N}')
    for q, j in enumerate(todo):
        o = dict(coef=coef[q], residual=res[q], energy=en[q], N=Ns, rmax=np.array(rmax), kernel_wrap=np.array(np.nan if wraps[q] is None else wraps[q]))
        if cache: FITS.mkdir(parents=True, exist_ok=True); np.savez(FITS/f'{tags[j]}.npz', **o)
        out[j] = o
    return out


# ------------------------------------------------------------------------------------------------------------ table
def load_table(D=40, d=2., scale=1.):
    """Top-convention table, propagating 3 x 3 block, as an array (bins, NMAX+1, 3, 3) (orders beyond the table: 0)."""
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import apply_conv, conv_table, load_T
    st, T1 = load_T(tag(D, d)); c, q = conv_table(D, d, False); Tt = apply_conv(T1, c)
    fr = np.array(st['freqs_hz'])
    if not np.allclose(fr, BINS, rtol=0, atol=1e-3): raise RuntimeError('table bins differ from the assembly bins')
    T = np.zeros((len(fr), NMAX+1, 3, 3), complex)
    for n, Tn in Tt.items():
        if n <= NMAX: T[:, n] = np.nan_to_num(Tn[:, :3, :3])*scale
    return T, dict(orders=sorted(Tt), N_rule=st.get('N'), min_q_top=float(np.nanmin(q[:, :3])))


# ------------------------------------------------------------------------------------------------------------ pairing
def W_table(dt, bins=BINS, r=.030, pc=None):
    """c_n W_{n,i} (bins, NMAX+1, 3): the full pairing weight. Cached."""
    pc = pc or dmm.plate_cells(); path = FITS/f'W_{dt:.6e}.npy'
    if path.exists(): return np.load(path)
    out = np.zeros((len(bins), NMAX+1, 3), complex)
    for b, f in enumerate(bins):
        wv = dmm.Waves(pc, f, dt)
        for n in range(NMAX+1):
            for i in range(3): out[b, n, i] = dmm.c_n(n)*wv.W(n, r, i=i)
    FITS.mkdir(parents=True, exist_ok=True); np.save(path, out); return out


def scatter(T, a):
    """b[bin, part, n, fam, :] = T[bin, n] @ a[bin, part, n, fam, :]."""
    return np.einsum('bnij,bpnfj->bpnfi', T, a)


def pair(CW, b, g):
    """sum_{n, fam, i} c_n W_{n,i} b g -> (bins,) for single parts b (bins, n, fam, i), g likewise."""
    return np.einsum('bni,bnfi,bnfi->b', CW, b, g)


def pairs_split(CW, bsc, g):
    """Early/late pairing: bsc, g (bins, parts, ...). parts == 1: plain product; parts == 2: (E x all) + (L x E)."""
    if bsc.shape[1] == 1: return pair(CW, bsc[:, 0], g[:, 0])
    return pair(CW, bsc[:, 0], g[:, 0]+g[:, 1])+pair(CW, bsc[:, 1], g[:, 0])


# ------------------------------------------------------------------------------------------------------------ synthesis
def to_time(Pm, Ps, v_h_ma, dt, steps, *, bins=BINS):
    """W4-filtered assembled V^sc on the record slots t = (k+1) dt, k < steps:
    y = synth(W4 P_main) - [cut_record(synth(W4 P_self)) (*) V_m^{h,(a)}] (causal convolution on the dt grid)."""
    from scipy.signal import fftconvolve
    from examples.dataset_step2_axisym import band_weight_v4
    W4 = band_weight_v4(bins); t = (np.arange(steps)+1)*dt
    y_main = dmm.synth(W4*Pm, bins, PERIOD, t, dt)
    rho = dmm.synth(W4*Ps, bins, PERIOD, np.arange(steps)*dt, dt)          # rho at t = j dt, j = 0..steps-1
    y_self = fftconvolve(rho, np.asarray(v_h_ma, float)[:steps])[:steps]    # slot k at (k+1) dt
    return y_main-y_self, dict(main=y_main, self=y_self)


def bursts_of(y, dt, freqs):
    """5-cycle Hann bursts of an already W4-filtered signal (the band is not applied again)."""
    from examples.dataset_step2_axisym import bursts
    return bursts(np.asarray(y, float), dt, list(freqs))


def band_generic(y, dt, weight):
    """Zero-phase band W on the full record (zero-padded to next_fast_len(4 n)), the v3 rule for any weight function."""
    from scipy.fft import irfft, next_fast_len, rfft
    y = np.asarray(y, float); n = len(y); N = next_fast_len(4*n)
    return irfft(weight(np.arange(N//2+1)/(N*dt))*rfft(y, n=N), n=N)[:n]


# ------------------------------------------------------------------------------------------------------------ driver
def assemble(tx_run, rx_runs, site, centre, T, CW, *, t_split, steps, receivers, log=None, inc_run=None):
    """Single-defect assembly without a wall correction. tx_run: healthy map run of the transmitter a (V^{h,(a)} records and
    a's own charge-driven map for the self term); rx_runs {m: healthy map run of m}; site / centre: map group and the defect
    centre (m). inc_run overrides the incident field only (negative control: wrong transmitter).
    Returns {m: dict(y, main, self, Pm, Ps)} on t = (k+1) dt, k < steps."""
    inc = fit_position(inc_run or tx_run, site, centre, t_split=t_split, log=log)
    gA = fit_position(tx_run, site, centre, charge=True, t_split=t_split, log=log)
    bsc = scatter(T, inc['coef']); Ps = pairs_split(CW, bsc, gA['coef']); out = {}
    for m in receivers:
        gm = fit_position(rx_runs[m], site, centre, charge=True, t_split=t_split, log=log)
        Pm = pairs_split(CW, bsc, gm['coef']); v = tx_run['volt'][:, tx_run['ids'].index(m)]
        y, parts = to_time(Pm, Ps, v, tx_run['dt'], steps); out[m] = dict(y=y, **parts, Pm=Pm, Ps=Ps)
    return out
