"""Dataset method in 3D (DSM stage 4): incident-field decomposition at a defect position, reciprocity pairing, assembly
(NEW research module; nothing in the production path imports it).

Conventions (as traxis.axisym_waves / axisym_harmonic):
  * spectra X(f) = sum x(t_k) exp(-i w t_k) on absolute times t_k;
  * order-n "cos family": u = (U_r cos n th, U_th sin n th, U_z cos n th); "sin family" (the cos family rotated by pi/(2n)):
    u = (U_r sin n th, -U_th cos n th, U_z sin n th); n = 0: u = (U_r, U_th, U_z) (Lamb + torsional SH);
  * U from axisym_waves.cyl_basis formulas (propagating waves carry sqrt(pi k / 2)); profiles in the TOP-SURFACE convention:
    each wave's profile divided by c = u_top / |u_top| (top-face in-plane entry real positive), as the amendment-7 conv_table,
    so a table T in that convention is T_top = apply_conv(T, c_table);
  * scattered outgoing coefficients b = T a (a regular-wave coefficients of the incident field), per order and family.
Reciprocity (derived in docs/dsm-stage4-method.md):
  (V_m^d - V_m^h) Q_m^(m) = P(u_sc^(a), u_h^(m)) - V_a^{h,(m)} P(u_sc^(a), u_h^(a)),
  P(1, 2) = int_C (sigma_1 e_r . u_2 - sigma_2 e_r . u_1) dS = sum_{n, family, wave} b_i a^(m)_i c_n W_{n,i},
  W_{n,i} = rho int_z (t[H2_i] . U[J_i] - t[J_i] . U[H2_i]) dz,  c_n = pi (n >= 1), 2 pi (n = 0).
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.special import h2vp, hankel2, jv, jvp

LAB = ['S0', 'A0', 'SH0']                     # propagating waves below 470 kHz (A1 / SH1 cut on at 487.8 kHz)


def plate_cells(h=.0025, ze=(0., .002, .003175), order=5):
    """Healthy cells of the 3D plate discretisation (in-plane element width h, the two layers of the shared mesh)."""
    from traxis import axisym_waves as aw
    from traxis.material_config import plate_material
    m, _ = plate_material(); E, nu, rho = m.young_pa, m.poisson, m.density_kg_m3
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))
    return SimpleNamespace(cells={k: aw.cell(order, h, list(ze), lam, mu, rho, k) for k in ('lamb', 'sh')}, h=h, ze=np.asarray(ze, float),
                           lam=lam, mu=mu, rho=rho, order=order)


class Waves:
    """Propagating waves S0, A0, SH0 at one frequency, top-surface convention."""

    def __init__(self, pc, f, dt):
        from traxis import axisym_waves as aw
        ms = aw.ModeSet(pc.cells, pc.h, float(f), dt); self.f = f; self.pc = pc
        self.k, self.prof, self.kind = [], [], []
        for lab in LAB:
            j = ms.index(lab)
            if j is None: raise ArithmeticError(f'{lab} not found at {f:.0f} Hz')
            pr = ms.prof[j].copy(); comp = 0 if ms.kind[j] == 'lamb' else 1; c = pr[-1, comp]/abs(pr[-1, comp]); pr /= c
            self.k.append(float(ms.k[j].real)); self.prof.append(pr); self.kind.append(ms.kind[j])
        self.k = np.array(self.k)

    # --- fields
    def U(self, i, n, r, zi, kind, deriv=False):
        """(U_r, U_th, U_z) of wave i, order n, at radii r (array) and profile rows zi (array, same length); kind 'J' or 'H2'.
        deriv=True also returns d/dr."""
        Zf, Zp = (jv, jvp) if kind == 'J' else (hankel2, h2vp)
        k = self.k[i]; x = k*np.asarray(r, float); Z, Z1 = Zf(n, x), Zp(n, x); s = math.sqrt(math.pi*k/2); pr = self.prof[i][np.asarray(zi)]
        U = np.zeros((len(x), 3), complex)
        if self.kind[i] == 'lamb':
            U[:, 0] = 1j*pr[:, 0]*Z1; U[:, 1] = -1j*n*pr[:, 0]*Z/x; U[:, 2] = pr[:, 2]*Z
        else:
            U[:, 0] = -1j*n*pr[:, 1]*Z/x; U[:, 1] = 1j*pr[:, 1]*Z1
        U *= s
        if not deriv: return U
        Z2 = -Z1/x-(1-n*n/x**2)*Z; dU = np.zeros_like(U)
        if self.kind[i] == 'lamb':
            dU[:, 0] = 1j*pr[:, 0]*k*Z2; dU[:, 1] = -1j*n*pr[:, 0]*k*(Z1/x-Z/x**2); dU[:, 2] = pr[:, 2]*k*Z1
        else:
            dU[:, 0] = -1j*n*pr[:, 1]*k*(Z1/x-Z/x**2); dU[:, 1] = 1j*pr[:, 1]*k*Z2
        return U, dU*s

    # --- pairing constant
    def W(self, n, rho, j=None, i=None):
        """W_{n} = rho int_z (t[H2_i] . U[J_j] - t[J_j] . U[H2_i]) dz on the cylinder r = rho (no theta factor); j defaults
        to i. Through-thickness: GLL quadrature and differentiation per layer (the cell's discretisation)."""
        from traxis.tensor_hex import line_rule
        j = i if j is None else j; pc = self.pc; p = pc.order; g, w, D, *_ = line_rule(p); g, w, D = np.asarray(g), np.asarray(w), np.asarray(D)
        tot = 0j
        for layer in range(len(pc.ze)-1):
            z0, z1 = pc.ze[layer], pc.ze[layer+1]; hz = z1-z0; rows = np.arange(layer*p, layer*p+p+1); Dz = D*(2/hz); wz = w*hz/2
            r = np.full(len(rows), rho)

            def fields(a, kind):
                U, dU = self.U(a, n, r, rows, kind, deriv=True); dz = Dz@U; return U, dU, dz

            def traction(U, dU, dz):
                er, eth, ez = dU[:, 0], (U[:, 0]+n*U[:, 1])/rho, dz[:, 2]
                srr = pc.lam*(er+eth+ez)+2*pc.mu*er
                srt = pc.mu*(-n*U[:, 0]/rho+dU[:, 1]-U[:, 1]/rho)
                srz = pc.mu*(dz[:, 0]+dU[:, 2])
                return np.c_[srr, srt, srz]
            Uh, dUh, dzh = fields(i, 'H2'); Uj, dUj, dzj = fields(j, 'J')
            th, tj = traction(Uh, dUh, dzh), traction(Uj, dUj, dzj)
            tot += np.sum(wz*(np.sum(th*Uj, axis=1)-np.sum(tj*Uh, axis=1)))
        return rho*tot


def c_n(n):
    return 2*math.pi if n == 0 else math.pi


def n_incident(waves, r_max, margin=10):
    """Order count for the incident field: ceil(k_max r_max) + margin (the k r rule, check (b) diagnosis). With per_wave=True
    use n_incident_waves."""
    return int(math.ceil(waves.k.max()*r_max))+margin


def n_incident_waves(waves, r_max, margin=10):
    """Per-wave k r rule: N_i = ceil(k_i r_max) + margin. Orders above a wave's own N_i are not determined by the ring data
    (J_n(k_i r) is negligible there) and are left out: with the common N (k_max), the S0 / SH0 columns of high order are
    fitted to noise with huge coefficients (Stage 5 test 5.2, first run)."""
    return [int(math.ceil(k*r_max))+margin for k in waves.k]


def basis_columns(waves, n_max, xy, zi):
    """Regular-wave basis at points (xy relative to the centre (N, 2), profile rows zi (N,)), Cartesian components stacked
    (3N rows: x block, y block, z block). Columns: (n, family, wave) with family 'c' / 's' (n = 0: 'c' only). n_max: one
    order limit for all waves, or a list per wave."""
    nm = list(n_max) if np.ndim(n_max) else [int(n_max)]*len(waves.k)
    r = np.hypot(xy[:, 0], xy[:, 1]); th = np.arctan2(xy[:, 1], xy[:, 0]); co, si = np.cos(th), np.sin(th)
    cols, keys = [], []
    for n in range(max(nm)+1):
        cn, sn = np.cos(n*th), np.sin(n*th)
        for i in range(len(waves.k)):
            if n > nm[i]: continue
            U = waves.U(i, n, r, zi, 'J')
            fams = (('c', cn, sn, 1.),) if n == 0 else (('c', cn, sn, 1.), ('s', sn, cn, -1.))
            for fam, f1, f2, sg in fams:
                if n == 0: ur, ut, uz = U[:, 0], U[:, 1], U[:, 2]
                else: ur, ut, uz = U[:, 0]*f1, sg*U[:, 1]*f2, U[:, 2]*f1
                cols.append(np.r_[ur*co-ut*si, ur*si+ut*co, uz]); keys.append((n, fam, i))
    return np.array(cols).T, keys


def fit_incident(waves, n_max, xy, zi, ux, uy, uz):
    """Least-squares regular-wave coefficients of a (healthy, source-free) field sampled at the nodes. Returns
    (coef dict {(n, fam, i): a}, relative residual, condition estimate)."""
    A, keys = basis_columns(waves, n_max, xy, zi); y = np.r_[ux, uy, uz]
    s = np.linalg.norm(A, axis=0); s[s == 0] = 1.; As = A/s
    c, *_, sv = np.linalg.lstsq(As, y, rcond=None); c = c/s
    res = float(np.linalg.norm(A@c-y)/max(np.linalg.norm(y), 1e-300))
    return dict(zip(keys, c)), res, float(sv[0]/sv[-1])


# ------------------------------------------------------------------------------------------------ charge-driven maps
def charge_spectrum(w, cap, dt, f):
    """Q^(x)(f) of the voltage-driven transmitter x (unit impulse V at t = 0): Q_j = C (delta_j0 - w_{j-1}) at t = j dt
    (q5_plate8_protocol.charge_sequence); w slot k at (k+1) dt."""
    w = np.asarray(w, float); t = (np.arange(len(w))+1)*dt; f = np.asarray(f, float)
    out = np.empty(len(f), complex)
    for a in range(0, len(f), 64):
        out[a:a+64] = cap*(1-np.exp(-2j*np.pi*f[a:a+64, None]*t[None, :])@w)
    return out


def charge_kernel(w, cap, dt, D, nfft, f_pass=560e3, f_stop=900e3):
    """Two-sided samples (period nfft D dt, negative lags wrapped to the end) of the band-limited Q^{-1} on the map grid:
    K(f) = taper(f) / Q(f), taper = 1 below f_pass, raised-cosine to 0 at f_stop (everything used later lies below 470 kHz;
    the taper removes the out-of-band near-zeros of Q that otherwise make the kernel ring for the whole period).
    For signals band-limited below f_pass, sum_l k_l x(t - l D dt) = (q^{-1} * x)(t) (full-rate inverse charge sequence)."""
    from scipy.fft import irfft, rfft
    w = np.asarray(w, float); L = nfft*D
    if L < len(w)+1: raise ValueError('kernel period shorter than the record')
    f = np.arange(nfft//2+1)/(L*dt); Q = cap*(1-rfft(np.r_[0., w], n=L)[:nfft//2+1])
    x = np.clip((f-f_pass)/(f_stop-f_pass), 0, 1); taper = .5*(1+np.cos(np.pi*x))
    return irfft(taper/Q, n=nfft)


def to_charge_driven(y, kernel):
    """Map record y (samples, channels) of a voltage-driven run -> the unit-charge-driven record: circular convolution
    with the two-sided kernel (period len(kernel) >= 4 x the record, so the wrap of the decayed kernel is negligible; the
    caller checks kernel_wrap)."""
    from scipy.fft import irfft, rfft
    y = np.asarray(y, np.float64); n = len(y); N = len(kernel)
    if N < 2*n: raise ValueError('kernel period too short')
    return irfft(rfft(y, n=N, axis=0)*rfft(kernel)[:, None], n=N, axis=0)[:n]


def kernel_wrap(kernel, n):
    """Largest |k| outside lags [-n/4, 3n] (what a record of n samples could pick up by wrap), relative to max|k|."""
    k = np.abs(np.asarray(kernel)); N = len(k); keep = np.zeros(N, bool); keep[:min(N, 3*n)] = True; keep[N-n//4:] = True
    return float(k[~keep].max()/k.max()) if (~keep).any() else 0.


# ------------------------------------------------------------------------------------------------ map spectra
def map_spectrum(y, meta, freqs, *, t_split=None, scale=None):
    """Spectrum of map samples y (samples, channels): X(f) = [D sum_j y_j e^{-i w (j+1) D dt}] / H(e^{i w dt}). With t_split,
    returns (early, late): samples with t < t_split and t >= t_split (raw-record time split, exact: early + late = all)."""
    from traxis.dsm_maps import response
    dt, D, sos = meta['dt_s'], meta['decimation'], np.asarray(meta['sos']); f = np.asarray(freqs, float)
    t = (np.arange(len(y))+1)*D*dt; E = np.exp(-2j*np.pi*f[:, None]*t[None, :])*(D/response(sos, dt, f))[:, None]
    if scale is not None: E = E*scale
    y = np.asarray(y, np.float64)
    if t_split is None: return E@y
    m = t < t_split; return E[:, m]@y[m], E[:, ~m]@y[~m]


# ------------------------------------------------------------------------------------------------ synthesis
def synth(X, freqs, period, t, dt_unit):
    """Inverse of the bin DFT X(f_k) = sum_j x(t_j) e^{-i w_k t_j} (samples at spacing dt_unit) for a signal periodic in
    `period` and band-limited to the given one-sided bins f_k = k / period:
        x(t) = (dt_unit / period) sum_{k, -k} X e^{i w_k t}   (DC / Nyquist bins counted once).
    Commensurate grids (period = N dt_unit) use irfft (exact rfft inverse); otherwise a direct sum (the 900 us period is not a
    multiple of the solver dt)."""
    f = np.asarray(freqs, float); X = np.asarray(X, complex); t = np.asarray(t, float); N = period/dt_unit
    k = np.rint(f*period).astype(int)
    if np.any(abs(k-f*period) > 1e-6): raise ValueError('frequencies are not bins of the period')
    if abs(N-round(N)) < 1e-9*N:
        from scipy.fft import irfft
        N = int(round(N)); j = np.rint(t/dt_unit).astype(int)
        if np.any(abs(j*dt_unit-t) > 1e-6*dt_unit): raise ValueError('t not on the grid')
        F = np.zeros(N//2+1, complex); F[k] = X; return irfft(F, n=N)[j % N]
    wgt = np.where((k == 0), 1., 2.); out = np.zeros(len(t))
    for a in range(0, len(t), 4096):
        out[a:a+4096] = np.real(np.exp(2j*np.pi*t[a:a+4096, None]*f[None, :])@(wgt*X))
    return out*dt_unit/period


def basis_columns_fast(waves, n_max, xy, zi):
    """basis_columns with one Bessel evaluation per wave (all orders at once; J_n' = (J_{n-1} - J_{n+1}) / 2) instead of
    three per order: same columns, same order (checked to round-off)."""
    nm = list(n_max) if np.ndim(n_max) else [int(n_max)]*len(waves.k)
    r = np.hypot(xy[:, 0], xy[:, 1]); th = np.arctan2(xy[:, 1], xy[:, 0]); co, si = np.cos(th), np.sin(th); zi = np.asarray(zi)
    pre = []
    for i, k in enumerate(waves.k):
        x = k*r; J = jv(np.arange(nm[i]+2)[:, None], x[None, :]); J1 = np.empty_like(J[:-1]); J1[0] = -J[1]
        J1[1:] = (J[:-2]-J[2:])/2; pre.append((x, J, J1, math.sqrt(math.pi*k/2), waves.prof[i][zi]))
    cols, keys = [], []
    for n in range(max(nm)+1):
        cn, sn = np.cos(n*th), np.sin(n*th)
        for i in range(len(waves.k)):
            if n > nm[i]: continue
            x, J, J1, s, pr = pre[i]; Z, Z1 = J[n], J1[n]
            if waves.kind[i] == 'lamb': U = (1j*pr[:, 0]*Z1*s, -1j*n*pr[:, 0]*Z/x*s, pr[:, 2]*Z*s)
            else: U = (-1j*n*pr[:, 1]*Z/x*s, 1j*pr[:, 1]*Z1*s, np.zeros(len(x), complex))
            fams = (('c', cn, sn, 1.),) if n == 0 else (('c', cn, sn, 1.), ('s', sn, cn, -1.))
            for fam, f1, f2, sg in fams:
                if n == 0: ur, ut, uz = U
                else: ur, ut, uz = U[0]*f1, sg*U[1]*f2, U[2]*f1
                cols.append(np.r_[ur*co-ut*si, ur*si+ut*co, uz]); keys.append((n, fam, i))
    return np.array(cols).T, keys
