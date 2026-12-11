"""Time labels of recorded histories (new module).

The 3-D CD loops (`sparse_pzt.SparseCoupledSlab.run`, `rim_patch.CoupledSlab.run`, `recess_slab.run`) apply the drive
of step k at t_k = k dt, advance u^k -> u^(k+1), and only then record. Record slot k therefore holds u^(k+1), the state
at t = (k+1) dt. (`plane_strain_sem.run` instead stores the rest state u^0 in slot 0, so its slot n is at n dt.)

    record_times(n, dt)            -> (k+1) dt for k = 0..n-1 (the label to use for SparseCoupledSlab records)
    with_rest_state(rec)           -> rec with the rest state u^0 = 0 prepended (slot n then sits at n dt)
    burst_response(h, dt, fc, ...) -> (t, y): exact convolution of an impulse-response record with a 5-cycle Hann
                                      burst, labelled consistently (the band-limited signal used for all analysis)
"""
import numpy as np


def record_times(n, dt):
    return (np.arange(n)+1.)*dt


def with_rest_state(rec):
    rec = np.asarray(rec); return np.concatenate([np.zeros((1,)+rec.shape[1:], rec.dtype), rec])


def burst_response(h, dt, fc, *, cycles=5, taper_s=5e-6):
    """Impulse response h (slot k at (k+1) dt, impulse at t = 0) convolved with the Hann burst b(t), t >= 0:
    y(t) = sum_k h_k b(t - (k+1) dt). Returned on t = (m+1) dt, m = 0..len(h)+burst-1 (record end taper as Step 5)."""
    from scipy.signal import fftconvolve
    from examples.q5_phase3_strip import burst
    h = np.asarray(h, float); n = len(h); m = int(round(taper_s/dt)); w = np.ones(n)
    if m: w[-m:] = .5*(1+np.cos(np.pi*np.arange(1, m+1)/m))
    N = n+int(np.ceil(cycles/fc/dt)); tb = np.arange(N)*dt
    b = burst(tb, fc) if cycles == 5 else burst(tb, fc, cycles)
    y = fftconvolve(h*w, b)[:N]                       # y[m] = sum_k h_k b((m-k) dt): time (m+1) dt
    return record_times(N, dt), y
