"""8-PZT run protocol: run parameters and fixed checks for future 8-PZT runs (user decisions 2026-12-14).

Run parameters only: no library default is changed (traxis.* defaults stay as they are).

Record length (decision 2): record 450 us; analyse at 400 us by default; the 350 / 400 / 450 us cuts stay available
(a cut = the first n_me4(L) slots of the 450 us record; bitwise equal to a run of length L, Stage B cut test).

Stability (decision 4, replaces the Stage B v1 criterion for future runs; the Stage B v1 FAIL is kept):
  PASS iff every recorded total-energy sample is finite, the energy never increases from one sample to the next
  (E[k+1] <= E[k] at every sample, no tolerance), and the energy at the end of the record is below its value at the
  halfway point: E(last sample) < E(halfway sample), halfway sample = the first sample at or after half the record's
  step count. The energy samples are those of the engine (Engine.energy every `energy_every` steps, all after the
  step-0 impulse; with a drive longer than one step the source would inject energy and this criterion would not apply).

Reciprocity (decision 3, limit fixed 2026-12-14): electrode conditions of every run = transmitter voltage-driven
  (1 V impulse at step 0, then 0 V, i.e. shorted), every other PZT open. Exact relation for transmitters a, b
  (derivation: docs/q5-reciprocity-open.md):
        V_b^(a) * Q_b^(b)  =  V_a^(b) * Q_a^(a)            (* = convolution in time, t = j dt, j >= 0)
  V_b^(a) = open-circuit voltage of b when a transmits; Q_x^(x) = C_x (V_x - w_x) = charge drawn by the driven
  electrode x (w_x = the engine's G u / C channel of the transmitter, V_x = the unit impulse). Judged on the
  5-cycle Hann bursts (traxis.record_time.burst_response, all 8 frequencies, whole record):
  max |burst(lhs) - burst(rhs)| / max |burst(rhs)| <= 1e-5.
"""
import math

import numpy as np

RECORD_US = 450
ANALYSIS_US = 400
CUTS_US = (350, 400, 450)
RECIPROCITY_LIMIT = 1e-5
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)


def stability_v2(energy, energy_steps, total_steps):
    """Decision-4 criterion on the engine's energy samples (energy[i] after step energy_steps[i])."""
    e = np.asarray(energy, float); s = np.asarray(energy_steps, int)
    if len(e) < 2 or len(e) != len(s): raise ValueError('need >= 2 energy samples with their step numbers')
    if np.any(np.diff(s) <= 0): raise ValueError('energy steps must increase')
    finite = bool(np.all(np.isfinite(e)))
    d = np.diff(e); non_increasing = bool(finite and np.all(d <= 0.))
    half = int(np.searchsorted(s, total_steps/2, side='left'))
    if half >= len(s) - 1: raise ValueError('no energy sample between the halfway point and the last sample')
    end_below_half = bool(finite and e[-1] < e[half])
    worst = int(np.argmax(d)) if len(d) else 0
    return dict(passed=bool(finite and non_increasing and end_below_half), finite=finite, non_increasing=non_increasing,
                end_below_halfway=end_below_half, max_increase=float(d.max()), max_increase_at_step=int(s[worst+1]),
                halfway_step=int(s[half]), energy_halfway=float(e[half]), energy_end=float(e[-1]),
                end_over_halfway=float(e[-1]/e[half]) if e[half] != 0 else math.inf)


def charge_sequence(w_tx, cap, n):
    """Q_x^(x) at t = j dt, j = 0..n, for the unit impulse V_x = delta_j0: C (delta - w); w slot k is at (k+1) dt."""
    return cap*np.r_[1., -np.asarray(w_tx, float)[:n]]


def voltage_sequence(v_rx, n):
    """Open-circuit voltage at t = j dt, j = 0..n (u^0 = 0)."""
    return np.r_[0., np.asarray(v_rx, float)[:n]]


def port_reciprocity_sides(v_b_of_a, w_a_of_a, cap_a, v_a_of_b, w_b_of_b, cap_b, n):
    """lhs = V_b^(a) * Q_b^(b), rhs = V_a^(b) * Q_a^(a) on slots k = 0..n-1 (t = (k+1) dt), the record convention."""
    from scipy.signal import fftconvolve
    lhs = fftconvolve(voltage_sequence(v_b_of_a, n), charge_sequence(w_b_of_b, cap_b, n))[1:n+1]
    rhs = fftconvolve(voltage_sequence(v_a_of_b, n), charge_sequence(w_a_of_a, cap_a, n))[1:n+1]
    return lhs, rhs


def burst_mismatch(lhs, rhs, dt, n, freqs=FREQS):
    """Per frequency: max |burst(lhs) - burst(rhs)| / max |burst(rhs)| (bursts of the slot sequences, whole record)."""
    from traxis.record_time import burst_response
    out = {}
    for fc in freqs:
        _, a = burst_response(lhs[:n], dt, fc); _, b = burst_response(rhs[:n], dt, fc)
        out[fc/1e3] = float(abs(a-b).max()/abs(b).max())
    return out


# ---------------------------------------------------------------------------------------------------- dataset run profile
# User decision 2026-12-14: every run that feeds the dataset method (scattering / recess tables) uses the a+b+c+d+i+g
# stack with central-difference time stepping (no ME4). ME4 at 2x stays the general default: SolverConfig() is unchanged.
#   (a) GLL-lumped body mass          body_mass='lumped'
#   (b) bit-identical fused summation  deterministic_cg=True
#   (c) constant-geometry fast path    constant_geometry=True
#   (d) FP32 plate where it pays       plate_precision='auto' (FP32 on consumer GPUs, FP64 on full-rate FP64 GPUs)
#   (i) condensed PZT potential        condensed_potential=True
#   (g) CUDA graphs, 48 steps          cuda_graph_steps=48
#   time stepping: central difference  time_scheme='cd' (me4_multiple is unused with CD and left at its default)
#   (h) batched transmitters and (j) running DFT stay off; not the legacy reference path.
DATASET_PROFILE = dict(body_mass='lumped', deterministic_cg=True, constant_geometry=True, plate_precision='auto',
                       condensed_potential=True, cuda_graph_steps=48, time_scheme='cd', batched_transmitters=False,
                       running_dft=False, legacy_reference=False)


def dataset_config():
    """SolverConfig for every run that feeds the dataset method (the a+b+c+d+i+g stack with CD; no overrides)."""
    from traxis.q5_solver import SolverConfig
    cfg = SolverConfig(**DATASET_PROFILE)
    if cfg.time_scheme != 'cd': raise AssertionError('dataset profile must use central-difference time stepping')
    return cfg
