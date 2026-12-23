"""Part D2: examples.dsm_effects.process. Effects OFF must be the shortcut route exactly; each effect must act as specified."""
import numpy as np

from examples import dsm_causal_band5 as c5
from examples.dsm_effects import process
from traxis.aluminum_damping import damp_impulse

DT = 4.6118600513066685e-09*54; N = 4000; FC = [100e3, 250e3]


def _y(seed=3):
    rng = np.random.default_rng(seed); t = (np.arange(N)+1)*DT
    return sum(rng.standard_normal()*np.exp(-((t-t0)/8e-6)**2)*np.cos(2*np.pi*f*(t-t0)) for t0, f in ((60e-6, 120e3), (150e-6, 240e3), (300e-6, 180e3)))


def test_off_is_the_shortcut_route_exactly():
    y = _y(); a = process(y, DT, FC); b = c5.direct_b(y, DT, FC)
    for fc in FC: assert np.array_equal(a[fc], b[fc])


def test_damping_on_the_impulse_response_before_burst_and_filter():
    y = _y(); eta = 2e-3; a = process(y, DT, FC, dict(damping=True), eta=eta)
    for fc in FC: assert np.array_equal(a[fc], c5.direct_b(damp_impulse(y, DT, fc, eta), DT, [fc])[fc])


def test_loading_unit_factors_change_nothing():
    y = _y(); f = np.linspace(0, 1e6, 501); one = np.ones_like(f, complex)
    a = process(y, DT, FC, dict(loading=True, input='generator'), fac=(f, one, one)); b = c5.direct_b(y, DT, FC)
    for fc in FC: assert np.linalg.norm(a[fc]-b[fc]) <= 1e-12*np.linalg.norm(b[fc])


def test_generator_factor_only_with_generator_input():
    y = _y(); f = np.linspace(0, 1e6, 501); one = np.ones_like(f, complex); Fs = .8*one; b = c5.direct_b(y, DT, FC)
    act = process(y, DT, FC, dict(loading=True, input='actuator'), fac=(f, Fs, one))
    gen = process(y, DT, FC, dict(loading=True, input='generator'), fac=(f, Fs, one))
    for fc in FC:
        assert np.linalg.norm(act[fc]-b[fc]) <= 1e-12*np.linalg.norm(b[fc])
        assert np.linalg.norm(gen[fc]-.8*b[fc]) <= 1e-12*np.linalg.norm(b[fc])
