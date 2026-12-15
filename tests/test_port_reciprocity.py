"""Open-receiver port reciprocity on a small dense model that steps exactly like traxis.q5_engine (CPU, numpy).

Engine conventions: drive force -g_a V (force_b), open receiver = stiffness + g g' / C (open term), channel G u / C
(volt_b), centred dashpot (M + dt/2 C)(u+ - 2u + u-) = dt^2 (f - K x) - dt C (u - u-), x = u (CD) or
x = z = u - dt^2/12 M^-1 K u (ME4, K including the open term)."""
import unittest

import numpy as np

from examples import q5_plate8_protocol as P


def _model(seed=3, n=30):
    rng = np.random.default_rng(seed)
    m = rng.uniform(.5, 2., n); Mh = np.diag(np.sqrt(m))
    Q, _ = np.linalg.qr(rng.standard_normal((n, n))); w = 2*np.pi*np.geomspace(4e4, 3e6, n)
    K = Mh@Q@np.diag(w**2)@Q.T@Mh; K = .5*(K+K.T)
    C = 1e-7*K + 2e3*np.diag(m)                                    # Rayleigh-type, symmetric PSD
    caps = (1.3e-9, 1.1e-9)
    g = [rng.standard_normal(n), rng.standard_normal(n)]
    for i in range(2):                                             # open-circuit stiffening g g'/C ~ 5 % of K's scale
        g[i] *= np.sqrt(.05*np.abs(np.diag(K)).mean()*caps[i]/(g[i]@g[i]/n))
    return np.diag(m), K, C, g, caps


def _run(model, act, dt, steps, scheme):
    M, K0, C, g, caps = model; rx = 1-act
    K = K0 + np.outer(g[rx], g[rx])/caps[rx]                        # the other PZT open, the transmitter voltage-set
    A = M + .5*dt*C; Ai = np.linalg.inv(A); Mi = np.linalg.inv(M)
    u_old = np.zeros(len(M)); u = np.zeros(len(M)); v_rx = np.zeros(steps); w_tx = np.zeros(steps)
    for k in range(steps):
        f = -g[act]*(1. if k == 0 else 0.)
        x = u - dt**2/12*Mi@(K@u) if scheme == 'me4' else u
        r = dt**2*(f - K@x) - dt*C@(u-u_old)
        un = 2*u - u_old + Ai@r
        v_rx[k] = g[rx]@un/caps[rx]; w_tx[k] = g[act]@un/caps[act]
        u_old, u = u, un
    return v_rx, w_tx


def _mismatch(model, dt, steps, scheme, freqs=(150e3, 300e3)):
    caps = model[4]
    v_b_a, w_a = _run(model, 0, dt, steps, scheme); v_a_b, w_b = _run(model, 1, dt, steps, scheme)
    lhs, rhs = P.port_reciprocity_sides(v_b_a, w_a, caps[0], v_a_b, w_b, caps[1], steps)
    plain = P.burst_mismatch(np.asarray(v_b_a), np.asarray(v_a_b), dt, steps, freqs)
    return max(P.burst_mismatch(lhs, rhs, dt, steps, freqs).values()), max(plain.values())


class PortReciprocity(unittest.TestCase):
    def test_exact_for_central_difference(self):
        model = _model(); exact, plain = _mismatch(model, 2e-8, 3000, 'cd')
        self.assertLess(exact, 1e-11)
        self.assertGreater(plain, 1e-3)                            # the plain V-V swap is not a reciprocal pair

    def test_me4_defect_is_second_order_in_dt(self):
        model = _model()
        e2, _ = _mismatch(model, 2e-8, 3000, 'me4'); e1, _ = _mismatch(model, 1e-8, 6000, 'me4')
        self.assertGreater(e2, 1e-9)
        self.assertAlmostEqual(e2/e1, 4., delta=.4)

    def test_stability_v2(self):
        s = np.arange(1, 11)*960
        self.assertTrue(P.stability_v2(np.linspace(1., .5, 10), s, 9600)['passed'])
        e = np.linspace(1., .5, 10); e[4] = e[3] + 1e-12
        r = P.stability_v2(e, s, 9600); self.assertFalse(r['passed']); self.assertFalse(r['non_increasing'])
        r = P.stability_v2(np.ones(10), s, 9600); self.assertTrue(r['non_increasing']); self.assertFalse(r['end_below_halfway'])
        e = np.linspace(1., .5, 10); e[2] = np.nan; self.assertFalse(P.stability_v2(e, s, 9600)['passed'])
        self.assertEqual(P.stability_v2(np.linspace(1., .5, 10), s, 9600)['halfway_step'], 4800)


if __name__ == '__main__':
    unittest.main()
