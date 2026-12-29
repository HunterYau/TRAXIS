"""Analysis of the small glue runs (docs/dsm-glue-protocol.md, steps 1-3): modes on rings, sending and receiving values, checks, interpolation.

  python -m examples.dsm_glue_table checks | table | interpolate | pair
"""
import hashlib
import json
import sys

import numpy as np
from scipy.special import hankel2, jv, jvp

from examples import dsm_causal_band5 as c5, dsm_dataset_json as dj, dsm_glue as g, dsm_response as rs, dsm_rw_walls as rw
from traxis.electrical_loading import charge_response

F = rw.grid_freqs('g1800'); K = np.load(dj.RES.parents[3]/'dataset510/tables/material/all_k.npy').real; W = 2*np.pi*F; MODES = ('S0', 'A0'); BURSTS = (100e3, 150e3, 200e3, 250e3, 300e3); PERIOD = 1/(F[1]-F[0])
MAIN = (F >= 1e5-1) & (F <= 3e5+1); WIDE = (F >= 60e3-1) & (F <= 420e3+1); STRENGTH, TIMING = 5e-3, 1e-2


def dump(name, o): g.RES.mkdir(parents=True, exist_ok=True); (g.RES/name).write_text(json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)), encoding='utf-8')


def taper(n, dt, T=10e-6):
    t = (np.arange(n)+1)*dt; e = n*dt; return np.where(t > e-T, np.cos(.5*np.pi*np.clip((t-(e-T))/T, 0, 1))**2, 1.)


# ------------------------------------------------------------------------------------------------------------ modes on rings
class Rings:
    """Averages over the 8 mirror images of a node about the PZT centre and over both faces: only the angular orders 0, 4, 8, ... are left.
    S0 (and SH0): radial motion, mean of both faces. A0: vertical motion, mean of both faces."""

    def __init__(self, points, centre, T=.003175):
        d = points[:, :2]-np.asarray(centre); rho = np.hypot(*d.T); key = np.sort(np.rint(np.abs(d)*1e8).astype(np.int64), axis=1); u, self.inv = np.unique(key, axis=0, return_inverse=True); self.inv = self.inv.ravel(); self.n = len(u)
        cnt = np.bincount(self.inv); top = np.bincount(self.inv, points[:, 2] > T/2)
        self.ok = (2*top == cnt) & np.isin(cnt, (8, 16)); self.cnt = cnt; self.cs = d/rho[:, None]; self.rho = (np.bincount(self.inv, rho)/cnt)[self.ok]; self.th = np.arctan2(u[:, 0], u[:, 1])[self.ok]
        if self.ok.mean() < .95: raise ValueError('ring nodes are not symmetric about the PZT')

    def __call__(self, X):
        """X (nf, 3, nodes) -> S0 radial, A0 vertical, each (nf, orbits)."""
        ur = X[:, 0]*self.cs[:, 0]+X[:, 1]*self.cs[:, 1]; av = lambda y: np.stack([np.bincount(self.inv, v.real, self.n)+1j*np.bincount(self.inv, v.imag, self.n) for v in y])[:, self.ok]/self.cnt[self.ok]; return av(ur), av(X[:, 2])

    def amplitudes(self, S, A):
        """Order-0 amplitudes (nf, 2, 2): [mode][outgoing Hankel, regular Bessel], and the relative misfit (nf, 2)."""
        a = np.zeros((len(F), 2, 2), complex); mis = np.zeros((len(F), 2)); r, c = self.rho, lambda n: np.cos(n*self.th)
        for q in range(len(F)):
            ks, ka, kt = K[q]; N = lambda k: range(4, int(k*r.max())+4, 4)
            for m, (y, B) in enumerate(((S[q], [hankel2(1, ks*r), jv(1, ks*r)]+[jvp(n, ks*r)*c(n) for n in N(ks)]+[jv(n, kt*r)/(kt*r)*n*c(n) for n in N(kt)]), (A[q], [hankel2(0, ka*r), jv(0, ka*r)]+[jv(n, ka*r)*c(n) for n in N(ka)]))):
                B = np.stack(B, 1); x = np.linalg.lstsq(B, y, rcond=1e-10)[0]; a[q, m] = x[:2]; mis[q, m] = np.linalg.norm(B@x-y)/np.linalg.norm(y)
        return a, mis


class Run:
    def __init__(self, name, folder=None):
        d = (folder or g.OUT)/name; z = np.load(d/'records.npz'); self.meta = json.loads(str(z['meta'])); self.volt = z['volt']; self.dt = float(z['dt']); self.ids = self.meta['ids']; self.tx = self.meta['transmitter']; self.dir = d; self.w = taper(len(self.volt), self.dt)

    def V(self, r): return rs.dft(self.volt[:, self.ids.index(r)]*self.w, F, self.dt)

    def charge(self):
        """Charge on the transmitter per volt, as a spectrum: the effective capacitance of the glued PZT."""
        i = self.ids.index(self.tx); return rs.dft(charge_response(self.volt[:, i], self.meta['capacitance_f'][i])*self.w, F, self.dt, 0)

    def field(self, r):
        """(Rings, S0, A0) around PZT r."""
        from traxis import dsm_maps as dm
        n = np.load(self.dir/'nodes.npz'); i = n[f'group_{r}']; m = self.meta['map']; N = len(n['points']); y = np.load(self.dir/'map.npy', mmap_mode='r'); t = (np.arange(len(y))+1)*m['decimation']*m['dt_s']; e = len(self.volt)*self.dt
        w = np.where(t > e-1e-5, np.cos(.5*np.pi*np.clip((t-(e-1e-5))/1e-5, 0, 1))**2, 1.); X = dm.spectrum(np.concatenate([y[:, i+c*N] for c in range(3)], 1)*w[:, None], m, F).reshape(len(F), 3, len(i)); p = n['points'][i]; c = {'A': None, 'B': None}
        R = Rings(p, centre(p)); return R, *R(X)


def centre(p): return (p[:, :2].min(0)+p[:, :2].max(0))/2


def ratio(a, b): return np.sum(np.conj(b)*a, 1)/np.sum(np.abs(b)**2, 1)


def sending(name, ref):
    """(2, nf): field / field(ref), least squares over all rings; and the spread between rings."""
    R, S, A = Run(name).field('A'); _, S0, A0 = Run(ref).field('A'); return np.stack([ratio(S, S0), ratio(A, A0)])


def differ(x, y): return np.abs(np.abs(x/y)-1), np.abs(np.angle(x/y))/(2*np.pi)


def verdict(x, y, band):
    """x, y (2, nf). Worst strength and timing difference per mode in the band."""
    a, p = differ(x, y); o = {m: dict(strength=float(a[i][band].max()), at_kHz=float(F[band][a[i][band].argmax()]/1e3), periods=float(p[i][band].max())) for i, m in enumerate(MODES)}; o['passed'] = bool(all(v['strength'] <= STRENGTH and v['periods'] <= TIMING for v in o.values())); return o


# ------------------------------------------------------------------------------------------------------------ power of the modes, for the receiving strength
def mode_power(E=68.9e9, nu=.33, rho=2700., d=.003175):
    """(nf, 2): time-mean power per metre of front of a straight wave with unit surface motion (S0 along, A0 across the plate)."""
    cl, ct = np.sqrt(E*(1-nu)/rho/(1+nu)/(1-2*nu)), np.sqrt(E/2/(1+nu)/rho); h = d/2; z = np.linspace(-h, h, 401); P = np.zeros((len(F), 2))
    for m in (0, 1):
        k = K[:, m]; vg = np.gradient(W, k)
        for q in range(len(F)):
            p, s = np.sqrt((W[q]/cl)**2-k[q]**2+0j), np.sqrt((W[q]/ct)**2-k[q]**2+0j); j = 1j*k[q]
            if m == 0: B = 2*j*p*np.sin(p*h)/((k[q]**2-s**2)*np.sin(s*h)); f = lambda z: (j*np.cos(p*z)+s*B*np.cos(s*z), -p*np.sin(p*z)-j*B*np.sin(s*z))
            else: B = -2*j*p*np.cos(p*h)/((k[q]**2-s**2)*np.cos(s*h)); f = lambda z: (j*np.sin(p*z)-s*B*np.sin(s*z), p*np.cos(p*z)-j*B*np.cos(s*z))
            u = f(z); P[q, m] = .5*rho*W[q]**2*vg[q]*np.trapezoid(abs(u[0])**2+abs(u[1])**2, z)/abs(f(h)[m])**2
    return P


# ------------------------------------------------------------------------------------------------------------ table and interpolation
class Table:
    """send, receive (thickness in um) -> (2, nf) relative to 30 um; single(...) -> (nf,) for M1."""

    def __init__(self, path=None):
        own = g.OUT/'table.npz'; z = np.load(path or (own if own.exists() else 'dataset510/glue/table.npz')); self.t = z['um'].astype(float); self.s, self.C, self.b, self.P = z['send'], z['charge'], z['b30'], z['power']; self.R30 = z['receive30']; assert np.array_equal(z['frequency_hz'], F)
        lc = lambda x: np.log(np.abs(x))+1j*np.unwrap(np.angle(x), axis=0); self.ls = self._spline(lc(self.s/self.s[self.t == 30])); self.lc = self._spline(lc(self.C/self.C[self.t == 30])); w = np.abs(self.b)**2*self.P.T/K[:, :2].T**1.5; self.w = w/w.sum(0)

    def _spline(self, y):
        from scipy.interpolate import CubicSpline
        return CubicSpline(self.t, y, axis=0)

    def _check(self, um):
        if not self.t[0] <= um <= self.t[-1]: raise ValueError(f'{um} um is outside the table ({self.t[0]:g}-{self.t[-1]:g} um)')

    def send(self, um): self._check(um); return np.exp(self.ls(um))

    def receive(self, um): return self.send(um)/np.exp(self.lc(um))

    def single(self, um, what): return (self.w*getattr(self, what)(um)).sum(0)


def table(ums=g.TABLE):
    from scipy.special import hankel2 as _
    z = Run('t30'); R, S, A = z.field('A'); a, mis = R.amplitudes(S, A); b = a[:, :, 0].T; P = mode_power(); C = {t: Run(f't{t}').charge() for t in ums}
    s = np.stack([sending(f't{t}', 't30') for t in ums]); rec = 8*P.T/(K[:, :2].T*W)*b/C[30]
    np.savez(g.OUT/'table.npz', um=np.array(ums), frequency_hz=F, send=s, charge=np.stack([C[t] for t in ums]), b30=b, power=P, receive30=rec, reflected30=a[:, :, 1].T, misfit30=mis.T); T = Table(); i = [int(np.argmin(abs(F-x))) for x in BURSTS]
    out = dict(thickness_um=list(ums), misfit_30um_worst_100_300=mis[MAIN].max(0), sha256=hashlib.sha256((g.OUT/'table.npz').read_bytes()).hexdigest(), weight_S0_in_M1=dict(zip(('100', '150', '200', '250', '300'), T.w[0, i])))
    for w in ('send', 'receive'): out[w] = {f'{t} um': {m: {f'{F[q]/1e3:.0f} kHz': [round(100*(abs(getattr(T, w)(t)[k, q])-1), 2), round(np.angle(getattr(T, w)(t)[k, q])/2/np.pi, 4)] for q in i} for k, m in enumerate(MODES)} for t in ums}
    dump('table.json', dict(out, meaning='[strength change in %, timing in periods (positive = earlier)] relative to 30 um')); print(json.dumps(out, indent=0, default=lambda x: np.asarray(x).tolist())); return T


def checks():
    a, b = Run('plain30'), Run('t30'); out = dict(identity_1a=dict(matrices=a.meta['pzt_bodies'] == b.meta['pzt_bodies'], voltages=bool(np.array_equal(a.volt, b.volt)), rings=bool(np.array_equal(np.load(a.dir/'map.npy'), np.load(b.dir/'map.npy')))))
    out['stable_step_ns'] = {f'{t} um': min(Run(f't{t}').meta['stable'].values())*1e9 for t in (10, 60)}; out['step_in_use_ns'] = Run('t10').dt*1e9
    out['half_step_1c'] = verdict(sending('half10', 'half30'), sending('t10', 't30'), MAIN); out['finer_mesh_1d'] = {f'{t} um': verdict(sending(f'fine{t}', 'fine30'), sending(f't{t}', 't30'), MAIN) for t in (10, 60)}; out['larger_plate_2a'] = verdict(sending('big60', 'big30'), sending('t60', 't30'), MAIN)
    c = lambda x, r: (Run(x).charge()/Run(r).charge())[None].repeat(2, 0); out['charge'] = dict(half_step=verdict(c('half10', 'half30'), c('t10', 't30'), MAIN)['S0'], finer_10=verdict(c('fine10', 'fine30'), c('t10', 't30'), MAIN)['S0'], finer_60=verdict(c('fine60', 'fine30'), c('t60', 't30'), MAIN)['S0'], larger=verdict(c('big60', 'big30'), c('t60', 't30'), MAIN)['S0'])
    dump('checks.json', out); print(json.dumps(out, indent=1)); return out


def interpolate(tests=g.TEST):
    T = Table(); out = {}
    for t in tests:
        s = sending(f't{t}', 't30'); r = s/(Run(f't{t}').charge()/Run('t30').charge())[None]; out[f'{t} um'] = {w: dict(judged_60_420=verdict(getattr(T, w)(t), x, WIDE), only_100_300=verdict(getattr(T, w)(t), x, MAIN)) for w, x in (('send', s), ('receive', r))}
    out['passed'] = bool(all(x['judged_60_420']['passed'] for v in out.values() for x in v.values())); dump('interpolation.json', dict(table_um=T.t, **out)); print(json.dumps(out, indent=1)); return out


# ------------------------------------------------------------------------------------------------------------ bursts
def burst_filters(dt): e = np.zeros(97575); e[0] = 1.; k = c5.direct_b(e, dt, BURSTS); return np.stack([rs.dft(k[fc], F, dt, 0) for fc in BURSTS])


def compare(y, s, t, end):
    """Rows of (envelope, phase) for y, s (bursts, times)."""
    from traxis.mesh_pass_metrics import windowed_errors
    o = [windowed_errors(t, a, b, end, fc) for a, b, fc in zip(y, s, BURSTS)]; return [(float(x['envelope_relative']), float(x['phase_periods'])) for x in o]


def pair():
    T = Table(); dt = Run('pair30').dt; S = burst_filters(dt); t = np.arange(1, 1100)*2.5e-7; t = t[t <= 1.5e-4]; sc = 2*dt/PERIOD; syn = lambda H: rs.rebuild(H[None], S, F, t, sc)[0]; out = {}
    p, q = Run('pair10'), Run('swap10'); x, y = p.V('B')*q.charge(), q.V('A')*p.charge(); a, b = syn(x), syn(y); out['reciprocity_2b'] = dict(zip(map(str, BURSTS), (np.linalg.norm(a-b, axis=1)/np.linalg.norm(b, axis=1)).tolist())); out['reciprocity_passed'] = max(out['reciprocity_2b'].values()) <= 5e-3
    z = Run('pair30'); V = z.V('B'); R, s, a = z.field('B'); am, mis = R.amplitudes(s, a); inc = am[:, :, 1].T; X = T.R30*inc; best = min(((np.linalg.norm(((u*X[0]+v*X[1])-V)[MAIN])/np.linalg.norm(V[MAIN]), u, v) for u in (1, -1, 1j, -1j) for v in (1, -1, 1j, -1j)), key=lambda q: q[0])
    X = X*np.array(best[1:])[:, None]; out['split_at_B'] = dict(sum_against_voltage_100_300=float(best[0]), constants=[str(v) for v in best[1:]], ring_misfit=mis[MAIN].max(0), share_S0=dict(zip(map(str, BURSTS), (np.linalg.norm(syn(X[0]), axis=1)/np.linalg.norm(syn(V), axis=1)).tolist())), burst_misfit=dict(zip(map(str, BURSTS), (np.linalg.norm(syn(X.sum(0)-V), axis=1)/np.linalg.norm(syn(V), axis=1)).tolist())))
    for um in (10, 60):
        true = syn(Run(f'pair{um}').V('B')); r = T.receive(um); M = dict(no_correction=syn(V), one_factor=syn(V*T.single(um, 'receive')), S0_A0=syn(V+((r-1)*X).sum(0))); out[f'receiving_{um}_um'] = {k: dict(zip(map(str, BURSTS), compare(y, true, t, 1.4e-4))) for k, y in M.items()}
    out['receiving_passed'] = bool(all(e <= 1e-2 and p <= 1e-2 for um in (10, 60) for e, p in out[f'receiving_{um}_um']['S0_A0'].values())); dump('pair.json', out); print(json.dumps(out, indent=1, default=lambda x: np.asarray(x).tolist())); return out


if __name__ == '__main__': dict(checks=checks, table=table, interpolate=interpolate, pair=pair)[sys.argv[1]]()
