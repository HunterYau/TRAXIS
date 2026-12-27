"""Own glue thickness (10-60 um) under every PZT, on the GPU. Method M2 of examples/dsm_glue_tool.py (branch research/glue-table, docs/dsm-glue-protocol.md): S0 and A0 are corrected separately.

All plates were simulated with 30 um everywhere. A table gives, per thickness and frequency, how much stronger and later S0 and A0 are sent and received. The parts file of a plate says how much of its
signal left as S0 or A0 and arrived as S0 or A0. So every plate can be shown with new thicknesses each time, without a new simulation.

Everything happens on the simulator's 807 frequencies. They are 1/1800 us apart and the AI's samples 0.2 us, so one inverse FFT of 9000 samples gives the bursts exactly at the AI's times.

glue_tables/ holds copies of dataset510/glue/table.npz and split_30um.npz of that branch."""
import json
from pathlib import Path

import numpy as np
import torch

from . import positions
from .core import DT, FREQ, HERE, KHZ, OPT, RX, TX, read_json, save_json, seed_of

TABLES = HERE/'glue_tables'; NF = 807; ALL = [f'P{i}' for i in range(1, 9)]; PAIRS = positions.PAIRS; PAIR = np.array([PAIRS.index((int(a), int(b))) for a, b in zip(TX, RX)]); FILE = 'glue_fixed.json'; SUM_ERROR = 2e-5


def on(settings): return bool(settings.get('glue', {}).get('on', False))


class Table:
    """send, receive (thickness in um, any shape) -> [..., 2 (S0, A0), 807] complex, relative to 30 um. The same cubic splines through the logarithm as in the tool, evaluated on the GPU."""

    def __init__(self, device='cuda', path=None):
        from scipy.interpolate import CubicSpline
        z = np.load(path or TABLES/'table.npz'); um = z['um'].astype(float); i = um.tolist().index(30); log = lambda x: np.log(np.abs(x))+1j*np.unwrap(np.angle(x), axis=0); self.range = float(um[0]), float(um[-1]); self.frequency = z['frequency_hz']; self.d = device
        s, c = (CubicSpline(um, log(z[k]/z[k][i]), axis=0) for k in ('send', 'charge')); put = lambda p: torch.tensor(p.astype(np.complex64), device=device); self.knots = torch.tensor(um, dtype=torch.float32, device=device); self.s = put(s.c); self.r = put(s.c-c.c[:, :, None])

    def _at(self, c, um):
        um = torch.as_tensor(um, dtype=torch.float32, device=self.d)
        if bool(((um < self.range[0]) | (um > self.range[1])).any()): raise ValueError(f'glue must be {self.range[0]:g}-{self.range[1]:g} um thick')
        i = torch.bucketize(um, self.knots, right=True).sub(1).clamp(0, len(self.knots)-2); x = (um-self.knots[i])[..., None, None]; a, b, e, f = c[:, i]; return torch.exp(((a*x+b)*x+e)*x+f)

    def send(self, um): return self._at(self.s, um)

    def receive(self, um): return self._at(self.r, um)

    def usual_differences(self, low, high):
        """Standard deviations of the difference between two PZTs with random thicknesses: strength of sending and receiving (natural logarithm), what is left of it per frequency, delay (us), delay per frequency."""
        u = torch.linspace(low, high, 101, device=self.d); q = [int(np.argmin(abs(self.frequency-k*1e3))) for k in KHZ]; w = 2e-6*np.pi*torch.tensor(KHZ, device=self.d)*1e3; v = torch.stack([getattr(self, k)(u)[..., q].log().mean(1) for k in ('send', 'receive')]); g, t = v.real, -v.imag/w; sd = lambda x: float((2*x.var(-1, unbiased=False)).mean().sqrt())
        one, both = g.mean(2), t.mean((0, 2)); return dict(send=sd(one[0]), receive=sd(one[1]), by_frequency=sd((g-one[..., None]).transpose(1, 2)), delay_us=sd(both), delay_by_frequency_us=sd((t-both[None, :, None]).transpose(1, 2)))


# ---------------------------------------------------------------- files
def read_healthy(path):
    """healthy_response.npz of the simulator -> what the glue method needs from it."""
    with np.load(path, allow_pickle=False) as z:
        if z['transmitter'].tolist() != [ALL[a] for a, _ in PAIRS] or z['receiver'].tolist() != [ALL[b] for _, b in PAIRS]: raise ValueError(f'{path}: other pairs')
        f = z['frequency_hz']; q = [int(np.flatnonzero(np.isclose(z['burst_hz'], k*1e3))[0]) for k in KHZ]; return dict(response=z['response'].astype(np.complex64), burst=z['burst_filter'][q].astype(np.complex64), window=z['band_window'].astype(np.float32), scale=float(z['scale']), frequency_hz=f)


def read_parts(path, plate_sha, response, direct, drive):
    """Parts file of one plate -> [312, 807]: 256 parts (sender, S0 or A0 sent, receiver, S0 or A0 received), then the 56 responses. Stops if the parts belong to another plate or don't add up."""
    with np.load(path, allow_pickle=False) as z: P, sha = z['parts'], str(z['plate_sha256'])
    if sha != plate_sha: raise ValueError('the glue parts belong to another plate file')
    if P.shape != (8, 2, 8, 2, NF) or not np.isfinite(P).all(): raise ValueError('the glue parts are incomplete')
    whole = P.sum((1, 3), dtype=complex); a = np.stack([whole[a, b] for a, b in PAIRS]); n = lambda x: np.linalg.norm(x, axis=-1); e = max((n(a-direct)/n(direct)).max(), (n(whole[range(8), range(8)]-drive)/n(drive)).max())
    if not e <= SUM_ERROR: raise ValueError(f'the glue parts don\'t add up to the plate: {e:.1e}')
    return np.concatenate([P.reshape(256, NF), response]).astype(np.complex64)


# ---------------------------------------------------------------- thicknesses that never change
def choose_fixed(folder, plates, settings):
    """Validation and test plates, and the healthy scans for false alarms, get their glue thicknesses and PZT position errors once. They are saved with the dataset; later calls only add what is missing.
    tested: the plate with the holes; healthy: the other plate its healthy scan comes from. ..._mm: x and y error of P1-P8, true minus planned, from a seed of their own."""
    f = Path(folder)/FILE; old = read_json(f) if f.exists() else {}; lo, hi = settings['glue']['um']; mm = settings['position_errors']['exact_mm']; put = lambda all_, name, *who: all_.__setitem__(name, dict(move(*who), **(all_.get(name) or draw(*who)))); move = lambda *name: dict(zip(('tested_mm', 'healthy_mm'), np.random.default_rng(seed_of('fixed position errors', *name)).uniform(-mm, mm, (2, 8, 2)).round(5).tolist()))
    if old.get('position_mm', mm) != mm: raise SystemExit(f"{f}: the position errors were chosen with {old['position_mm']} mm, the settings say {mm} mm. They never change after the first split")
    draw = lambda *name: dict(zip(('tested', 'healthy'), np.random.default_rng(seed_of('fixed glue', *name)).uniform(lo, hi, (2, 8)).round(2).tolist()))
    out = dict(what='glue thickness (um) and position error (mm) of P1-P8, chosen once and never changed', um=[lo, hi], position_mm=mm, plates=dict(old.get('plates', {})), healthy_scans=dict(old.get('healthy_scans', {})))
    for p in plates:
        if p.get('split') in ('validation', 'test'): put(out['plates'], p['id'], 'plate', p['id'])
    for which in ('checking', 'final_test'):
        for k in range(settings['healthy_scans'][which]): put(out['healthy_scans'], f'{which} {k}', 'healthy scan', which, k)
    if out != old: save_json(f, out)
    return out


def read_fixed(folder): f = Path(folder)/FILE; return read_json(f) if f.exists() else dict(plates={}, healthy_scans={})


# ---------------------------------------------------------------- on the GPU
class Glue:
    """Signals of plates with any glue. healthy: list of read_healthy(), one for every healthy simulation in use; slots: number of plates on the GPU."""

    def __init__(self, healthy, slots, samples, unit, device='cuda'):
        a = healthy[0]; f = a['frequency_hz']; step = f[1]-f[0]; period = 1/(step*DT); self.n = round(period); first = f/step
        if len(f) != NF or abs(period-self.n) > 1e-6 or abs(first-np.round(first)).max() > 1e-6 or any(not np.allclose(h['frequency_hz'], f) for h in healthy): raise ValueError('the simulator\'s frequencies don\'t fit the 0.2 us samples')
        self.T = Table(device); self.d = device; self.samples = samples; self.moves = None          # positions.Exact, made when it is needed
        if not np.allclose(self.T.frequency, f): raise ValueError('the glue table has other frequencies')
        put = lambda v: torch.tensor(v, device=device); self.bins = put(np.round(first).astype(int)); self.H = put(np.stack([h['response'] for h in healthy])); self.X = put(np.load(TABLES/'split_30um.npz')['parts'].astype(np.complex64)); self.window = put(a['window']); self.pair, self.tx, self.rx, self.freq = (put(np.asarray(v, int)) for v in (PAIR, TX, RX, FREQ)); self.S = put(a['burst'])*(a['scale']*self.n/2)/unit.to(device)[:, None]; self.G = torch.zeros(slots, 312, NF, dtype=torch.complex64, device=device)

    def put(self, slot, parts): self.G[slot] = torch.from_numpy(parts).to(self.d)

    def bursts(self, response, option):
        """[R, 807] -> [R, samples], in the dataset's strength units."""
        z = torch.zeros(len(option), self.n//2+1, dtype=torch.complex64, device=self.d); z[:, self.bins] = response*self.S[self.freq[option]]; return torch.fft.irfft(z, self.n)[:, :self.samples]

    def healthy_response(self, key, own, option, um, moved=None):
        """Healthy responses as simulated (30 um, PZTs at their places) with the thicknesses um [B, 8] of scan own [R], and with the PZTs moved [B, 8, 2] mm as well (only with the exact method, positions.py)."""
        i, a, b = self.pair[option], self.tx[option], self.rx[option]; H = self.H[key, i]; both = self.T.send(um)[own, a]*self.T.receive(um)[own, b]; new = H+((both-1)*self.X[i]).sum(1)
        if moved is None: return H, new, new
        self.moves = self.moves or positions.Exact(self.d); return H, new, H+((both-1)*self.moves.X[i]+both*self.moves.healthy(self, key, i, moved[own, a], moved[own, b])).sum(1)          # S0 and A0 parts from the position tool's own table, as the tool does; they differ a little (0.3-0.5% of the signal with glue) from those of the glue tool

    def defect_response(self, slot, own, option, um, H, new):
        """Defect part with the thicknesses um. slot [R]: plate; H, new: the first two of healthy_response, so the signal of the holes stays at the planned PZT positions. The parts are taken out as simulated and put back with the new glue; the second part is the pull of the defect on
        the driven PZT itself."""
        i, a, b = self.pair[option], self.tx[option], self.rx[option]; part = lambda q: torch.stack([torch.stack([self.G[slot, (2*a+m)*16+2*q+n] for n in (0, 1)], 1) for m in (0, 1)], 1); P, back = part(b), part(a); before = P.sum((1, 2))-back.sum((1, 2))*H
        s, r = self.T.send(um)[own, a][:, :, None], self.T.receive(um); return self.G[slot, 256+i]+self.window*((s*r[own, b][:, None]*P).sum((1, 2))-(s*r[own, a][:, None]*back).sum((1, 2))*new-before)

    @torch.no_grad()
    def signals(self, slot, key, own, option, tested, healthy, moved=(None, None)):
        """slot [R] plate (None: a healthy plate), key [R] healthy simulation, own [R] scan, tested and healthy [B, 8] um. -> healthy part and defect part of the tested plate, and the healthy scan of the other plate"""
        H, new, there = self.healthy_response(key, own, option, tested, moved[0]); D = None if slot is None else self.bursts(self.defect_response(slot, own, option, tested, H, new), option); mine = self.bursts(there, option)
        return mine, torch.zeros_like(mine) if D is None else D, mine if healthy is tested and moved[0] is moved[1] else self.bursts(self.healthy_response(key, own, option, healthy, moved[1])[2], option)
