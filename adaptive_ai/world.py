"""PRACTICE WORLD: simple made-up signals. NOT realistic and not a model of measured or simulated TRAXIS data.

One measurement gives 6 numbers: the loss of the direct wave, and the scattered strength in 5 arrival-time windows. A
defect away from the straight line still scatters into the later windows. Bigger/deeper defects scatter more; small ones
need high frequencies; high frequencies are noisier and fade faster. Each plate has its own sensor gains, signal strength
and noise level, which the reconstructor does not know.

The reconstructor weighs a FIXED list of possible layouts (0, 1, 2 or 3 defects). The list comes from its own seed, never
from the plates, and is the same for every method. Layouts are stored as up to three numbers pointing to single-defect
"atoms"; full-size maps of layouts are never stored.
"""
from dataclasses import dataclass, field
import math

import numpy as np
import warnings

import torch

warnings.filterwarnings("ignore", message=".*[Ss]parse.*"); torch.sparse.check_sparse_tensor_invariants.disable()

from .setup import build_options, grid_mm, seed_of, und_table

GATES_MM = (15., 60., 130., 220., 330.)
GATE_WIDTH_MM = (18., 28., 40., 50., 60.)
CHANNELS = 6


def response(cfg, defects, opt, speed=1., strength=1.):
    """Noise-free signals of single defects. defects [n, 4] = x, y, diameter, depth (mm) -> [140, n, 6]. Several defects add up."""
    d = torch.as_tensor(defects, dtype=torch.float32); dev = d.device; w = cfg['world']; a, b, f = und_table(opt)
    s = torch.as_tensor(opt.sensors, dtype=torch.float32, device=dev)
    lam = torch.tensor(w['wavelength_mm'], device=dev)[f][:, None]; fade = torch.tensor(w['attenuation_mm'], dtype=torch.float32, device=dev)[f][:, None]
    F = torch.as_tensor(opt.khz[f]/200., dtype=torch.float32, device=dev)[:, None]
    r = torch.cdist(s, d[:, :2]); r1, r2 = r[a], r[b]; e = (r1+r2-(s[a]-s[b]).norm(dim=1)[:, None]).clamp_min(0)*speed
    dia, dep = d[None, :, 2], d[None, :, 3]
    deep = torch.tanh(dep*(.4+.5*F)); q = dia/(1.6*lam); size = q*q/(1+q*q)
    amp = strength*deep*size*torch.exp(-(r1+r2)/fade)*100/torch.sqrt((r1+40)*(r2+40))
    g = torch.tensor(GATES_MM, device=dev); gw = torch.tensor(GATE_WIDTH_MM, device=dev)*F[..., None]**-.3
    scatter = amp[..., None]*torch.exp(-.5*((e[..., None]-g)/gw)**2)
    direct = -1.2*strength*deep*(1-torch.exp(-dia/(2*lam)))*torch.exp(-e/(6+8/F))
    return torch.cat([direct[..., None], scatter], -1)


def coverage(defects, size, device='cpu', plate=500.):
    """Share of each map cell covered by each disc: [n, size, size]. Only for a handful of discs."""
    d = torch.as_tensor(defects if torch.is_tensor(defects) else np.asarray(defects), dtype=torch.float32, device=device).reshape(-1, 4); xy = torch.as_tensor(grid_mm(size, plate), dtype=torch.float32, device=device)
    dist = (xy[None]-d[:, None, None, :2]).norm(dim=-1); cell = plate/size
    return (.5+(d[:, 2, None, None]/2-dist)/cell).clamp(0, 1)


def allowed(cfg, d):
    c = cfg['defects']; r = d[:, 2]/2; plate = cfg['setup']['plate_mm'][0]; s = np.asarray(cfg['setup']['sensors_mm'], float)
    inside = (d[:, :2] >= (r+c['edge_mm'])[:, None]).all(1) & (d[:, :2] <= (plate-r-c['edge_mm'])[:, None]).all(1)
    gap = np.linalg.norm(d[:, None, :2]-s[None], axis=-1).min(1)
    return inside & (gap >= r+cfg['setup']['sensor_diameter_mm']/2+c['sensor_gap_mm'])


def draw_defects(cfg, rng, n):
    c = cfg['defects']; out = np.zeros((0, 4))
    while len(out) < n:
        d = np.column_stack([rng.uniform(0, cfg['setup']['plate_mm'][0], (2*n+16, 2)), rng.uniform(*c['diameter_mm'], 2*n+16), rng.uniform(*c['depth_mm'], 2*n+16)])
        out = np.concatenate([out, d[allowed(cfg, d)]])
    return out[:n]


def touching(a, b, gap): return np.linalg.norm(a[..., :2]-b[..., :2], axis=-1) < (a[..., 2]+b[..., 2])/2+gap


@dataclass
class Plate:
    """The hidden truth of one practice plate, plus how its signals differ from the reconstructor's assumptions."""
    id: str
    split: str
    defects: np.ndarray
    strength: float
    noise: float
    speed: float
    gain_tx: np.ndarray
    gain_rx: np.ndarray
    clean: np.ndarray = field(repr=False, default=None)        # [280, 6]


def make_plate(cfg, opt, split, index, n_defects, mismatch=False):
    pid = f'{split}-{index:04d}'; rng = np.random.default_rng(seed_of(cfg['splits']['seed'], 'plate', pid)); w = cfg['world']
    while True:
        d = draw_defects(cfg, rng, n_defects) if n_defects else np.zeros((0, 4))
        if not any(touching(d[i], d[j], cfg['defects']['gap_mm']) for i in range(len(d)) for j in range(i)): break
    n = len(opt.sensors); strength, noise, speed = rng.uniform(*w['strength_range']), rng.uniform(*w['noise_range']), 1.
    if mismatch: m = w['mismatch']; strength *= m['strength']; noise *= m['noise']; speed = m['speed']
    p = Plate(pid, split, d, strength, noise, speed, 1+w['sensor_gain_sd']*rng.standard_normal(n), 1+w['sensor_gain_sd']*rng.standard_normal(n))
    clean = response(cfg, d, opt, speed, strength).sum(1).numpy() if len(d) else np.zeros((opt.und.max()+1, CHANNELS), np.float32)
    p.clean = clean[opt.und]*(p.gain_tx[opt.tx]*p.gain_rx[opt.rx])[:, None]
    return p


def make_split(cfg, opt, split):
    c = cfg['splits'][split]; counts = [0]*c['healthy']+[1]*c['one']+[2]*c['two']+[3]*c['three']
    return [make_plate(cfg, opt, split, i, k, mismatch=split == 'mismatch_test') for i, k in enumerate(counts)]


def recordings(cfg, opt, plate, draw):
    """The recording of every option for one plate and one named noise draw: always the same numbers for the same three."""
    rng = np.random.default_rng(seed_of(cfg['splits']['seed'], 'noise', plate.id, draw)); sd = np.asarray(cfg['world']['noise'])[opt.freq]*plate.noise
    return (plate.clean+sd[:, None]*rng.standard_normal((opt.n, CHANNELS))).astype(np.float32)


def option_recordings(cfg, opt, plate, draws, tag):
    """Offline label maker only: possible new recordings [draws, 280, 6]. One noise vector per draw, the same for every option."""
    out = []; sd = np.asarray(cfg['world']['noise'])[opt.freq]*plate.noise
    for k in range(draws):
        e = np.random.default_rng(seed_of(cfg['splits']['seed'], 'label-noise', plate.id, tag, k)).standard_normal(CHANNELS); out.append(plate.clean+sd[:, None]*e)
    return np.stack(out).astype(np.float32)


class Bank:
    """The fixed list of possible layouts, their signals and compact map parts."""

    def __init__(self, cfg, device='cpu', opt=None, extra=()):
        """extra: DIAGNOSIS ONLY (targets.py): true layouts added to the list. Never used when methods are compared."""
        self.cfg = cfg; self.device = device; self.opt = opt or build_options(cfg); b = cfg['bank']; size = cfg['map_size']; self.size = size
        rng = np.random.default_rng(b['seed']); n = b['atoms']; atoms = draw_defects(cfg, rng, n); n0 = n; n += sum(len(e) for e in extra)
        idx = [np.full((1, 3), n), np.column_stack([np.arange(n0), np.full((n0, 2), n)])]; gap = cfg['defects']['gap_mm']
        for want, k in ((b['pairs'], 2), (b['triples'], 3)):
            got = 0
            while got < want:
                t = rng.integers(0, n0, (want-got+1000, k)); ok = np.ones(len(t), bool)
                for i in range(k):
                    for j in range(i): ok &= ~touching(atoms[t[:, i]], atoms[t[:, j]], gap)
                t = t[ok][:want-got]; got += len(t); idx.append(np.column_stack([t, np.full((len(t), 3-k), n)]))
        kinds = np.array([1, n0, b['pairs'], b['triples']]); prior = np.repeat(np.log(np.asarray(b['class_prior'])/kinds), kinds); at = n0
        for e in extra: idx.append(np.array([[*range(at, at+len(e)), *[n]*(3-len(e))]])); prior = np.append(prior, np.log(b['class_prior'][len(e)]/kinds[len(e)])); at += len(e)
        atoms = np.concatenate([atoms, *extra]); idx = np.concatenate(idx).astype(np.int32); self.n = n; self.count = len(idx)
        self.atoms = torch.tensor(np.concatenate([atoms, np.zeros((1, 4))]), dtype=torch.float32, device=device)      # last atom = "no defect"
        self.idx = torch.tensor(idx, device=device); self.log_prior = torch.tensor(prior, dtype=torch.float32, device=device); self.kinds = kinds
        phi = torch.zeros(int(self.opt.und.max())+1, n+1, CHANNELS, dtype=torch.float16, device=device)
        for i in range(0, n, 8192): phi[:, i:i+8192][:, :min(8192, n-i)] = response(cfg, self.atoms[i:min(i+8192, n)], self.opt).half()
        self.phi = phi; self.sd2 = torch.tensor(cfg['world']['noise'], device=device).square()+b['extra_noise']**2
        self.und = torch.tensor(self.opt.und, device=device); self.freq = torch.tensor(self.opt.freq, device=device)
        self._map_parts(size); self._membership()

    def _map_parts(self, size):
        """Sparse cell shares of each atom's disc, from a small window around it."""
        plate = self.cfg['setup']['plate_mm'][0]; cell = plate/size; n = self.n; at = self.atoms[:n]; half = int(math.ceil(self.cfg['defects']['diameter_mm'][1]/2/cell))+1
        off = torch.arange(-half, half+1, device=self.device); rows, cols, vals = [], [], []
        for i in range(0, n, 8192):
            a = at[i:i+8192]; c0 = (a[:, 0]/cell).floor().long(); r0 = (a[:, 1]/cell).floor().long()
            r = (r0[:, None, None]+off[None, :, None]).expand(-1, -1, len(off)); c = (c0[:, None, None]+off[None, None]).expand(-1, len(off), -1)
            dist = torch.sqrt(((c+.5)*cell-a[:, 0, None, None])**2+((r+.5)*cell-a[:, 1, None, None])**2); v = (.5+(a[:, 2, None, None]/2-dist)/cell).clamp(0, 1)
            k = (v > 0) & (r >= 0) & (r < size) & (c >= 0) & (c < size); who = torch.arange(i, i+len(a), device=self.device)[:, None, None].expand_as(r)
            rows.append(who[k]); cols.append((r*size+c)[k]); vals.append(v[k])
        rows, cols, vals = torch.cat(rows), torch.cat(cols), torch.cat(vals); shape = (n+1, size*size)
        self.atom_cells = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, shape).coalesce().to_sparse_csr()
        self.cell_atoms = torch.sparse_coo_tensor(torch.stack([cols, rows]), vals, shape[::-1]).coalesce().to_sparse_csr()
        t = self.cfg['score']['tiles']; k = size//t; tile = (cols//size//k)*t+(cols % size)//k
        area = torch.zeros((n+1)*t*t, device=self.device).index_add_(0, rows*t*t+tile, vals).reshape(n+1, t*t)
        self.atom_tile_loss = area*self.atoms[:, 3:4]           # sum of depth*share per tile

    def _membership(self):
        L = self.count; flat = self.idx.T.reshape(-1).long(); lay = torch.arange(L, device=self.device).repeat(3); k = flat < self.n
        self.members = torch.sparse_coo_tensor(torch.stack([flat[k], lay[k]]), torch.ones(int(k.sum()), device=self.device), (self.n+1, L)).coalesce().to_sparse_csr()

    # ---- weighing layouts
    def start(self, batch): return self.log_prior[None].repeat(batch, 1)

    def update(self, logw, option, y):
        """Add one recording to one scan, in place. logw [L], option number, y [6]."""
        u = self.und[option]; phi = self.phi[u].float(); y = torch.as_tensor(y, device=self.device); idx = self.idx
        r = phi.index_select(0, idx[:, 0]); r += phi.index_select(0, idx[:, 1]); r += phi.index_select(0, idx[:, 2]); r -= y
        logw.sub_(r.square_().sum(1), alpha=float(.5/self.sd2[self.freq[option]])); logw.sub_(logw.max())

    def maps(self, logw):
        """Weighted maps of a batch [B, L] -> dict of [B, S, S]: defect probability, expected depth loss, conditional depth, variance."""
        w = torch.softmax(logw, 1); mass = self.members @ w.T; return self._maps_from_mass(mass)

    def _maps_from_mass(self, mass):
        b = mass.shape[1]; d = self.atoms[:, 3:4]; out = (self.cell_atoms @ torch.cat([mass, mass*d, mass*d*d], 1)).T.reshape(3, b, self.size, self.size)
        p = out[0].clamp(0, 1); loss = out[1]; cond = torch.where(p > 1e-6, loss/p.clamp_min(1e-6), torch.zeros_like(p))
        return {'probability': p, 'loss': loss, 'depth': cond, 'variance': (out[2]-loss.square()).clamp_min(0)}
