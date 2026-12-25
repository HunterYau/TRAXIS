"""Dataset: convert finished simulations, check them, split them by defect layout, and hand them to the GPU.

A dataset is one folder on E:
  dataset.json      signal length, filter, strength unit per frequency, label
  healthy/KEY.npy   healthy signals [280, N], shared by all plates of the same healthy simulation
  change/ID.npy     defect part of every existing recording [n, N], half precision (rounding error below 0.1% of the signal, measured for every plate)
  plates.jsonl      one line per finished plate, so converting can stop and continue
  check.json, split.json
Plates may have 1 to 8 senders. Nothing is filled up: a missing recording is marked as missing. The simulator's files are only read."""
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from .core import DT, FREQ, KHZ, OPT, PARTS, PLATE, RX, T, THICK, TX, WHERE, frozen_file, read_json, save_json, seed_of
from .examples import SYM, truth_maps

LONG = 2100                 # samples kept when the simulation is long enough: 20 us more than the AI uses, so faster waves don't leave a silent end


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def wave_speeds():
    """Group and phase speeds [2, 5] (S0, A0) of the simulated aluminium, m/s."""
    from plate_recordings.core import load_config
    from plate_recordings.speeds import entries
    return from_entry(entries(load_config(), THICK/1000)['wave_speeds'])


def from_entry(w): return {k: [[w['modes'][m][str(q*1000)][f'{k}_m_s'] for q in KHZ] for m in ('S0', 'A0')] for k in ('group', 'phase')}


class Store:
    def __init__(self, folder):
        self.folder = Path(folder); f = self.folder/'dataset.json'; self.info = read_json(f) if f.exists() else None; self.plates = [json.loads(l) for l in (self.folder/'plates.jsonl').read_text().splitlines()] if (self.folder/'plates.jsonl').exists() else []; self.at = {p['id']: i for i, p in enumerate(self.plates)}

    def __len__(self): return len(self.plates)

    # ---------------------------------------------------------------- writing
    def create(self, label, samples, filtered, unit, **facts):
        if self.info: raise ValueError('this dataset exists already')
        self.folder.mkdir(parents=True, exist_ok=True); self.info = dict(label=label, samples=samples, dt_s=DT, filter=filtered, unit_v=[float(v) for v in unit], frequencies_khz=list(KHZ), **facts); save_json(self.folder/'dataset.json', self.info)

    def add_healthy(self, key, volts):
        """volts [280, N]; recordings that don't exist are NaN."""
        f = self.folder/f'healthy/{key}.npy'
        if not f.exists(): f.parent.mkdir(exist_ok=True); np.save(f, (volts/np.array(self.info['unit_v'])[FREQ][:, None]).astype(np.float32))

    def add(self, name, defects, options, change, healthy, speeds, **facts):
        """defects [[x, y, diameter, depth] mm], options [n], change [n, N] volts."""
        n = self.info['samples']; o = np.asarray(options, int); d = np.asarray(defects, float).reshape(-1, 4)
        if name in self.at: raise ValueError(f'{name} is in the dataset already')
        if change.shape != (len(o), n) or not np.isfinite(change).all() or len(set(o.tolist())) != len(o): raise ValueError(f'{name}: signals incomplete or not {n} samples long')
        if ((d[:, :2] < 0) | (d[:, :2] > PLATE)).any() or (d[:, 2] <= 0).any() or (d[:, 3] <= 0).any() or (d[:, 3] >= THICK).any(): raise ValueError(f'{name}: impossible defect')
        x = change/np.array(self.info['unit_v'])[FREQ[o]][:, None]; h = x.astype(np.float16); loss = float(np.sqrt(((h-x)**2).sum()/max((x**2).sum(), 1e-30))) if len(d) else 0.; file = 'change/'+''.join(c if c.isalnum() or c in '-_.' else '_' for c in name)+'.npy'
        if loss > 1e-3: raise ValueError(f'{name}: half precision would change the signals by {loss:.2%}')
        p = self.folder/file; p.parent.mkdir(exist_ok=True)
        with p.open('wb') as f: np.save(f, h)
        row = dict(id=name, defects=d.tolist(), options=o.tolist(), senders=sorted({int(v) for v in TX[o]}), healthy=healthy, speeds=speeds, file=file, sha256=sha(p), rounding=loss, **facts); line = json.dumps(row)
        with (self.folder/'plates.jsonl').open('a') as f: f.write(line+'\n')
        self.at[name] = len(self.plates); self.plates.append(row)

    # ---------------------------------------------------------------- reading
    def change(self, i):
        """[280, N] half precision; missing recordings are 0 and not available."""
        p = self.plates[i]; x = np.load(self.folder/p['file']); out = np.zeros((280, self.info['samples']), np.float16); out[p['options']] = x; return out

    def healthy(self, key): return np.nan_to_num(np.load(self.folder/f'healthy/{key}.npy'))

    def split(self): return read_json(self.folder/'split.json')['parts'] if (self.folder/'split.json').exists() else {}

    def part(self, name, final=False):
        """Numbers of the plates of one part. The final test opens only for the final test itself, after everything is frozen."""
        if name not in PARTS: raise ValueError(f'unknown part {name}')
        if name == 'final_test' and not final: raise PermissionError('the final test plates stay closed until the final test')
        s = self.split(); return [i for i, p in enumerate(self.plates) if s.get(p['id']) == name]


# ---------------------------------------------------------------- converting
def band_filter(dt, n):
    """The simulator's band filter "h5b" (examples/dsm_causal_band5.py): 60-425 kHz untouched, 0 below 25 and above 455 kHz, minimum phase, at most 420 us long."""
    from scipy.fft import fft, ifft, next_fast_len
    N = next_fast_len(8*n); f = np.abs(np.fft.fftfreq(N, dt)); w = np.zeros(N); w[(f >= 60e3) & (f <= 425e3)] = 1; m = (f > 25e3) & (f < 60e3); w[m] = .5*(1-np.cos(np.pi*(f[m]-25e3)/35e3)); m = (f > 425e3) & (f < 455e3); w[m] = .5*(1+np.cos(np.pi*(f[m]-425e3)/30e3))
    c = ifft(np.log(np.maximum(w, 1e-12))).real; half = np.zeros(N); half[0] = 1; half[1:(N+1)//2] = 2
    if N % 2 == 0: half[N//2] = 1
    h = ifft(np.exp(fft(c*half))).real[:n]; lag = np.arange(n)*dt; return h*np.where(lag < 300e-6, 1., np.where(lag > 420e-6, 0., .5*(1+np.cos(np.pi*(lag-300e-6)/120e-6))))


def bursts_of(volt, dt, filtered):
    """Answers [n, 8] to a pulse (value k at (k+1) dt) -> {kHz: signals for the 5-cycle burst on the same times}."""
    from scipy.signal import fftconvolve
    from plate_recordings.core import burst
    n = len(volt); t = np.arange(n)*dt; h = band_filter(dt, n) if filtered else None; out = {}
    for k in KHZ:
        b = burst(t, k*1e3); b = fftconvolve(b, h)[:n] if filtered else b; out[k] = np.stack([fftconvolve(volt[:, j], b)[:n] for j in range(volt.shape[1])], 1)
    return out


def resample(y, times, samples):
    """Signals [n, m] at `times` (first one after 0, where everything is still 0) -> [n, samples] every 0.2 us."""
    from scipy.interpolate import make_interp_spline
    if times[-1] < (samples-1)*DT-1e-12: raise ValueError('the simulation is too short; nothing is filled up')
    return make_interp_spline(np.r_[0., times], np.concatenate([np.zeros((len(y), 1)), y], 1), k=5, axis=1)(np.arange(samples)*DT)


def healthy_from_runs(folders, samples):
    """Healthy signals [280, samples] in volts from finished healthy simulator runs (P1 and P2 are enough: the square plate gives the other senders)."""
    out = np.full((280, samples), np.nan); hashes = {}
    for folder in folders:
        folder = Path(folder); r = read_json(folder/'result.json')
        if not (r.get('completed') and r.get('accepted')): raise ValueError(f'{folder.name}: not finished or not accepted')
        with np.load(folder/'records.npz', allow_pickle=False) as z: volt = z['volt']; dt = float(z['dt']); m = json.loads(str(z['meta']))
        c = m['config']; xy = np.array([c['pzt_id_to_position_m'][k] for k in m['ids']])*1e3
        if m['removed'] or m['ids'] != [f'P{i+1}' for i in range(8)] or not np.allclose(xy, OPT.sensors) or abs(c['plate']['thickness_m']*1e3-THICK) > 1e-9 or 'slot k = V at t = (k+1) dt' not in m['record_convention']: raise ValueError(f'{folder.name}: not a healthy run of this plate and PZT layout')
        tx = m['ids'].index(m['transmitter']); times = (np.arange(len(volt))+1)*dt; hashes[folder.name] = sha(folder/'records.npz')
        for k, y in bursts_of(volt, dt, True).items():
            y = resample(y[53::54].T, times[53::54], samples)
            for j in range(8):
                if j != tx: out[WHERE[tx, j, k]] = y[j]
    for _, _, perm in SYM: g = np.flatnonzero(np.isfinite(out[:, 0])); o = np.asarray(perm)[g]; new = np.isnan(out[o, 0]); out[o[new]] = out[g[new]]
    return out, hashes


def convert_plates(folder, source, healthy, tag, label='PHYSICS-SIMULATED'):
    """The simulator's plate files (one .npz per plate: defect part of all signals) -> dataset. healthy: folders of the healthy P1 and P2 runs. Finished plates are skipped."""
    S = Store(folder); files = sorted(Path(source).glob('*.npz')); done = skipped = 0; t0 = time.time(); problems = []
    if not files: raise SystemExit(f'no .npz files in {source}')
    H, hashes = healthy_from_runs(healthy, LONG); key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    if S.info is None: S.create(label, LONG, 'h5b', np.sqrt(np.nanmean((H[:, :T]**2).reshape(56, 5, T), (0, 2))), source='TRAXIS dataset plates')
    if S.info['filter'] != 'h5b' or S.info['samples'] != LONG: raise SystemExit('this dataset holds signals with another filter or length; use another folder')
    S.add_healthy(key, H); speeds = wave_speeds()
    for f in files:
        name = f'{tag}:{f.stem}'
        if name in S.at:
            if S.plates[S.at[name]]['source_sha256'] != sha(f): problems.append(f'{f.name} changed after it was converted')
            skipped += 1; continue
        try:
            with np.load(f, allow_pickle=False) as z: y, t, a, b, hz, m = z['y'], z['t'], z['transmitter'], z['receiver'], z['burst_hz'], json.loads(str(z['meta']))
            if m['units'] != 'mm' or list(m['plate_mm']) != [PLATE, PLATE, THICK] or 'defect minus healthy voltage' not in m['signal'] or 'h5b' not in m['signal']: raise ValueError('unknown units, plate or signal type')
            q = [int(np.flatnonzero(np.isclose(hz, k*1e3))[0]) for k in KHZ]; o = np.array([WHERE[int(i[1:])-1, int(j[1:])-1, k] for i, j in zip(a, b) for k in KHZ]); x = resample(y[:, q].reshape(-1, y.shape[2]).astype(float), t, LONG)
            S.add(name, [[d['x'], d['y'], d['diameter'], d['depth']] for d in m['defects']], o, x, key, speeds, source_sha256=sha(f), simulator_commit=m['commit'], accuracy=m['accuracy']); done += 1
        except (ValueError, KeyError, IndexError) as e: problems.append(f'{f.name}: {type(e).__name__}: {e}')
    return dict(converted=done, already_there=skipped, problems=problems, plates=len(S), seconds=round(time.time()-t0, 1), other_frequencies='100-300 kHz in steps of 50 are used; 270 and 285 kHz stay in the simulator\'s files')


def convert_manifest(folder, manifest, label='PHYSICS-SIMULATED'):
    """Plates saved by plate_recordings (manifest.json with new and healthy signals) -> dataset."""
    from reconstruction_ai.data import Dataset
    D = Dataset(manifest); S = Store(folder); done = 0; problems = []
    for s in D.samples:
        if s['id'] in S.at: continue
        try:
            if not np.allclose(np.array(s['sensors_xy_m'])*1e3, OPT.sensors) or not np.allclose(np.array(s['plate_m'])*1e3, [PLATE, PLATE, THICK]) or s['n_time'] != T or abs(s['dt_s']-DT) > 1e-15 or s['t0_s'] or s['observable'] != 'voltage_v': raise ValueError('another plate, PZT layout or time grid')
            R = [r for r in s['records'] if r['valid'] and round(r['frequency_hz']/1e3) in KHZ]; o = np.array([WHERE[r['tx'], r['rx'], round(r['frequency_hz']/1e3)] for r in R]); raw, base = (np.stack([np.asarray(D.read(r[k]), float) for r in R]) for k in ('waveform', 'baseline')); H = np.full((280, T), np.nan); H[o] = base; key = hashlib.sha256(base.tobytes()+o.tobytes()).hexdigest()[:12]
            if S.info is None: S.create(label, T, 'none', [np.sqrt(np.mean(base[FREQ[o] == k]**2)) for k in range(5)], source=str(manifest))
            if S.info['filter'] != 'none': raise ValueError('this dataset holds filtered signals')
            S.add_healthy(key, H); S.add(s['id'], [[*np.array(d['center_m'])*1e3, d['diameter_m']*1e3, d['depth_m']*1e3] for d in s['defects']], o, raw-base, key, from_entry(s['wave_speeds'])); done += 1
        except (ValueError, KeyError) as e: problems.append(f"{s['id']}: {e}")
    return dict(converted=done, problems=problems, plates=len(S))


# ---------------------------------------------------------------- checking
def check(folder, settings, fast=False):
    """Looks at every plate. fast: without comparing the checksums. Plates with problems are kept, but never used."""
    from .bad import Check, tell
    torch.set_num_threads(1); S = Store(folder); unit = np.array(S.info['unit_v']); C = Check(settings['bad_readings'], unit, device='cpu'); H = {}; problems, notes, rows = {}, {}, []; t0 = time.time(); far = lambda d: np.hypot(OPT.sensors[:, 0]-d[0], OPT.sensors[:, 1]-d[1])-d[2]/2-3.5
    for i, p in enumerate(S.plates):
        bad, note = [], []; o = np.array(p['options']); f = S.folder/p['file']
        if not f.exists() or (not fast and sha(f) != p['sha256']): problems[p['id']] = ['file missing or changed']; continue
        x = np.load(f).astype(np.float32); d = np.array(p['defects']).reshape(-1, 4); h = H.setdefault(p['healthy'], np.load(S.folder/f"healthy/{p['healthy']}.npy"))[o]
        if x.shape != (len(o), S.info['samples']) or not np.isfinite(x).all(): bad.append('incomplete or invalid signals')
        elif np.isnan(h).any(): bad.append('a recording has no healthy partner')
        else:
            power = np.sqrt((x[:, :T]**2).mean(1)); n = len(p['senders'])*35
            if len(d) and (power == 0).any(): bad.append('a recording without any defect signal')
            if not len(d) and power.any(): bad.append('a healthy plate with a defect signal')
            if len(o) != n: note.append(f'{len(o)} of {n} recordings of its senders')
            if len(d):
                go = np.min([np.maximum(far(q)[TX[o]], 0)+np.maximum(far(q)[RX[o]], 0) for q in d], 0)/1e3/5400.-10e-6; t = np.arange(T)*DT; early = np.sqrt((x[:, :T]**2*(t[None] < go[:, None])).sum(1)/np.maximum((x[:, :T]**2).sum(1), 1e-30))
                # right labels of physics-simulated plates: at most 0.3%, wrong ones up to 80%; the artificial signal maker is not exact here
                if early.max() > (.02 if S.info['label'].startswith('PHYSICS') else .5): bad.append(f'{early.max():.1%} of a defect signal comes before the first possible moment')
                pos = {int(v): k for k, v in enumerate(o)}; both = [(k, pos[r]) for v, k in pos.items() for r in [int(OPT.reverse[v])] if r in pos and v < r]
                if both: a, b = map(list, zip(*both)); e = float(np.median(np.sqrt(((x[a]-x[b])**2).sum(1)/np.maximum((x[a]**2).sum(1), 1e-30)))); rows.append(e); note += [f'forward and backward differ by {e:.0%}'] if e > .1 else []
            u = unit[FREQ[o]][:, None]; T_ = lambda v: torch.tensor(np.asarray(v[:, :T]*u, np.float32)); r = C(T_(h+x), T_(h), torch.tensor(o)); bad += tell(r, o)[:5]
        if bad: problems[p['id']] = bad
        if note: notes[p['id']] = note
    size = lambda k: {str(a): int(b) for a, b in zip(*np.unique([len(p[k]) for p in S.plates], return_counts=True))}; D = np.array([q for p in S.plates for q in p['defects']]).reshape(-1, 4)
    out = dict(plates=len(S), fine=len(S)-len(problems), problems=problems, notes=notes, senders_per_plate=size('senders'), defects_per_plate=size('defects'), diameters_mm=sorted({round(v, 1) for v in D[:, 2]})[:12], depths_mm=sorted({round(v, 2) for v in D[:, 3]})[:12], largest_rounding_error=max((p['rounding'] for p in S.plates), default=0.), forward_against_backward_median=float(np.median(rows)) if rows else None, checksums=not fast, seconds=round(time.time()-t0, 1))
    save_json(S.folder/'check.json', out); return out


# ---------------------------------------------------------------- splitting by defect layout
def same_places(plates, limit):
    """Plates whose defects sit at the same places, also when one plate is turned or mirrored, belong together. Size and depth don't matter. -> group number per plate"""
    top = list(range(len(plates))); by = {}
    def root(i):
        while top[i] != i: top[i] = top[top[i]]; i = top[i]
        return i
    for i, p in enumerate(plates): by.setdefault(len(p['defects']), []).append(i)
    for n, ids in by.items():
        if n == 0:
            for i in ids: top[root(i)] = root(ids[0])
            continue
        c = np.array([[q[:2] for q in plates[i]['defects']] for i in ids])-PLATE/2; V = []
        for k in range(4):
            for flip in (1, -1):
                z = c.copy()
                for _ in range(k): z = np.stack([z[..., 1], -z[..., 0]], -1)
                V += [(z*[flip, 1])[:, list(o)] for o in itertools.permutations(range(n))]
        V = np.stack(V, 1).astype(np.float32)                                            # [plates, versions, n, 2]
        for a in range(len(ids)):
            near = (np.abs(V[a+1:]-c[a].astype(np.float32)).max((2, 3)) <= limit).any(1).nonzero()[0]
            for b in near: top[root(ids[a+1+b])] = root(ids[a])
    return [root(i) for i in range(len(plates))]


def split(folder, settings):
    """Gives every good plate one of the five parts. Plates that already have a part keep it, so new plates can be added later."""
    S = Store(folder); c = settings['split']; f = S.folder/'check.json'
    if not f.exists() or read_json(f)['plates'] != len(S): raise SystemExit('check the dataset first (all plates)')
    bad = read_json(f)['problems']; good = [p for p in S.plates if p['id'] not in bad]; group = same_places(good, c['same_place_mm']); old = S.split(); by = {}; parts = {}; conflicts = []
    for p, g in zip(good, group): by.setdefault(g, []).append(p)
    kind = lambda ps: (len(ps[0]['defects']), min(len(p['senders']) for p in ps)); total, have = {}, {}
    for ps in by.values(): total[kind(ps)] = total.get(kind(ps), 0)+len(ps)
    def give(ps, part): parts.update({p['id']: part for p in ps}); have[kind(ps), part] = have.get((kind(ps), part), 0)+len(ps)
    new = []
    for ps in by.values():
        was = {old[p['id']] for p in ps if p['id'] in old}
        if len(was) == 1: give(ps, was.pop())
        elif len(was) > 1:                                  # a new plate joins two old groups: the old plates keep their parts, the new ones are left out
            conflicts += [p['id'] for p in ps if p['id'] not in old]; [give([p], old[p['id']]) for p in ps if p['id'] in old]
        else: new.append(ps)
    for ps in sorted(new, key=lambda ps: (-len(ps), seed_of('split', sorted(p['id'] for p in ps)))): k = kind(ps); give(ps, max(PARTS, key=lambda q: (c[q]*total[k]-have.get((k, q), 0), c[q])))
    count = {q: dict(plates=sum(v == q for v in parts.values()), by_number_of_defects={str(n): sum(parts.get(p['id']) == q and len(p['defects']) == n for p in good) for n in sorted({len(p['defects']) for p in good})}) for q in PARTS}
    save_json(S.folder/'split.json', dict(parts=parts, groups=len(by), rule=f"defects at the same places (within {c['same_place_mm']} mm, also turned or mirrored) stay together", left_out=conflicts, count=count)); return dict(groups=len(by), count=count, left_out=conflicts, not_used_because_of_problems=len(bad))


# ---------------------------------------------------------------- plates on the GPU
class Pool:
    """Some plates of one part on the GPU. With more plates than fit, a few are exchanged at every step, so all plates are used equally often."""

    def __init__(self, store, plates, size=400, device='cuda', seed=0):
        self.store = store; self.all = list(plates); self.d = device; self.size = n = min(size, len(self.all)); N = store.info['samples']; self.unit = torch.tensor(store.info['unit_v'], dtype=torch.float32, device=device); self.usual_rms = self.unit
        if not n: raise ValueError('no plates in this part of the dataset')
        self.keys = sorted({store.plates[i]['healthy'] for i in self.all}); self.H = torch.stack([torch.tensor(store.healthy(k)) for k in self.keys]).to(device); self.D = torch.zeros(n, 280, N, dtype=torch.float16, device=device); self.key = torch.zeros(n, dtype=torch.long, device=device); self.available = torch.zeros(n, 280, dtype=torch.bool, device=device); self.group, self.phase = torch.zeros(n, 2, 5, device=device), torch.zeros(n, 2, 5, device=device); self.truth = torch.zeros(n, 3, 128, 128, device=device); self.weight = torch.ones(n, device=device); self.want = {}
        self.rng = np.random.default_rng(seed_of('plate order', seed)); self.queue = self.rng.permutation(self.all).tolist() if n < len(self.all) else list(self.all); self.now = [None]*n; self.slot = 0
        for s in range(n): self.put(s, self.queue.pop(0))

    def __len__(self): return self.size

    @property
    def ids(self): return [self.store.plates[i]['id'] for i in self.now]

    @property
    def defects(self): return [np.array(self.store.plates[i]['defects']).reshape(-1, 4) for i in self.now]

    def put(self, s, i):
        p = self.store.plates[i]; self.now[s] = i; self.D[s] = torch.from_numpy(self.store.change(i)).to(self.d); self.key[s] = self.keys.index(p['healthy']); self.available[s] = False; self.available[s, p['options']] = True; self.group[s], self.phase[s] = (torch.tensor(p['speeds'][k], device=self.d) for k in ('group', 'phase')); self.truth[s] = truth_maps(p['defects'], self.d); self.weight[s] = self.want.get(i, 1.)

    def exchange(self, n):
        """Replaces the n plates that have been here longest."""
        if self.size == len(self.all): return
        for _ in range(n):
            if not self.queue: self.queue = self.rng.permutation(self.all).tolist()
            here = set(self.now); k = next((k for k, i in enumerate(self.queue) if i not in here), None)
            if k is None: self.queue = []; continue
            self.put(self.slot, self.queue.pop(k)); self.slot = (self.slot+1) % self.size

    def show_more(self, want):
        """want {plate number: how often, 1-3}."""
        self.want = want; self.weight = torch.tensor([want.get(i, 1.) for i in self.now], device=self.d)

    def choose(self, b, gen): return torch.multinomial(self.weight, b, True, generator=gen)

    def healthy(self, who, option): return self.H[self.key[who], option]

    def change(self, who, option): return self.D[who, option].float()

    def state(self): return dict(now=self.now, queue=self.queue, slot=self.slot, rng=self.rng.bit_generator.state, want=self.want)

    def resume(self, z):
        self.queue, self.slot, self.want = z['queue'], z['slot'], z['want']; self.rng.bit_generator.state = z['rng']
        for s, i in enumerate(z['now']):
            if self.now[s] != i: self.put(s, i)
        self.show_more(self.want)


def used_plates(store, numbers): return [store.plates[i]['id'] for i in numbers]


def is_frozen(folder): return frozen_file(folder).exists()
