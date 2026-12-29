"""Dataset: convert finished simulations, check them, split them by defect layout, and hand them to the GPU.

A dataset is one folder:
  dataset.json      signal length, filter, strength unit per frequency, label
  healthy/KEY.npy   healthy signals [280, N], shared by all plates of the same healthy simulation
  change/ID.npy     defect part of every existing recording [n, N], half precision (rounding error below 0.1% of the signal, measured for every plate)
  glue/ID.npy       parts for the glue under every PZT and the frequency responses [312, 807], healthy/KEY.glue.npz the same for the healthy plate (glue.py); older datasets have neither
  glue_fixed.json   glue thicknesses of the validation and test plates, chosen once
  plates.jsonl      one line per finished plate, so converting can stop and continue
  check.json, split.json
Plates may have 1 to 8 senders. Nothing is filled up: a missing recording is marked as missing. The simulator's files are only read.
Plates of the simulator bring their own split label (train, validation, test), see labels.py. Only old datasets without labels are divided by position alone."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .core import DT, FREQ, KHZ, OPT, PARTS, PLATE, RX, T, THICK, TX, WHERE, frozen_file, read_json, save_json, seed_of
from . import glue, labels
from .examples import SYM, truth_maps
from .score import is_new

TOLD = set()                # old datasets this program has already warned about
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
        self.folder = Path(folder); f = self.folder/'dataset.json'; self.info = read_json(f) if f.exists() else None; self.plates = [json.loads(l) for l in (self.folder/'plates.jsonl').read_text().splitlines()] if (self.folder/'plates.jsonl').exists() else []; self.at = {p['id']: i for i, p in enumerate(self.plates)}; self.fine = None

    def __len__(self): return len(self.plates)

    # ---------------------------------------------------------------- writing
    def create(self, label, samples, filtered, unit, **facts):
        if self.info: raise ValueError('this dataset exists already')
        self.folder.mkdir(parents=True, exist_ok=True); self.info = dict(label=label, samples=samples, dt_s=DT, filter=filtered, unit_v=[float(v) for v in unit], frequencies_khz=list(KHZ), **facts); save_json(self.folder/'dataset.json', self.info)

    def add_healthy(self, key, volts):
        """volts [280, N]; recordings that don't exist are NaN."""
        f = self.folder/f'healthy/{key}.npy'
        if not f.exists(): f.parent.mkdir(exist_ok=True); np.save(f, (volts/np.array(self.info['unit_v'])[FREQ][:, None]).astype(np.float32))

    def add(self, name, defects, options, change, healthy, speeds, parts=None, **facts):
        """defects [[x, y, diameter, depth] mm], options [n], change [n, N] volts, parts: glue.read_parts()."""
        n = self.info['samples']; o = np.asarray(options, int); d = np.asarray(defects, float).reshape(-1, 4)
        if name in self.at: raise ValueError(f'{name} is in the dataset already')
        if bool(self.info.get('glue')) != (parts is not None): raise ValueError(f'{name}: plates with and without glue parts can not share a dataset')
        if facts.get('split') not in (None, *labels.LABELS): raise ValueError(f"{name}: unknown split label {facts['split']!r}")
        if self.plates and bool(facts.get('split')) != bool(self.plates[0].get('split')): raise ValueError(f'{name}: plates with and without a split label can not share a dataset')
        if change.shape != (len(o), n) or not np.isfinite(change).all() or len(set(o.tolist())) != len(o): raise ValueError(f'{name}: signals incomplete or not {n} samples long')
        if ((d[:, :2] < 0) | (d[:, :2] > PLATE)).any() or (d[:, 2] <= 0).any() or (d[:, 3] <= 0).any() or (d[:, 3] >= THICK).any(): raise ValueError(f'{name}: impossible defect')
        x = change/np.array(self.info['unit_v'])[FREQ[o]][:, None]; h = x.astype(np.float16); loss = float(np.sqrt(((h-x)**2).sum()/max((x**2).sum(), 1e-30))) if len(d) else 0.; file = 'change/'+''.join(c if c.isalnum() or c in '-_.' else '_' for c in name)+'.npy'
        if loss > 1e-3: raise ValueError(f'{name}: half precision would change the signals by {loss:.2%}')
        p = self.folder/file; p.parent.mkdir(exist_ok=True)
        with p.open('wb') as f: np.save(f, h)
        if parts is not None: q = self.folder/file.replace('change/', 'glue/', 1); q.parent.mkdir(exist_ok=True); np.save(q, parts); facts['glue_sha256'] = sha(q)
        row = dict(id=name, defects=d.tolist(), options=o.tolist(), senders=sorted({int(v) for v in TX[o]}), healthy=healthy, speeds=speeds, file=file, sha256=sha(p), rounding=loss, **facts); line = json.dumps(row)
        with (self.folder/'plates.jsonl').open('a') as f: f.write(line+'\n')
        self.at[name] = len(self.plates); self.plates.append(row)

    # ---------------------------------------------------------------- reading
    def change(self, i):
        """[280, N] half precision; missing recordings are 0 and not available."""
        p = self.plates[i]; x = np.load(self.folder/p['file']); out = np.zeros((280, self.info['samples']), np.float16); out[p['options']] = x; return out

    def glue_parts(self, i): return np.load(self.folder/self.plates[i]['file'].replace('change/', 'glue/', 1))

    def glue_healthy(self, key):
        with np.load(self.folder/f'healthy/{key}.glue.npz') as z: return {k: z[k] for k in z.files}

    def healthy(self, key): return np.nan_to_num(np.load(self.folder/f'healthy/{key}.npy'))

    def split(self): return read_json(self.folder/'split.json')['parts'] if (self.folder/'split.json').exists() else {}

    def verify(self):
        """Checks the saved split against the simulator's labels, once per split and program. Stops if anything is wrong. Old datasets without labels only get a warning."""
        f = self.folder/'split.json'; now = (len(self), f.stat().st_mtime_ns if f.exists() else 0)
        if self.fine == now or not f.exists(): return
        if labels.labelled(self.plates):
            z = read_json(f)
            if not str(z.get('method', '')).startswith('labels'): raise SystemExit(f"{f} does not follow the simulator's split labels: delete it and split again")
            labels.verify(self.plates, z['parts'], *self.new_shapes(), z['same_place_mm'], z['apart_mm'], z.get('real_test_plates'))
        elif str(self.folder) not in TOLD: TOLD.add(str(self.folder)); print(f'{self.folder.name}: {labels.OLD}', file=sys.stderr, flush=True)
        self.fine = now

    def part(self, name, final=False):
        """Numbers of the plates of one part. The final test opens only for the final test itself, after everything is frozen."""
        if name not in PARTS: raise ValueError(f'unknown part {name}')
        if name == 'final_test' and not final: raise PermissionError('the final test plates stay closed until the final test')
        self.verify(); s = self.split(); out = [i for i, p in enumerate(self.plates) if s.get(p['id']) == name]; shapes, within = self.new_shapes()
        if name != 'final_test' and any(has_new(self.plates[i], shapes, within) for i in out): raise ValueError(f'{name} holds a defect shape that only the final test may see')
        return out

    def new_shapes(self):
        """([[diameter, depth], ...], tolerances): the shapes kept for the final test when the dataset was split."""
        n = (read_json(self.folder/'split.json').get('new_shapes') if (self.folder/'split.json').exists() else None) or {}; return n.get('shapes', []), n.get('within_mm', [1., .1])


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


def healthy_from_file(path, samples):
    """The same from the simulator's healthy_response.npz, which already holds all senders."""
    with np.load(path, allow_pickle=False) as z: y, t, a, b, hz = (z[k] for k in ('y', 't', 'transmitter', 'receiver', 'burst_hz'))
    q = [int(np.flatnonzero(np.isclose(hz, k*1e3))[0]) for k in KHZ]; out = np.full((280, samples), np.nan); out[[WHERE[int(i[1:])-1, int(j[1:])-1, k] for i, j in zip(a, b) for k in KHZ]] = resample(y[:, q].reshape(-1, y.shape[2]), t, samples); return out


def plate_files(source):
    """The simulator's plate files, either all in one folder or in the folders train, validation and test; if there are none, in any folder below. Glue parts and healthy signals are not plates."""
    good = lambda v: sorted(f for f in v if not f.name.endswith('.parts.npz') and f.name != 'healthy_response.npz'); return good(f for k in ('', *labels.LABELS) for f in (Path(source)/k).glob('*.npz')) or good(Path(source).rglob('*.npz'))


def parts_file(folder, plate): return next((p for p in (*(Path(folder)/k/f'{plate.stem}.parts.npz' for k in (plate.parent.name, '', *labels.LABELS)),) if p.exists()), None)


def need_unseen(S, folder, count):
    """Stops the final test unless all plates with unseen hole sizes are in it. folder: their plate files."""
    files = plate_files(folder); have = {S.plates[i].get('source_sha256') for i in S.part('final_test', True)}; none = [f.name for f in files if sha(f) not in have]; more = '. The final test works only once, so nothing was opened'
    if len(files) != count: raise SystemExit(f'{len(files)} plates with unseen sizes in {folder}, {count} are expected (unseen_sizes in settings.json){more}')
    if none: raise SystemExit(f"{len(none)} of {count} plates with unseen sizes are not in the final test, for example {', '.join(none[:3])}: convert, check and split them first{more}")


def split_labels(files, only=None):
    """Every plate file must say train, validation or test, and lie in the folder of its label if there are such folders. -> {file: label}"""
    none, wrong, out = [], [], {}
    for f in files:
        with np.load(f, allow_pickle=False) as z: v = out[f] = json.loads(str(z['meta'])).get('split')
        if only: none += [f'{f.name} ({v!r})'] if v != only else []
        elif v not in labels.LABELS: none.append(f'{f.name} ({v!r})')
        elif f.parent.name in labels.LABELS and f.parent.name != v: wrong.append(f'{f.parent.name}/{f.name} is labelled {v}')
    if none: raise SystemExit(f"{len(none)} of {len(files)} plate files have no valid split label (train, validation or test) in their meta data, for example {', '.join(none[:3])}. Nothing was converted")
    if wrong: raise SystemExit(f"{len(wrong)} plate files lie in the wrong folder, for example {'; '.join(wrong[:3])}. Nothing was converted")
    return out


def convert_plates(folder, source, healthy, tag, parts=None, label='PHYSICS-SIMULATED', only=None):
    """The simulator's plate files (one .npz per plate: defect part of all signals) -> dataset. healthy: the simulator's healthy_response.npz (more than one if plates were made with different ones), or the
    folders of the healthy P1 and P2 runs. only: a label such as "real_plate_prediction" for plates that are only looked at: they need a dataset of their own, which can never be split. parts: folder with the glue parts (glue.py), None = a dataset without glue. Finished plates are skipped.
    Stops before anything is written if a plate has no split label or no glue parts."""
    S = Store(folder); files = plate_files(source); done = skipped = 0; t0 = time.time(); problems = []; from_files = str(healthy[0]).endswith('.npz') if healthy else False
    if not files: raise SystemExit(f'no .npz files in {source}')
    if S.plates and {p.get('only') for p in S.plates} != {only}: raise SystemExit(f'{folder} holds plates for another purpose: use another folder')
    if S.plates and not only and not labels.labelled(S.plates): raise SystemExit(f'{folder} holds plates without split labels (converted before 2026-12-25). Convert into a new folder')
    split_labels(files, only)
    if parts is not None and not from_files: raise SystemExit("glue needs the simulator's healthy_response.npz: give it with --healthy")
    if parts is not None and (none := [f.name for f in files if not parts_file(parts, f)]): raise SystemExit(f"{len(none)} of {len(files)} plates have no glue parts in {parts}, for example {', '.join(none[:3])}. Nothing was converted")
    if S.info and bool(S.info.get('glue')) != (parts is not None): raise SystemExit(f"{folder} holds plates {'with' if S.info.get('glue') else 'without'} glue parts: use another folder")
    if from_files: H = {sha(p): (healthy_from_file(p, LONG), p) for p in map(Path, healthy)}
    else: h, hashes = healthy_from_runs(healthy, LONG); H = {hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(): (h, None)}
    first = next(iter(H.values()))[0]
    if S.info is None: S.create(label, LONG, 'h5b', np.sqrt(np.nanmean((first[:, :T]**2).reshape(56, 5, T), (0, 2))), source='TRAXIS dataset plates', glue=parts is not None)
    if S.info['filter'] != 'h5b' or S.info['samples'] != LONG: raise SystemExit('this dataset holds signals with another filter or length; use another folder')
    speeds = wave_speeds()
    for k, (h, p) in H.items():
        S.add_healthy(k[:12], h)
        if parts is not None and not (g := S.folder/f'healthy/{k[:12]}.glue.npz').exists(): np.savez(g, **glue.read_healthy(p))
    for f in files:
        name = f'{tag}:{f.stem}'; code = sha(f)
        if name in S.at:
            if S.plates[S.at[name]]['source_sha256'] != code: problems.append(f'{f.name} changed after it was converted')
            skipped += 1; continue
        try:
            with np.load(f, allow_pickle=False) as z: y, t, a, b, hz, m = z['y'], z['t'], z['transmitter'], z['receiver'], z['burst_hz'], json.loads(str(z['meta'])); spectra = [z[k] for k in ('response', 'response_direct', 'response_drive')] if parts is not None else None
            if m['units'] != 'mm' or list(m['plate_mm']) != [PLATE, PLATE, THICK] or 'defect minus healthy voltage' not in m['signal'] or 'h5b' not in m['signal']: raise ValueError('unknown units, plate or signal type')
            key = m.get('healthy_sha256') if from_files else next(iter(H))
            if key is None and len(H) == 1 and parts is None: key = next(iter(H))
            if key not in H: raise ValueError(f'made with another healthy file ({str(key)[:12]}) than the ones given')
            if parts is not None and [(int(i[1:])-1, int(j[1:])-1) for i, j in zip(a, b)] != glue.PAIRS: raise ValueError('other order of senders and receivers')
            q = [int(np.flatnonzero(np.isclose(hz, k*1e3))[0]) for k in KHZ]; o = np.array([WHERE[int(i[1:])-1, int(j[1:])-1, k] for i, j in zip(a, b) for k in KHZ]); x = resample(y[:, q].reshape(-1, y.shape[2]).astype(float), t, LONG)
            S.add(name, [[d['x'], d['y'], d['diameter'], d['depth']] for d in m['defects']], o, x, key[:12], speeds, None if parts is None else glue.read_parts(parts_file(parts, f), code, *spectra), **(dict(only=only) if only else dict(split=m['split'])), source_sha256=code, simulator_commit=m['commit'], accuracy=m['accuracy']); done += 1
            if done % 100 == 0: print(f'{done+skipped} of {len(files)} plates, {time.time()-t0:.0f} s', file=sys.stderr, flush=True)
        except (ValueError, KeyError, IndexError) as e: problems.append(f'{f.name}: {type(e).__name__}: {e}')
    return dict(converted=done, already_there=skipped, problems=problems, plates=len(S), glue=bool(S.info.get('glue')), seconds=round(time.time()-t0, 1), other_frequencies='100-300 kHz in steps of 50 are used; 270 and 285 kHz stay in the simulator\'s files')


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
    torch.set_num_threads(1); S = Store(folder); unit = np.array(S.info['unit_v']); C = Check(settings['bad_readings'], unit, device='cpu'); H = {}; G = {}; apart = lambda a, b: float((np.linalg.norm(a-b, axis=1)/np.maximum(np.linalg.norm(b, axis=1), 1e-30)).max()); problems, notes, rows = {}, {}, []; t0 = time.time(); far = lambda d: np.hypot(OPT.sensors[:, 0]-d[0], OPT.sensors[:, 1]-d[1])-d[2]/2-3.5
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
            if S.info.get('glue'):
                k = p['healthy']; q = S.folder/p['file'].replace('change/', 'glue/', 1); every = torch.arange(280)
                if k not in G:
                    G[k] = glue.Glue([S.glue_healthy(k)], 0, S.info['samples'], torch.tensor(unit, dtype=torch.float32), 'cpu'); e = apart(G[k].bursts(G[k].H[0, G[k].pair], every).numpy(), H[k])
                    if e > 1e-3: raise SystemExit(f'the healthy signals {k} and their frequency responses differ by {e:.1e}')
                if not q.exists() or (not fast and sha(q) != p['glue_sha256']): bad.append('glue parts missing or changed')
                elif (e := apart(G[k].bursts(torch.from_numpy(np.load(q))[256+G[k].pair[o]], torch.tensor(o)).numpy(), x)) > 3e-3: bad.append(f'glue parts and signals of the plate differ by {e:.1e}')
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
    out = dict(plates=len(S), fine=len(S)-len(problems), split_labels={k: sum(p['split'] == k for p in S.plates) for k in labels.LABELS} if labels.labelled(S.plates) else labels.OLD, problems=problems, notes=notes, senders_per_plate=size('senders'), defects_per_plate=size('defects'), diameters_mm=sorted({round(v, 1) for v in D[:, 2]})[:12], depths_mm=sorted({round(v, 2) for v in D[:, 3]})[:12], largest_rounding_error=max((p['rounding'] for p in S.plates), default=0.), forward_against_backward_median=float(np.median(rows)) if rows else None, checksums=not fast, seconds=round(time.time()-t0, 1))
    save_json(S.folder/'check.json', out); return out


# ---------------------------------------------------------------- splitting by defect layout
def same_places(plates, limit):
    """Plates that share ANY defect position belong together, whatever the number, sizes and depths of their defects. Turned and mirrored positions count as the same, and so do positions up to
    `limit` mm apart in x and y. Chains count too: if a plate with two defects shares one position with plate A and the other with plate B, all three belong together. Healthy plates are one group.
    -> group number per plate"""
    from scipy.spatial import cKDTree
    top = list(range(len(plates)))
    def root(i):
        while top[i] != i: top[i] = top[top[i]]; i = top[i]
        return i
    healthy = [i for i, p in enumerate(plates) if not p['defects']]; at = [(i, q[0], q[1]) for i, p in enumerate(plates) for q in p['defects']]
    for i in healthy: top[root(i)] = root(healthy[0])
    if at:
        z = np.sort(np.abs(np.array([v[1:] for v in at], float)-PLATE/2), 1)            # all 8 turned and mirrored positions fold onto one point of one eighth of the plate; distances to the nearest copy stay right
        for a, b in sorted(cKDTree(z).query_pairs(limit+1e-6, p=np.inf)): top[root(at[a][0])] = root(at[b][0])
    return [root(i) for i in range(len(plates))]


def hand_out(groups, shares, kind, have, name):
    """Gives whole groups of plates to parts, largest first, so that every kind of plate (for example: number of defects) gets close to the wanted shares. have {(kind, part): plates already there}
    -> [(group, part)]"""
    n = lambda ps: {k: sum(kind(p) == k for p in ps) for k in {kind(p) for p in ps}}; total = {}; have = dict(have)
    for ps in groups:
        for k, v in n(ps).items(): total[k] = total.get(k, 0)+v
    for (k, _), v in have.items(): total[k] = total.get(k, 0)+v
    out = []
    for ps in sorted(groups, key=lambda ps: (-len(ps), seed_of(name, sorted(p['id'] for p in ps)))):
        c = n(ps); q = max(shares, key=lambda q: (sum(v*(shares[q]*total[k]-have.get((k, q), 0))/total[k] for k, v in c.items()), shares[q])); out.append((ps, q))
        for k, v in c.items(): have[k, q] = have.get((k, q), 0)+v
    return out


def has_new(plate, shapes, within): return any(is_new(d, shapes, within) for d in plate['defects'])


def pick_shapes(plates, count):
    """Chooses `count` shapes for the final test only. Every diameter and every depth stays in the training with other partners, the smallest shallow shape too (it is the hardest and most
    needed). Shapes in the middle are preferred to those at the edge, because the AI should not have to go beyond everything it knows."""
    S = sorted({(round(d[2], 1), round(d[3], 2)) for p in plates for d in p['defects']}); a, b = sorted({s[0] for s in S}), sorted({s[1] for s in S})
    if len(S) > 30: raise SystemExit(f'{len(S)} different defect shapes: name the ones to keep in split.new_shapes.shapes, with a wide enough within_mm')
    if len(S) < count+3: raise SystemExit(f'only {len(S)} defect shapes: too few to keep {count} for the final test (split.new_shapes.count=0 switches this off)')
    def cost(c):
        left = [s for s in S if s not in c]; lost = len(a)-len({s[0] for s in left})+len(b)-len({s[1] for s in left}); again = 2*len(c)-len({s[0] for s in c})-len({s[1] for s in c}); edge = sum((s[0] in (a[0], a[-1]))+(s[1] in (b[0], b[-1])) == 2 for s in c); return lost, (a[0], b[0]) in c, again, edge, seed_of('new shapes', [list(s) for s in c])
    return [list(s) for s in min(itertools.combinations(S, count), key=cost)]


def split(folder, settings, preview=False):
    """Gives every good plate one of the five parts, by the simulator's own labels. Old datasets without labels: by position only. Plates that already have a part keep it. preview: only shows the result."""
    S = Store(folder); c = settings['split']; f = S.folder/'check.json'
    if any(p.get('only') for p in S.plates): raise SystemExit(f'{folder}: these plates are only for looking at, they never get a part')
    if not f.exists() or read_json(f)['plates'] != len(S): raise SystemExit('check the dataset first (all plates)')
    if not labels.labelled(S.plates): return split_by_position(folder, settings, preview)
    bad = read_json(f)['problems']; good = [p for p in S.plates if p['id'] not in bad]; want = c['new_shapes']; shapes = [list(map(float, s)) for s in want['shapes']]; same, apart = c['same_place_mm'], c['apart_mm']
    if want['count'] and not shapes: raise SystemExit('these plates have split labels: name the shapes for the final test in split.new_shapes.shapes, the program can not pick them')
    shares = {q: c[q] for q in PARTS}; real = c['real_test_plates']; near = labels.near_real(good, real); use = [p for p in good if not (p['split'] == 'train' and p['id'] in near)]; parts, left, hints = labels.divide(use, S.split(), shares, same, c['most_left_out']); far = labels.verify(good, parts, shapes, want['within_mm'], same, apart, real); count, links, uneven = labels.report(good, parts, shares, same); uneven += hints+([f'{len(left)} plates link positions of two different parts and are left out'] if left else [])
    told = dict(method="labels: the simulator's own split (train, validation, test)", count=count, smallest_distances_mm=far, linked=links, uneven=uneven or 'nothing', left_out=left, not_used_because_of_problems=len(bad), shapes_only_in_the_final_test=shapes, near_the_real_test_plates=labels.report_real(good, near, real))
    if preview: return dict(told, preview='nothing was saved')
    save_json(S.folder/'split.json', dict(told, parts=parts, new_shapes=dict(shapes=shapes, within_mm=want['within_mm']), set_aside=[], same_place_mm=same, apart_mm=apart, real_test_plates=real))
    if S.info and S.info.get('glue'): glue.choose_fixed(S.folder, good, settings)
    return told


def split_by_position(folder, settings, preview=False):
    """OLD METHOD, only for datasets without split labels: gives every good plate one of the five parts. Plates that already have a part keep it, so new plates can be added later. preview: only shows the result.

    New shapes: plates that hold one of them never get into another part than the final test. Where all plates with the same defect places have a new shape, they go to the final test. Where some
    of them have only known shapes, those keep their usual part and the plates with the new shape are set aside, so as few plates as possible are lost for the training."""
    S = Store(folder); c = settings['split']; f = S.folder/'check.json'
    if not f.exists() or read_json(f)['plates'] != len(S): raise SystemExit('check the dataset first (all plates)')
    bad = read_json(f)['problems']; good = [p for p in S.plates if p['id'] not in bad]; group = same_places(good, c['same_place_mm']); old = S.split(); by = {}; parts = {}; conflicts = []; want = c['new_shapes']; shapes, within = S.new_shapes()
    if not old: within = want['within_mm']; shapes = [list(map(float, s)) for s in want['shapes']] or (pick_shapes(good, want['count']) if want['count'] else [])
    elif want['shapes'] and all(any(np.allclose(s, w) for w in want['shapes']) for s in shapes):        # more shapes may be named later, as long as no plate outside the final test has one
        more = [list(map(float, s)) for s in want['shapes']]; known = [p['id'] for p in good if old.get(p['id'], 'final_test') != 'final_test' and has_new(p, more, want['within_mm'])]
        if known: raise SystemExit(f'{len(known)} plates with these shapes are already in a part that is not the final test, for example {known[0]}')
        shapes, within = more, want['within_mm']
    elif bool(shapes) != bool(want['shapes'] or want['count']) or want['shapes']: raise SystemExit(f"this dataset was split with these shapes for the final test only: {shapes or 'none'}. Parts are given once, so split.new_shapes can't be changed now")
    new_one = {p['id']: has_new(p, shapes, within) for p in good}; whole = {}
    for p, g in zip(good, group): whole.setdefault(g, []).append(p)
    final, aside = [], []
    for g, ps in whole.items():
        known = [p for p in ps if not new_one[p['id']]]
        if known: by[g] = known
        else: final += ps
    kind = lambda p: (len(p['defects']), len(p['senders'])); have = {}
    def give(ps, part):
        for p in ps: parts[p['id']] = part; have[kind(p), part] = have.get((kind(p), part), 0)+1
    new = []
    for g, ps in by.items():
        was = {old[p['id']] for p in whole[g] if p['id'] in old}
        if len(was) == 1: give(ps, was.pop())
        elif len(was) > 1:                                  # a new plate joins two old groups: the old plates keep their parts, the new ones are left out
            conflicts += [p['id'] for p in ps if p['id'] not in old]; [give([p], old[p['id']]) for p in ps if p['id'] in old]
        else: new.append(ps)
    for ps, part in hand_out(new, {q: c[q] for q in PARTS}, kind, have, 'split'): give(ps, part)
    for g, ps in whole.items():                              # plates with a new shape: with their known neighbours if those are in the final test, otherwise set aside
        if g in by: to = {parts.get(p['id']) for p in by[g]}; [(final if to == {'final_test'} or p['id'] in old else aside).append(p) for p in ps if new_one[p['id']]]
    parts.update({p['id']: 'final_test' for p in final}); aside = [p['id'] for p in aside]; each = [dict(diameter_mm=a, depth_mm=b, plates_in_final_test=sum(has_new(p, [[a, b]], within) for p in final)) for a, b in shapes]
    count = {q: dict(plates=sum(v == q for v in parts.values()), by_number_of_defects={str(n): sum(parts.get(p['id']) == q and len(p['defects']) == n for p in good) for n in sorted({len(p['defects']) for p in good})}) for q in PARTS}; count['final_test'].update(only_known_shapes=count['final_test']['plates']-len(final), with_a_new_shape=len(final)); told = dict(method=labels.OLD, groups=len(whole), group_sizes={str(k): int(v) for k, v in zip(*np.unique([len(v) for v in whole.values()], return_counts=True))}, count=count, new_shapes=each, plates_with_new_shapes_set_aside=len(aside), left_out=conflicts, not_used_because_of_problems=len(bad))
    if preview: return dict(told, preview='nothing was saved')
    save_json(S.folder/'split.json', dict(method=labels.OLD, parts=parts, groups=len(whole), new_shapes=dict(shapes=shapes, within_mm=within), set_aside=aside, rule=f"plates that share any defect position (within {c['same_place_mm']} mm, also turned or mirrored) stay together, whatever their number of defects", left_out=conflicts, count=count)); return told


# ---------------------------------------------------------------- plates on the GPU
class Pool:
    """Some plates of one part on the GPU. With more plates than fit, a few are exchanged at every step, so all plates are used equally often."""

    def __init__(self, store, plates, size=400, device='cuda', seed=0):
        self.store = store; self.all = list(plates); self.d = device; self.size = n = min(size, len(self.all)); N = store.info['samples']; self.unit = torch.tensor(store.info['unit_v'], dtype=torch.float32, device=device); self.usual_rms = self.unit
        if not n: raise ValueError('no plates in this part of the dataset')
        self.keys = sorted({store.plates[i]['healthy'] for i in self.all}); self.H = torch.stack([torch.tensor(store.healthy(k)) for k in self.keys]).to(device); self.glue = glue.Glue([store.glue_healthy(k) for k in self.keys], n, N, self.unit, device) if store.info.get('glue') else None; self.fixed = glue.read_fixed(store.folder); self.D = None if self.glue else torch.zeros(n, 280, N, dtype=torch.float16, device=device); self.key = torch.zeros(n, dtype=torch.long, device=device); self.available = torch.zeros(n, 280, dtype=torch.bool, device=device); self.group, self.phase = torch.zeros(n, 2, 5, device=device), torch.zeros(n, 2, 5, device=device); self.truth = torch.zeros(n, 3, 128, 128, device=device); self.spots = torch.full((n, max(1, max(len(store.plates[i]['defects']) for i in self.all)), 2), torch.nan, device=device); self.weight = torch.ones(n, device=device); self.want = {}; self.varied = None
        self.rng = np.random.default_rng(seed_of('plate order', seed)); self.queue = self.rng.permutation(self.all).tolist() if n < len(self.all) else list(self.all); self.now = [None]*n; self.slot = 0
        for s in range(n): self.put(s, self.queue.pop(0))

    def __len__(self): return self.size

    @property
    def ids(self): return [self.store.plates[i]['id'] for i in self.now]

    @property
    def defects(self): return [np.array(self.store.plates[i]['defects']).reshape(-1, 4) for i in self.now]

    def put(self, s, i):
        p = self.store.plates[i]; self.now[s] = i; self.glue.put(s, self.store.glue_parts(i)) if self.glue else self.D[s].copy_(torch.from_numpy(self.store.change(i))); self.key[s] = self.keys.index(p['healthy']); self.available[s] = False; self.available[s, p['options']] = True; self.group[s], self.phase[s] = (torch.tensor(p['speeds'][k], device=self.d) for k in ('group', 'phase')); self.truth[s] = truth_maps(p['defects'], self.d); self.spots[s] = torch.nan; self.spots[s, :len(p['defects'])] = torch.tensor([d[:2] for d in p['defects']], device=self.d, dtype=torch.float32).reshape(-1, 2); self.weight[s] = self.want.get(i, 1.)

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

    def signals(self, who, own, option, x, damaged=True):
        """Recordings `option` [R] of the scans own [R], plates who [B], with the glue x['glue'] of both plates (and an exact position error, if switched on), before all other effects.
        -> healthy part and defect part of the tested plate, healthy scan of the other plate, each [R, N]"""
        p = who[own]
        if self.glue is None and x['exact']: raise SystemExit('exact position errors need a dataset with glue parts')
        if 'differences' in x:                                   # real-world differences between the two plates (varied.py)
            if self.glue is None: raise SystemExit('real-world differences need a dataset with glue parts')
            if self.varied is None: from .varied import Signals; self.varied = Signals(self)
            return self.varied(who, own, option, x, damaged)
        if self.glue is None: H = self.H[self.key[p], option]; return H, self.D[p, option].float() if damaged else torch.zeros_like(H), H
        return self.glue.signals(p if damaged else None, self.key[p], own, option, *x['glue'], tuple(q['position'] for q in (x['new'], x['old'])) if x['exact'] else (None, None))

    def power(self, i):
        """Mean square of the defect part of all 280 recordings of plate i, with the glue as simulated."""
        if self.glue is None: return self.D[i].float().square().mean(1)
        o = torch.arange(280, device=self.d); return self.glue.bursts(self.glue.G[i, 256+self.glue.pair[o]], o).square().mean(1)*self.available[i]

    def state(self): return dict(now=self.now, queue=self.queue, slot=self.slot, rng=self.rng.bit_generator.state, want=self.want)

    def resume(self, z):
        self.queue, self.slot, self.want = z['queue'], z['slot'], z['want']; self.rng.bit_generator.state = z['rng']
        for s, i in enumerate(z['now']):
            if self.now[s] != i: self.put(s, i)
        self.show_more(self.want)


def used_plates(store, numbers): return [store.plates[i]['id'] for i in numbers]


def is_frozen(folder): return frozen_file(folder).exists()
