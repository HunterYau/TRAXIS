"""Reads a scan folder (format: README.md, "The CSV format"), brings it to the AI's time steps and volts, and looks for mistakes.

  SCAN/scan.json                 a few facts about the scan (optional)
  SCAN/healthy/P1_P4_200.csv     sender P1, receiver P4, 200 kHz: columns time_us, volt
  SCAN/healthy/P1_200.csv        or all receivers of a sender in one file: columns time_us, P2, P3, ... P8
  SCAN/new/...                   the same for the plate with the unknown holes"""
import csv
import json
from pathlib import Path
import re

import numpy as np

from reconstruction_ai.large.core import DT, FREQ, KHZ, OPT, T

TIME = {'time_us': 1e-6, 'time_ms': 1e-3, 'time_s': 1., 'time_ns': 1e-9}; VOLT = {'': 1., 'volt': 1., 'v': 1., 'mv': 1e-3, 'millivolt': 1e-3}; SENSOR = [f'P{i}' for i in range(1, 9)]
FACTS = dict(what='', scan='', filter_needed=True, burst_starts_at_us=0., turned_round_healthy=[], turned_round_new=[], thickness_healthy_mm=None, thickness_new_mm=None, thickness_error_mm=.01, new_volts_times=1., one_gain=False)
ONE = re.compile(r'^P([1-8])_P([1-8])_(\d+)$', re.I); ALL = re.compile(r'^P([1-8])_(\d+)$', re.I); FAR = np.linalg.norm(OPT.sensors[OPT.tx]-OPT.sensors[OPT.rx], axis=1)/1e3


CLEAR, CLEAR_FAR = .42, .5          # below, nothing is said about swapped wires: in tests on simulated plates every answer above was right. FAR: if the time zero seems wrong by more than 1.5 us


class Wrong(Exception):
    """A file that can't be read, said in plain words."""


def columns(path):
    """-> times in seconds [N], {'P4' or 'volt': volts [N]}"""
    text = path.read_text(encoding='utf-8-sig', errors='replace').splitlines(); lines = [l for l in text if l.strip() and not l.lstrip().startswith('#')]
    if len(lines) < 3: raise Wrong(f'{path.name}: the file is empty or has hardly any lines')
    sep = ';' if ';' in lines[0] else '\t' if '\t' in lines[0] else ','; head = [h.strip().strip('"').lower() for h in next(csv.reader([lines[0]], delimiter=sep))]
    if head[0] not in TIME: raise Wrong(f"{path.name}: the first line must name the columns, for example \"time_us,volt\". It is \"{lines[0][:60]}\"")
    body = '\n'.join(lines[1:]); body = body.replace(',', '.').replace(';', ',') if sep == ';' else body.replace('\t', ',')          # ; between the columns: a comma is a decimal comma
    try: v = np.array([[float(z) if z.strip() else np.nan for z in l.split(',')] for l in body.split('\n')], float)
    except ValueError as e: raise Wrong(f'{path.name}: a line holds something that is no number ({e}), or a line is cut off')
    if v.ndim != 2 or v.shape[1] < len(head): raise Wrong(f'{path.name}: {len(head)} columns are named, but the lines have another number of values')
    out = {}
    for i, h in enumerate(head[1:], 1):
        if not h: continue
        name, _, unit = h.partition('_') if h[0] == 'p' and h[1:2].isdigit() else ('volt', '', h)
        if unit not in VOLT: raise Wrong(f'{path.name}: unknown column "{h}". Use volt or millivolt; in files with all receivers P2 (volts) or P2_mv (millivolts)')
        out[name.upper() if name != 'volt' else name] = v[:, i]*VOLT[unit]
    t = v[:, 0]*TIME[head[0]]
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any(): raise Wrong(f'{path.name}: the times must rise from line to line')
    return t, out


FILTER = {}


def band_filter(dt):
    """The simulator's own filter (25 to 455 kHz) for recordings with the step dt: ai/filter.npz holds its response, which depends a little on the simulator's fine time step, so it is not designed again."""
    if 'f' not in FILTER:
        from .ai import ai_folder
        with np.load(ai_folder()/'filter.npz') as z: FILTER.update(f=z['frequency_hz'], h=z['filter'])
    key = round(dt*1e13)
    if key not in FILTER: t = np.arange(int(430e-6/dt))*dt; f, h = FILTER['f'], FILTER['h']; FILTER[key] = np.concatenate([2*(f[1]-f[0])*dt*np.real(np.exp(2j*np.pi*np.outer(q, f)) @ h) for q in np.array_split(t, max(1, len(t)//2000))])
    return FILTER[key]


def to_steps(t, y, facts, name):
    """Volts at the times t (0 = start of the burst) -> [2000] volts every 0.2 us from 0 to 399.8 us, with the same band filter (25 to 455 kHz) as the simulated signals."""
    t = t-facts['burst_starts_at_us']*1e-6; end = (T-1)*DT; dt = (t[-1]-t[0])/(len(t)-1)
    if t[0] > 5e-7: raise Wrong(f'{name}: the recording starts {t[0]*1e6:.1f} us after the burst. It must start at 0 us or earlier (or set burst_starts_at_us in scan.json)')
    if t[-1] < end-dt/2-1e-9: raise Wrong(f'{name}: the recording ends at {t[-1]*1e6:.1f} us. It must go on until at least 400 us after the start of the burst')
    if dt > 4.1e-7: raise Wrong(f'{name}: only {1/dt/1e6:.1f} million points per second. At least 2.5 million are needed, 5 million or more are better')
    if not np.isfinite(y).all(): return np.full(T, np.nan, np.float32)
    if not facts['filter_needed'] and abs(t[0]) < 1e-9 and np.allclose(t[:T], np.arange(T)*DT, atol=1e-9, rtol=0): return y[:T].astype(np.float32)          # already the AI's own steps
    from scipy.interpolate import make_interp_spline
    from scipy.signal import fftconvolve
    if facts['filter_needed']:
        grid = t[0]+np.arange(len(t))*dt; before = t < -1e-6; y = y-(y[before].mean() if before.sum() > 20 else y.mean())          # the scope's zero line
        if np.abs(t-grid).max() > .02*dt: y = np.interp(grid, t, y)
        t = grid; y = fftconvolve(y, band_filter(dt))[:len(t)]
    near = (t > -20*dt) & (t < end+20*dt); t, y = t[near], y[near]
    if t[0] > 0: t, y = np.r_[0., t], np.r_[0., y]
    want = np.arange(T)*DT; return make_interp_spline(t, y, k=3)(np.minimum(want, t[-1])).astype(np.float32)


def read(folder, facts):
    """All CSV files of one folder -> volts [280, 2000] (missing: NaN), list of files that could not be read"""
    out = np.full((280, T), np.nan, np.float32); wrong = []; seen = {}
    for p in sorted(Path(folder).glob('*.csv')) if Path(folder).exists() else []:
        try:
            a, b = ONE.match(p.stem), ALL.match(p.stem)
            if not (a or b): raise Wrong(f'{p.name}: unknown name. Use P1_P4_200.csv (sender, receiver, kHz) or P1_200.csv (sender, kHz, all receivers)')
            m = a or b; tx, khz = int(m[1])-1, int(m[3 if a else 2])
            if khz not in KHZ: raise Wrong(f'{p.name}: {khz} kHz is not one of {", ".join(map(str, KHZ))} kHz')
            t, C = columns(p)
            if a:
                if len(C) != 1: raise Wrong(f'{p.name}: exactly one column with volts is expected')
                C = {f'P{a[2]}': next(iter(C.values()))}
            elif 'volt' in C: raise Wrong(f'{p.name}: the columns must be named after the receivers, for example "time_us,P2,P3"')
            for r, y in C.items():
                rx = SENSOR.index(r) if r in SENSOR else -1
                if rx < 0: raise Wrong(f'{p.name}: unknown receiver {r}')
                if rx == tx:
                    if a: raise Wrong(f'{p.name}: sender and receiver are the same PZT')
                    continue
                o = next(i for i in range(280) if OPT.tx[i] == tx and OPT.rx[i] == rx and KHZ[FREQ[i]] == khz)
                if o in seen: raise Wrong(f'{p.name}: {OPT.name(o)} is already in {seen[o]}')
                out[o] = to_steps(t, y, facts, p.name); seen[o] = p.name
        except Wrong as e: wrong.append(str(e))
    return out, wrong, seen


def window(o):
    """The part of a recording that tells its strength: after the burst (whose crosstalk would count otherwise) and the first wave, 150 us long."""
    a = int(max(FAR[o]/5900., 5/(KHZ[FREQ[o]]*1e3)+1e-5)/DT); return slice(a, a+750)


def strength(y): return np.array([np.sqrt(np.mean(np.square(y[o, window(o)], dtype=float))) if np.isfinite(y[o, 0]) else np.nan for o in range(280)])


def gains(healthy, simulated, good, one=False):
    """Factor per frequency [5] that brings the volts of the real healthy scan to the volts of the simulated healthy plate: the middle value of all good recordings. one: the same factor for all frequencies.
    Also how strong every PZT is against the others (1 = usual)."""
    h = strength(healthy); ratio = np.where(good & (h > 0), strength(simulated)/np.where(h > 0, h, 1), np.nan); f = np.asarray(FREQ); middle = np.nanmedian(ratio) if np.isfinite(ratio).any() else 1.
    g = np.array([np.nanmedian(ratio[f == k]) if np.isfinite(ratio[f == k]).sum() >= 5 and not one else middle for k in range(5)]); rest = np.log(np.where(np.isfinite(ratio), ratio, 1)/g[f]); ok = np.isfinite(ratio); s = np.zeros(8)
    for _ in range(50): s = np.array([np.median([rest[o]-s[OPT.rx[o] if OPT.tx[o] == k else OPT.tx[o]] for o in np.flatnonzero(ok & ((OPT.tx == k) | (OPT.rx == k)))]) if (ok & ((OPT.tx == k) | (OPT.rx == k))).any() else 0. for k in range(8)])*.5+s*.5
    return g, np.exp(-(s-np.median(s)))


def envelope(y, khz):
    """Slow complex envelope of recordings [n, 2000] at their frequencies."""
    s = np.fft.fft(np.nan_to_num(y), axis=1); s[:, T//2+1:] = 0; s[:, 1:T//2] *= 2; return np.fft.ifft(s, axis=1)*np.exp(-2j*np.pi*khz[:, None]*1e3*np.arange(T)*DT)


def signs(y, simulated, good):
    """Which PZTs seem to be soldered the other way round, and is the time zero right? Compares the first wave (S0, hardly changed by thickness) at 100 to 200 kHz with the simulated healthy plate. The crosstalk must be removed from both.
    Swapped wires turn a recording upside down. Its square stays the same, so the best time shift and wave speed are found first without knowing the signs.
    -> PZTs (empty if it is not clear), True if all recordings are upside down, shift of the time zero in us, how clear the signs are (1 = perfectly clear)"""
    o = np.array([i for i in range(280) if good[i] and FREQ[i] < 3])
    if len(o) < 20: return [], False, 0., 0.
    k = np.array(KHZ)[FREQ[o]].astype(float); a, b = envelope(y[o], k), envelope(simulated[o], k); x = np.arange(T); s = FAR[o]/5400./DT; long = (5/(k*1e3)+1e-5)/DT; W = (x[None] >= s[:, None]) & (x[None] < (s+long)[:, None]); b = b*W; n = 100; lag = np.arange(-n, n+1); C = np.fft.ifft(np.fft.fft(a, 2*T)*np.fft.fft(b, 2*T).conj())[:, lag]
    top = np.abs(C).max(1)+1e-30; r = np.arange(len(o)); N = np.zeros((8, 8)); np.add.at(N, (OPT.tx[o], OPT.rx[o]), 1); N = N+N.T; E = np.arange(-.04, .0401, .002)[:, None]          # the real plate may be up to 4% slower or faster

    def judged(c):
        """Best signs for these similarities, and how well the recordings of the worst PZT agree with them."""
        M = np.zeros((8, 8)); np.add.at(M, (OPT.tx[o], OPT.rx[o]), c.real); M = M+M.T; w, V = np.linalg.eigh(M); upside = bool(-w[0] > w[-1]); v = np.sign(V[:, 0 if upside else -1]); v = v*(np.sign(np.median(v)) or 1.); fits = ((-M if upside else M)*np.outer(v, v)).sum(1)/np.maximum(N.sum(1), 1); return float(fits[N.sum(1) > 0].min()), upside, v
    A = np.abs(C)/top[:, None]; L = np.arange(-20., 20.01, .5); size = []          # without the oscillation, only the envelope: a rough time zero that needs no signs
    for late in L: u = np.clip((late*1e-6+E*FAR[o]/5400.)/DT+n, 0, 2*n-1.001); size.append((A[r, u.astype(int)].mean(1)-.05*(E[:, 0]/.04)**2).max())
    rough = float(L[int(np.argmax(size))]); best = (-9.,)
    for reach in (1.5, 10.):                                             # us; first near the right time zero, then farther away
        for late in np.arange(-reach, reach+.01, .1):
            u = np.clip((late*1e-6+E*FAR[o]/5400.)/DT+n, 0, 2*n-1.001); i = u.astype(int); w = u-i; c = (C[r, i]*(1-w)+C[r, i+1]*w)*np.exp(2j*np.pi*k*1e3*(u-n)*DT)/top
            for q in np.real(c*c).mean(1).argsort()[-3:]:               # the three best wave speeds
                f, upside, v = judged(c[q]); f -= .1*(late/10)**2
                if f > best[0]: best = f, upside, v, late
        if best[0] > CLEAR: break
    clear, upside, v, late = best; sure = clear > (CLEAR if abs(late) <= 1.5 else CLEAR_FAR); return [SENSOR[i] for i in range(8) if v[i] < 0 and N[i].sum()] if sure else [], upside and sure, float(late) if sure else rough, clear


def scan_facts(folder):
    f = Path(folder)/'scan.json'; given = {}
    if f.exists():
        try: given = json.loads(f.read_text(encoding='utf-8-sig'))
        except json.JSONDecodeError as e: raise SystemExit(f'scan.json can\'t be read: {e}')
        if (u := set(given)-set(FACTS)): raise SystemExit(f'scan.json: unknown entries {sorted(u)}. Known: {", ".join(FACTS)}')
    return {**FACTS, **given}


def turned(y, names):
    y = y.copy(); s = np.ones(8); s[[SENSOR.index(n) for n in names if n != 'all']] = -1; s = s[OPT.tx]*s[OPT.rx]*(-1 if 'all' in names else 1); return y*s[:, None].astype(np.float32)


def load(folder, ais):
    """A whole scan folder -> dict(new, healthy: volts on the AI's scale [280, 2000]; have; reason; notes; ...). notes: sentences for the person."""
    import torch
    from reconstruction_ai.large.sensors import read_places
    folder = Path(folder)
    if not folder.is_dir(): raise SystemExit(f'{folder} is no folder')
    c = scan_facts(folder); H, bad_h, _ = read(folder/'healthy', c); N, bad_n, _ = read(folder/'new', c); H, N = turned(H, c['turned_round_healthy']), turned(N, c['turned_round_new'])*np.float32(c['new_volts_times']); there_h, there_n = np.isfinite(H[:, 0]), np.isfinite(N[:, 0]); notes = [f'NOT READ  {w}' for w in bad_h+bad_n]
    if there_h.sum() < 40: raise SystemExit('\n'.join(notes+[f'the healthy scan has only {there_h.sum()} recordings. At least 40 are needed to compare the volts; all 280 are best.']))
    o = torch.arange(280, device=ais.d); T_ = lambda y: torch.as_tensor(np.nan_to_num(y), device=ais.d); g, pzt = gains(H, ais.healthy, there_h, c['one_gain'])
    for _ in range(2): good = ais.check(T_(H*g[FREQ][:, None].astype(np.float32)), None, o).cpu().numpy() == 0; g, pzt = gains(H, ais.healthy, there_h & good, c['one_gain'])          # broken recordings must not count for the volts
    H, N = (y*g[FREQ][:, None].astype(np.float32) for y in (H, N)); alone = ais.check(T_(H), None, o).cpu().numpy(); both = ais.check(T_(N), T_(H), o).cpu().numpy()
    healthy_bad = np.where(there_h, alone, 0); reason = np.where(there_n & there_h, both, 0)
    for k, s in enumerate(pzt):
        if s < .5 or s > 2: notes.append(f'LOOK AT {SENSOR[k]}: its recordings are {s:.2g} times as strong as those of the other PZTs (healthy scan). Check glue and solder joints.')
    clean = lambda y: ais.link.prep.clean(T_(y), o).cpu().numpy(); sim = clean(ais.healthy)
    for name, y, ok, key in (('healthy', H, there_h & (healthy_bad == 0), 'turned_round_healthy'), ('new', N, there_n & (reason == 0), 'turned_round_new')):
        who, upside, late, clear = signs(clean(y), sim, ok)
        if who or upside: notes.append(f'UPSIDE DOWN ({name} scan): '+(f'{", ".join(who)} seem to be connected the other way round (plus and minus swapped)' if who else 'all recordings are upside down')+f'. If that is right, write "{key}": {json.dumps((["all"] if upside else [])+who)} in scan.json.')
        if abs(late) > 3: notes.append(f'TIME ZERO ({name} scan): the waves come about {late:.0f} us {"later" if late > 0 else "earlier"} than expected. Is time 0 the start of the burst? Otherwise set burst_starts_at_us in scan.json.')
    if (there_n & there_h).sum() >= 10:
        q = np.nanmedian(strength(N)[there_n & there_h & (reason == 0)]/strength(H)[there_n & there_h & (reason == 0)]) if (there_n & there_h & (reason == 0)).any() else 1.
        if not .7 < q < 1.4: notes.append(f'VOLTS: the new scan is {q:.2g} times as strong as the healthy scan. Were the settings of generator or amplifier different? Then write "new_volts_times": {1/q:.3g} in scan.json.')
    places = [read_places(f) if (f := folder/f'places_{n}.json').exists() else None for n in ('new', 'healthy')]; t = c['thickness_new_mm'], c['thickness_healthy_mm']; thickness = None if None in t else (torch.tensor([t[0]-t[1]], dtype=torch.float64), torch.tensor([float(c['thickness_error_mm'])], dtype=torch.float64))
    return dict(new=N, healthy=H, there_new=there_n, there_healthy=there_h, healthy_bad=healthy_bad, reason=reason, gain=g, pzt=pzt, notes=notes, facts=c, places=places, thickness=thickness)
