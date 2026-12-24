"""Speeds of the S0 and A0 plate waves for every plate, and the `physics` entry the reconstruction AI reads. CPU only.

  python -B -m plate_recordings.speeds table      speeds, compared with traxis/dispersion.py where that works
  python -B -m plate_recordings.speeds arrivals   compares them with the first arrivals in the healthy recordings
  python -B -m plate_recordings.speeds mode       which wave type points at the known defects better (one-defect and two-defects only)
  python -B -m plate_recordings.speeds verify     new dataset: signals unchanged, speeds present, physics maps load in the AI's reader

Group speed = how fast a burst travels. Phase speed = how fast the waves inside the burst travel.
Method: traxis/lamb_exact.py (exact Rayleigh-Lamb equation of a free plate). Group speed = d(omega)/dk of the same solution."""
import json
import math
import sys
from pathlib import Path

from .core import HERE, IDS, burst, load_config, np, sha, stay_out_of_the_way

RESULTS = HERE/'results/wave-speeds.json'; MODES = ('S0', 'A0')
METHOD = 'traxis/lamb_exact.py: exact Rayleigh-Lamb roots of a free, isotropic, lossless plate; group speed = d(omega)/dk by central differences of the exact roots'


class Speeds:
    def __init__(self, young_pa, poisson, density_kg_m3, thickness_m):
        from traxis.lamb_exact import Plate
        self.P = Plate(young_pa, poisson, density_kg_m3, thickness_m); self.args = young_pa, poisson, density_kg_m3, thickness_m

    def wavenumber(self, mode, f, start=None):
        """rad/m at real frequency. The module lists decaying waves only, so the start value comes from a very slightly damped plate and is then solved exactly."""
        w = 2*math.pi*f; fam = mode[0]
        if start is None:
            k = [r[0].real for r in self.P.lamb_roots(w*(1-1e-3j)) if r[1] == fam and r[0].real > 0 and abs(r[0].imag) < .02*r[0].real]
            if len(k) != 1: raise ArithmeticError(f'{mode} at {f} Hz: {len(k)} travelling waves instead of 1')
            start = k[0]
        k, res = self.P._newton(complex(start), w, fam)
        if res > 1e-9 or abs(k.imag) > 1e-7*abs(k) or abs(k.real-start) > .05*start: raise ArithmeticError(f'{mode} at {f} Hz not solved')
        return k.real

    def group(self, mode, f, k=None):
        k = k or self.wavenumber(mode, f); d = lambda e: (self.wavenumber(mode, f*(1+e), k*(1+e))-self.wavenumber(mode, f*(1-e), k*(1-e)))/(4*math.pi*f*e); a, b = d(2e-3), d(1e-3); return 3/(4*b-a)

    def at(self, mode, f): k = self.wavenumber(mode, f); return dict(group_m_s=self.group(mode, f, k), phase_m_s=2*math.pi*f/k, wavelength_m=2*math.pi/k)


_CACHE = {}


def table(material, thickness_m, freqs):
    key = material['young_pa'], material['poisson'], material['density_kg_m3'], thickness_m, tuple(freqs)
    if key not in _CACHE: s = Speeds(*key[:4]); _CACHE[key] = {m: {str(int(f)): s.at(m, f) for f in freqs} for m in MODES}
    return _CACHE[key]


def material_of(cfg): m = cfg['wave_speeds']['material']; return {k: m[k] for k in ('young_pa', 'poisson', 'density_kg_m3')}


def entries(cfg, thickness_m):
    """The two parts saved with every plate: `wave_speeds` (everything) and `physics` (what the AI's physics maps and travel-time attention read)."""
    w, b = cfg['wave_speeds'], cfg['burst']; f = b['frequencies_hz']; T = table(material_of(cfg), thickness_m, f); m = w['physics_mode_used']; pick = lambda k: {q: v[k] for q, v in T[m].items()}
    speeds = dict(units='m/s; wavelength in m; frequency keys in Hz', modes=T, thickness_m=thickness_m, material=w['material'], method=METHOD, assumptions='full plate thickness, free faces, no glue, no sensors, no damping; the material values are the simulator\'s default values, not measured')
    physics = dict(path_model='isotropic_single_mode', assumption_source='Uniform isotropic plate with straight paths. Both S0 and A0 travel in it, but this format holds one wave type, so the maps are a hint and not a full description.', wave_mode=m, mode_choice=w['mode_choice'], baseline_matched=True, velocity_source=METHOD, group_velocity_m_s=pick('group_m_s'), phase_velocity_source=METHOD, phase_velocity_m_s=pick('phase_m_s'),
                   packet_delay_s={str(int(q)): b['cycles']/2/q for q in f}, packet_delay_source='middle of the burst (2.5 of 5 cycles) after the start of the recording; sensor and glue delay not included', phase_coherent=False, rapid_beta=w['rapid_beta'], correlation_window_s=w['correlation_window_s'])
    return dict(wave_speeds=speeds, physics=physics)


# ---------------------------------------------------------------- checks
def save(part): old = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}; old.update(part); RESULTS.write_text(json.dumps(old, indent=1))


def compare(cfg):
    from traxis.config import Material
    from traxis.dispersion import _determinant, mode_velocity
    M = material_of(cfg); h = cfg['wave_speeds']['thickness_m']; mat = Material(M['young_pa'], M['poisson'], M['density_kg_m3']); cl, ct = mat.bulk_speeds_m_s; S = Speeds(M['young_pa'], M['poisson'], M['density_kg_m3'], h); T = table(M, h, cfg['burst']['frequencies_hz']); rows = []
    for m in MODES:
        for f in (*cfg['burst']['frequencies_hz'], 120000, 240000):
            a = S.at(m, f); r = dict(mode=m, frequency_hz=f, group_m_s=a['group_m_s'], phase_m_s=a['phase_m_s'])
            try: v = mode_velocity(f, h, m, mat); r.update(dispersion_group_m_s=v.group_m_s, dispersion_phase_m_s=v.phase_m_s, group_difference=a['group_m_s']/v.group_m_s-1, phase_difference=a['phase_m_s']/v.phase_m_s-1)
            except ValueError as e: r['dispersion'] = f'refused: {e}'
            # The other module's own equation must change sign at this solution, also where its search range ends.
            kh, w = math.pi*f*h/a['phase_m_s'], math.pi*f*h/ct; r['solves_dispersion_equation'] = bool(_determinant(kh*(1-1e-7), w, ct/cl, m)*_determinant(kh*(1+1e-7), w, ct/cl, m) < 0); rows.append(r); print({k: (round(v, 9) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    d = [abs(r[k]) for r in rows for k in ('group_difference', 'phase_difference') if k in r]; out = dict(table=T, comparison=rows, largest_relative_difference=max(d), dispersion_range_ends_at_hz=.25*ct/h); save(out); print('largest difference', max(d), '| dispersion.py ends at', out['dispersion_range_ends_at_hz'], 'Hz')


def envelope(y):
    """Strength of the wave over time. The end is faded out and followed by silence, so a recording that still rings at 400 us can't spill over to its start."""
    m = len(y); y = np.array(y, float); y[-m//10:] *= np.cos(np.linspace(0, np.pi/2, -(-m//10)))**2; y = np.concatenate([y, np.zeros(m)]); n = 2*m; g = np.zeros(n); g[0] = 1; g[1:n//2] = 2; g[n//2] = 1; return np.abs(np.fft.ifft(np.fft.fft(y, axis=0)*g, axis=0))[:m]


def first_packet(y, t, level=.1):
    """First peak of the envelope that reaches `level` of the largest one, and the moment its rising side passes half of that peak."""
    e = envelope(y); i = np.flatnonzero((e[1:-1] >= e[:-2]) & (e[1:-1] > e[2:]) & (e[1:-1] >= level*e.max()))[0]+1; a, b, c = e[i-1:i+2]; j = i-np.flatnonzero(e[:i][::-1] < e[i]/2)[0]; half = t[j-1]+(e[i]/2-e[j-1])/(e[j]-e[j-1])*(t[1]-t[0]); return t[i]+.5*(a-c)/(a-2*b+c)*(t[1]-t[0]), half


def arrivals(cfg):
    """Healthy recordings against a single S0 (or A0) burst that travels the straight path. The same detector reads both, so spreading of the burst is included."""
    from .save import signals, times_of
    from .core import read_run
    root = Path(cfg['work_root'])/'source-copies'; t = times_of(cfg); h = cfg['wave_speeds']['thickness_m']; M = material_of(cfg); S = Speeds(M['young_pa'], M['poisson'], M['density_kg_m3'], h); T = table(M, h, cfg['burst']['frequencies_hz']); rows = []
    F = np.arange(20, 471)*1e3; K = {}
    for m in MODES:
        k = [S.wavenumber(m, F[0])]
        for i in range(1, len(F)): k.append(S.wavenumber(m, F[i], k[-1]*(F[i]/F[i-1])**(1 if m == 'S0' else .5)))
        K[m] = np.array(k)
    long = np.arange(5000)*2e-7
    def slow_wave(y, f, d):
        """A0 never arrives first: the strongest envelope peak within 8 us of where a calculated A0 burst peaks."""
        p, e = theory('A0', d, f)[0], envelope(y); i = np.flatnonzero(np.abs(t-p) <= 8e-6); i = i[e[i].argmax()]; return None if abs(t[i]-p) > 7.7e-6 else (t[i]-p)*1e6
    def theory(m, d, f): s = np.zeros(2501, complex); s[20:471] = np.fft.rfft(burst(long, f))[20:471]*np.exp(-1j*K[m]*d); return first_packet(np.fft.irfft(s, 5000)[:, None][:, 0], long)
    runs = sorted({n for p in cfg['plates'] for n in p['healthy_runs'].values()})
    for name in runs:
        r = read_run(root/name); y = signals(cfg, r, t); xy = np.array([r['meta']['config']['pzt_id_to_position_m'][k] for k in IDS]); i = IDS.index(r['sender'])
        for f in cfg['burst']['frequencies_hz']:
            for j in range(8):
                if j == i: continue
                d = float(np.linalg.norm(xy[i]-xy[j])); p, q = first_packet(y[f][:, j], t); a = {m: theory(m, d, f) for m in MODES}
                rows.append(dict(run=name, path=f'{IDS[i]}-{IDS[j]}', distance_mm=d*1e3, frequency_hz=f, peak_us=p*1e6, half_us=q*1e6, **{f'{m}_{k}_difference_us': (v-a[m][z])*1e6 for m in MODES for z, (k, v) in enumerate((('peak', p), ('half', q)))}, burst_middle_us=2.5e6/f, A0_peak_near_calculated_us=slow_wave(y[f][:, j], f, d)))
    out = {}
    for f in cfg['burst']['frequencies_hz']:
        R = [r for r in rows if r['frequency_hz'] == f]; x = np.array([r['distance_mm'] for r in R]); q = np.array([r['half_us'] for r in R]); dif = np.array([r['S0_half_difference_us'] for r in R]); pk = np.array([r['S0_peak_difference_us'] for r in R]); g = T['S0'][str(f)]['group_m_s']
        z = [r['A0_peak_near_calculated_us'] for r in R if r['A0_peak_near_calculated_us'] is not None]; s0 = np.abs(dif) < np.abs([r['A0_half_difference_us'] for r in R]); near = s0 & (np.abs(dif) < 5); slope, start = np.polyfit(x[near], q[near], 1) if near.sum() > 3 and np.ptp(x[near]) > 50 else (np.nan, np.nan)
        out[str(f)] = dict(paths=len(R), first_arrival_is_S0=int(s0.sum()), S0_within_5_us=int(near.sum()), rising_side_difference_us=dict(median=float(np.median(dif[near])), smallest=float(dif[near].min()), largest=float(dif[near].max())) if near.any() else None, peak_difference_us_median=float(np.median(pk[near])) if near.any() else None, S0_group_speed_calculated_m_s=g, S0_group_speed_from_recordings_m_s=float(1e3/slope) if np.isfinite(slope) else None, speed_difference_percent=float(100*(1e3/slope/g-1)) if np.isfinite(slope) else None, A0_peak_difference_us=dict(paths_with_a_peak=len(z), median=float(np.median(z)), middle_half=[float(np.quantile(z, v)) for v in (.25, .75)]), not_matched=[f"{r['run']} {r['path']}: {d:.1f} us" for r, d, n in zip(R, dif, near) if not n]); print(f, out[str(f)], flush=True)
    save(dict(arrivals=dict(how='First burst peak of at least 10% of the largest peak, read by the same detector in the recording and in a calculated S0 burst on the straight path. rising side = moment it passes half of that peak. Speed from recordings = slope of arrival time against distance, so a constant sensor delay drops out.', by_frequency=out, paths=rows)))


def mode(cfg):
    """Delay-and-sum maps with each wave type, on the two plates already used for adjusting the artificial signals."""
    import torch
    from reconstruction_ai.data import Dataset
    from reconstruction_ai.physics import physics_maps
    torch.set_num_threads(1); d = Dataset(Path(cfg['work_root'])/cfg['wave_speeds']['compare_with']/'manifest.json'); out = {}
    for s in d.select('train'):
        for m in MODES:
            c = json.loads(json.dumps(cfg)); c['wave_speeds']['physics_mode_used'] = m; meta = entries(c, s['plate_m'][2])['physics']; ids = [i for i, r in enumerate(s['records']) if r['valid']]; o = d.observe(s, ids, dict(domain=s['domain'], observable=s['observable'], rms=1e-3)); p, st = physics_maps(o, meta, 128, 'das'); z = p[0, 0].numpy(); a = (np.arange(128)+.5)*500/128
            res = []
            for q in s['defects']: r = np.hypot(a[None]-q['center_m'][0]*1e3, a[:, None]-q['center_m'][1]*1e3); v = z[r <= q['diameter_m']*500].mean(); res.append(dict(defect_mean_over_plate_mean=float(v/z.mean()), share_of_plate_darker=float((z < v).mean())))
            iy, ix = np.unravel_index(z.argmax(), z.shape); out[f"{s['id'].split(':')[-1]} {m}"] = dict(records=st['valid_records']['das'], defects=res, brightest_mm=[float(a[ix]), float(a[iy])]); print(s['id'], m, out[f"{s['id'].split(':')[-1]} {m}"], flush=True)
    save(dict(mode_comparison=out))


def verify(cfg):
    import torch
    from reconstruction_ai.accuracy_context import attach_accuracy_context
    from reconstruction_ai.data import Dataset
    from reconstruction_ai.model import ModelConfig, build_model
    from reconstruction_ai.physics import attach_physics
    torch.set_num_threads(1); root = Path(cfg['work_root']); old, new = (json.loads((root/n/'manifest.json').read_text(encoding='utf-8')) for n in (cfg['wave_speeds']['compare_with'], cfg['bundle'])); files = 0
    refs = lambda m: {(s['id'], *([r['tx'], r['rx'], r['frequency_hz'], k])): r[k]['sha256'] for s in m['samples'] for r in s['records'] if r['valid'] for k in ('waveform', 'baseline')} | {(s['id'], k): v['value']['sha256'] for s in m['samples'] for k, v in s['labels'].items()}
    a, b = refs(old), refs(new); same = a == b
    for s in new['samples']:
        for q in {r[k]['path']: r[k]['sha256'] for r in s['records'] if r['valid'] for k in ('waveform', 'baseline')}.items(): files += 1; same &= sha(root/cfg['bundle']/q[0]) == q[1]
    rest = all({k: v for k, v in x.items() if k not in ('physics', 'wave_speeds')} == y for x, y in zip(new['samples'], old['samples'])); d = Dataset(root/cfg['bundle']/'manifest.json'); mc = json.loads((HERE.parent/'reconstruction_ai/configs/traxis-physics-maps.json').read_text())['model']; net = build_model(ModelConfig(**mc)).eval(); acc = ModelConfig(architecture='accuracy', accuracy_version=2, output_size=128, physics_mode='both'); maps = {}
    for s in d.samples:
        ids = [i for i, r in enumerate(s['records']) if r['valid']]; o = d.observe(s, ids, dict(domain=s['domain'], observable=s['observable'], rms=1e-3)); o, st = attach_physics(o, s, net.config); m = o['physics_maps'][0]; c = attach_accuracy_context(o, s, acc)
        with torch.no_grad(): p = net(o)['depth_mm']
        maps[s['id']] = dict(recordings=len(ids), used=st['valid_records'], problems=st['missing'], finite=bool(torch.isfinite(m).all()), highest=[float(v) for v in m.amax((1, 2))], small_model_runs=bool(torch.isfinite(p).all()), travel_time_attention_has_speeds=int(c['velocity_valid'].sum()), delays_us=sorted({round(float(v)*1e6, 3) for v in c['packet_delay_s'][0]})); print(s['id'], maps[s['id']], flush=True)
    ok = same and rest and all(v['finite'] and v['used'] == dict(das=v['recordings'], rapid=v['recordings']) and not v['problems'] and v['travel_time_attention_has_speeds'] == v['recordings'] for v in maps.values()); save(dict(verify=dict(dataset=cfg['bundle'], compared_with=cfg['wave_speeds']['compare_with'], signals_and_maps_identical=same, checksums_recomputed=files, everything_else_in_the_manifest_identical=rest, physics_maps=maps, all_ok=ok))); print('identical signals:', same, '| rest of manifest identical:', rest, '| all ok:', ok)
    if not ok: raise SystemExit('a check failed')


if __name__ == '__main__': stay_out_of_the_way(); dict(table=compare, arrivals=arrivals, mode=mode, verify=verify)[sys.argv[1]](load_config())
