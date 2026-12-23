"""Checks with error numbers. Read only, except for results/checks.json.

  python -B -m plate_recordings.check numbers
  python -B -m plate_recordings.check reader <folder that holds a copy of reconstruction_ai>"""
import json
import subprocess
import sys
from pathlib import Path

from .core import HERE, IDS, burst, load_config, np, read_run, sha, split, stay_out_of_the_way, times_of

worst = lambda a, b: float(np.abs(a-b).max()/np.abs(b).max())
rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
OUT = HERE/'results/checks.json'


def save(part):
    old = json.loads(OUT.read_text()) if OUT.exists() else {}; old.update(part); OUT.write_text(json.dumps(old, indent=1))


def splitting(cfg, runs):
    out = {}; t = times_of(cfg); fs = cfg['burst']['frequencies_hz']
    # 1. a saved run that was really driven by the burst (2-D plate strip with a notch, 300 kHz)
    d = cfg['direct_burst_test']; P, B = (np.load(Path(d['folder'])/d[k], allow_pickle=False) for k in ('pulse', 'burst')); dt = float(P['dt'])
    if float(B['dt']) != dt or list(P['keys']) != list(B['keys']): raise ValueError('test pair does not belong together')
    direct = B['rec'][1:]; mine = split(P['rec'][1:], dt, d['frequency_hz'], (np.arange(len(direct))+1)*dt)      # slot 0 of these files is the rest state
    per = [worst(mine[:, i], direct[:, i]) for i in range(direct.shape[1])]; out['against_saved_300kHz_run'] = dict(channels=len(per), samples=len(direct), step_ns=dt*1e9, worst_error_relative_to_peak=max(per), median=float(np.median(per)))
    # 2. against the simulator project's own convolution, on its time grid
    from traxis.record_time import burst_response
    r = runs['two_P1']; e = []
    for f in fs:
        for j in range(1, 8):
            T, y = burst_response(r['volt'][:, j], r['dt'], f); k = np.arange(50, int(4e-4/r['dt']), 401); e.append(worst(split(r['volt'][:, j], r['dt'], f, T[k]), y[k]))
    out['against_the_simulator_projects_own_function'] = dict(signals=len(e), worst_error_relative_to_peak=max(e))
    # 3. is one sample per 0.2 us enough? energy above the limit (2.5 MHz) in a four times finer signal
    fine = np.arange(8000)*5e-8; w = np.hanning(8000)[:, None]; freq = np.fft.rfftfreq(8000, 5e-8); q = {}
    for f in fs:
        S = np.abs(np.fft.rfft(split(r['volt'][:, 1:], r['dt'], f, fine)*w, axis=0))**2; tot = S.sum(0); q[f'{f//1000} kHz'] = dict(above_2500_kHz=float((S[freq > 2.5e6].sum(0)/tot).max()), above_500_kHz=float((S[freq > 5e5].sum(0)/tot).max()))
    out['energy_share_at_high_frequency_worst_pair'] = q
    # 4. nothing before the start; the end of the run plays no part
    y = {f: split(r['volt'], r['dt'], f, t) for f in fs}; cut = r['volt'][:int(np.ceil(t[-1]/r['dt']))+1]; out['last_50_us_of_run_not_used'] = bool(all(np.array_equal(split(cut, r['dt'], f, t), y[f]) for f in fs))
    early = {}                                               # fastest possible wave: bulk P speed
    cp = np.sqrt(68.9e9*(1-.33)/(2700*(1+.33)*(1-.66))); pos = np.array([r['meta']['config']['pzt_id_to_position_m'][k] for k in IDS])
    for f in fs: early[f'{f//1000} kHz'] = max(float(np.abs(y[f][t < (np.linalg.norm(pos[j]-pos[0])-.007)/cp, j]).max()/np.abs(y[f][:, j]).max()) for j in range(1, 8))
    out['signal_before_the_fastest_possible_arrival'] = early; b = burst(np.arange(0, 6e-5, 1e-9), 1e5); out['largest_real_voltage_of_1V_burst'] = float(abs(b).max()); return out


def swap(cfg, plates):
    """P1->P2 against P2->P1. Plain, and corrected for the fact that the sender is shorted while the receiver is open."""
    from scipy.signal import fftconvolve
    t = times_of(cfg); out = {}
    for name, (a, b) in plates.items():
        n = len(a['volt']); one = lambda w: np.r_[1., -w][:n+1]; seq = lambda v: np.r_[0., v]; dt = a['dt']; row = {}
        lhs = fftconvolve(seq(a['volt'][:, 1]), one(b['volt'][:, 1]))[1:n+1]; rhs = fftconvolve(seq(b['volt'][:, 0]), one(a['volt'][:, 0]))[1:n+1]
        for f in cfg['burst']['frequencies_hz']:
            x, y = split(a['volt'][:, 1], dt, f, t), split(b['volt'][:, 0], dt, f, t); p, q = split(lhs, dt, f, t), split(rhs, dt, f, t)
            row[f'{f//1000} kHz'] = dict(worst_difference_relative_to_peak=worst(x, y), rms_difference=rms(x-y)/rms(y), after_electrical_correction=worst(p, q))
        out[name] = row
    return out


def sizes(cfg, plates, healthy):
    t = times_of(cfg); fs = cfg['burst']['frequencies_hz']; H = [{f: split(h['volt'], h['dt'], f, t) for f in fs} for h in healthy]; out = {}
    for name in ('one-defect', 'two-defects'):
        rows = {}
        for f in fs:
            v, pk = {}, {}
            for i, r in enumerate(plates[name]):
                y = split(r['volt'], r['dt'], f, t)
                for j in range(8):
                    if j != i: k = f'{IDS[i]}>{IDS[j]}'; v[k] = rms(y[:, j]-H[i][f][:, j])/rms(H[i][f][:, j]); pk[k] = float(abs(y[:, j]-H[i][f][:, j]).max()/abs(H[i][f][:, j]).max())
            a = np.array(list(v.values())); rows[f'{f//1000} kHz'] = dict(rms_median=float(np.median(a)), rms_smallest=float(a.min()), smallest_pair=min(v, key=v.get), rms_largest=float(a.max()), largest_pair=max(v, key=v.get), peak_median=float(np.median(list(pk.values()))), rms_by_pair={k: round(x, 4) for k, x in v.items()})
        out[name] = rows
    out['healthy_signal_peak_microvolt_for_1V'] = {f'{f//1000} kHz': dict(smallest=float(min(np.abs(H[i][f][:, j]).max() for i in (0, 1) for j in range(8) if i != j)*1e6), largest=float(max(np.abs(H[i][f][:, j]).max() for i in (0, 1) for j in range(8) if i != j)*1e6)) for f in fs}
    return out, H


def wrong_partner(cfg, H):
    """How different are two healthy simulations of the same plate on different meshes? And mirror-image pairs on one mesh?"""
    r = read_run(cfg['extra_runs_read_only']['holdout4_healthy_P1']); t = times_of(cfg); out = {}
    for f in cfg['burst']['frequencies_hz']:
        y = split(r['volt'], r['dt'], f, t); a = [rms(y[:, j]-H[0][f][:, j])/rms(H[0][f][:, j]) for j in range(1, 8)]; m = [rms(H[0][f][:, i]-H[0][f][:, j])/rms(H[0][f][:, j]) for i, j in ((1, 7), (2, 6), (3, 5))]
        out[f'{f//1000} kHz'] = dict(other_mesh_rms_median=float(np.median(a)), other_mesh_rms_largest=max(a), mirror_pairs_rms_largest=max(m))
    return out


def numbers(cfg):
    src = Path(cfg['work_root'])/'source-copies'; runs = {n: read_run(src/n) for p in cfg['plates'] for n in p['runs'].values()}; plates = {p['id']: (runs[p['runs']['P1']], runs[p['runs']['P2']]) for p in cfg['plates']}
    listed = json.loads((HERE.parent/'docs/research-results/dsm/stage3/manifest.json').read_text())['runs']; res = dict(checksums_equal_the_committed_simulator_manifest=all(listed[n]['files']['records.npz']['sha256'] == r['sha256'] for n, r in runs.items()))
    res['splitting'] = splitting(cfg, runs); res['swap_P1_P2'] = swap(cfg, plates); res['defect_change'], H = sizes(cfg, plates, plates['healthy']); res['healthy_partner'] = wrong_partner(cfg, H)
    m = {}
    for p in cfg['plates']:
        size = cfg['map_size']; f = np.load(Path(cfg['work_root'])/cfg['bundle']/f'maps/{p["id"]}-footprint.npy'); z = np.load(Path(cfg['work_root'])/cfg['bundle']/f'maps/{p["id"]}-depth_mm.npy'); d = plates[p['id']][0]['defects']; area = sum(np.pi*q['diameter_m']**2/4*1e6 for q in d); vol = sum(np.pi*q['diameter_m']**2/4*q['depth_m']*1e9 for q in d); c = (500/size)**2
        m[p['id']] = dict(defects=len(d), true_area_mm2=area, map_area_mm2=float(f.sum()*c), true_volume_mm3=vol, map_volume_mm3=float(z.sum()*c))
    res['maps'] = m; save(res); show = json.loads(json.dumps(res)); [v.pop('rms_by_pair') for n in ('one-defect', 'two-defects') for v in show['defect_change'][n].values()]; print(json.dumps(show, indent=1))


def reader(cfg, folder):
    """Opens the dataset with the reconstruction AI's own code (a copy; its worktree is not touched)."""
    sys.path.insert(0, str(folder)); import torch; torch.set_num_threads(1)
    import reconstruction_ai; from reconstruction_ai.data import Dataset, collate, get_scale; from reconstruction_ai.model import ModelConfig, build_model; from reconstruction_ai.accuracy_context import validate_accuracy_samples
    if not Path(reconstruction_ai.__file__).resolve().is_relative_to(Path(folder).resolve()): raise RuntimeError('wrong copy of the reader')
    root = Path(cfg['work_root'])/cfg['bundle']; D = Dataset(root/'manifest.json'); scales = D.fit_scales(); t = times_of(cfg); res = dict(manifest_sha256=sha(root/'manifest.json'), plates={}, scales=scales); obs = []
    runs = {p['id']: p for p in cfg['plates']}; src = Path(cfg['work_root'])/'source-copies'
    for s in D.samples:
        sc = get_scale(scales, s); idx = D.indices(s, 'full', 0); o = D.observe(s, idx, sc); L = D.labels(s); obs.append(D.observe(s, D.indices(s, 5, 1), sc)); p = runs[s['id'].split(':')[-1]]; err = 0.
        for tx, name in p['runs'].items():                 # what the reader hands to the AI, compared with a fresh calculation
            r, h = read_run(src/name), read_run(src/p['healthy_runs'][tx]); b = cfg['burst']
            for f in b['frequencies_hz']:
                y, y0 = (split(q['volt'], q['dt'], f, t, b['cycles'], b['voltage_peak_v']) for q in (r, h))
                for k, i in enumerate(idx):
                    a = s['records'][i]
                    if IDS[a['tx']] == tx and a['frequency_hz'] == f: j = a['rx']; got = o['signals'][0, k].numpy()*sc['rms']; err = max(err, abs(got[0]-y[:, j]).max()/abs(y[:, j]).max(), abs(got[1]-(y-y0)[:, j]).max()/abs(y[:, j]).max())
        gone = next(i for i, a in enumerate(s['records']) if not a['valid'])
        try: D.observe(s, [gone], sc); refused = False
        except ValueError as e: refused = str(e)
        res['plates'][s['id']] = dict(recordings=len(s['records']), usable=len(idx), signals_shape=list(o['signals'].shape), labels={k: dict(shape=list(v[0].shape), largest=float(v[0].max()), cells=int((v[0] > 0).sum())) for k, v in L.items()}, worst_difference_from_fresh_calculation=float(err), missing_recording=refused)
    batch = collate(obs); torch.manual_seed(0); model = build_model(ModelConfig(output_size=128, width=16, embedding=64, heads=4, dropout=.1)).eval()
    with torch.no_grad(): y = model(batch)
    res['untrained_small_model_accepts_a_batch'] = {k: list(v.shape) for k, v in y.items() if hasattr(v, 'shape')} if isinstance(y, dict) else str(type(y))
    try: validate_accuracy_samples(D.samples, 'target'); res['training_allowed'] = True
    except ValueError as e: res['training_allowed'] = f'no, on purpose: {e}'
    once = [dict(s, compatibility=dict(s['compatibility'], reviewed=True)) for s in D.samples]      # in memory only: is the missing confirmation the ONLY obstacle?
    validate_accuracy_samples(once, 'target'); res['training_rules_pass_once_the_burst_is_confirmed'] = True
    save(dict(reader=res)); print(json.dumps(res, indent=1))


if __name__ == '__main__': stay_out_of_the_way(); c = load_config(); numbers(c) if sys.argv[1] == 'numbers' else reader(c, Path(sys.argv[2]))
