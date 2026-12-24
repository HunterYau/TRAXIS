"""Builds the dataset for the reconstruction AI.

  python -B -m plate_recordings.save inventory     lists the runs (read only)
  python -B -m plate_recordings.save copy          copies the needed runs to E: and checks the copies
  python -B -m plate_recordings.save build         splits, writes signals, maps and manifest.json in a NEW folder; never overwrites a dataset
  python -B -m plate_recordings.save build --volts 10 --name dataset-10V [--real]     the same for another voltage; --real: it is the measured drive voltage"""
import argparse
import json
import shutil
from pathlib import Path

from . import speeds
from .core import HERE, IDS, burst, load_config, maps, np, read_run, same_physics, sha, split, stay_out_of_the_way, times_of, voltage_label


def folder_of(cfg, name): return Path(cfg.get('sources', {}).get(name, Path(cfg['source_root'])/name))      # runs from other folders are listed in `sources`


def needed(cfg): return sorted({n for p in cfg['plates'] for k in ('runs', 'healthy_runs') for n in p[k].values()})


def inventory(cfg):
    rows = []; runs = {n: read_run(folder_of(cfg, n)) for n in needed(cfg)}; runs.update({k: read_run(v) for k, v in cfg['extra_runs_read_only'].items()})
    healthy = {k: r for k, r in runs.items() if not r['defects']}
    for k, r in runs.items():
        partner = [h for h, q in healthy.items() if q['sender'] == r['sender'] and not same_physics(q, r)]
        rows.append(dict(run=k, sender=r['sender'], length_us=round(r['length_s']*1e6, 3), step_ns=r['dt']*1e9, steps=len(r['volt']), units='V (open PZT) for a 1 V pulse', long_enough=bool(r['length_s'] >= cfg['recording']['length_s']),
                         defects=[dict(x_mm=d['center_m'][0]*1e3, y_mm=d['center_m'][1]*1e3, diameter_mm=d['diameter_m']*1e3, depth_mm=d['depth_m']*1e3) for d in r['defects']], healthy_partner_same_mesh=partner, mesh=r['mesh'][0][:12],
                         minutes=round(r['result']['total_s']/60, 1), simulator_commit=r['meta']['git']['commit'][:7], uncommitted_simulator_files=r['meta']['git']['dirty'], sha256=r['sha256']))
        print({a: b for a, b in rows[-1].items() if a not in ('sha256', 'units')}, flush=True)
    (HERE/'results/inventory.json').write_text(json.dumps(rows, indent=1)); return rows


def copy(cfg):
    out = Path(cfg['work_root'])/'source-copies'; total = sum((folder_of(cfg, n)/f).stat().st_size for n in needed(cfg) for f in ('records.npz', 'result.json'))
    free = shutil.disk_usage(Path(cfg['work_root']).anchor).free; print(f'copying {total/1e6:.1f} MB, free on target {free/1e9:.0f} GB')
    if free < 20*total: raise SystemExit('too little disk space')
    log = {}
    for n in needed(cfg):
        for f in ('records.npz', 'result.json'):
            a, b = folder_of(cfg, n)/f, out/n/f; before = sha(a); b.parent.mkdir(parents=True, exist_ok=True)
            if not b.exists() or sha(b) != before: shutil.copyfile(a, b)
            log[f'{n}/{f}'] = dict(bytes=b.stat().st_size, sha256=before, copy_matches=sha(b) == before, original_unchanged=sha(a) == before)
        read_run(out/n)                                   # also checks the simulator's own checksum
    ok = all(v['copy_matches'] and v['original_unchanged'] for v in log.values()); (HERE/'results/copies.json').write_text(json.dumps(log, indent=1)); print(len(log), 'files, all copies match:', ok)
    if not ok: raise SystemExit('a copy does not match')


def signals(cfg, run, t): b = cfg['burst']; return {f: split(run['volt'], run['dt'], f, t, b['cycles'], b['voltage_peak_v']) for f in b['frequencies_hz']}


def build(cfg):
    if cfg['burst']['shape'] != 'hann': raise ValueError('only the Hann burst is implemented')
    if cfg['wave_speeds']['physics_mode_used'] not in speeds.MODES: raise ValueError('choose the wave type for the physics maps first (speeds.py mode)')
    root = Path(cfg['work_root']); out, tmp = root/cfg['bundle'], root/(cfg['bundle']+'.partial'); t = times_of(cfg); freqs = cfg['burst']['frequencies_hz']; yes = bool(cfg['burst']['confirmed_by_user'])
    if out.exists(): raise SystemExit(f'{out} already exists. Choose a new name; datasets are never overwritten.')
    if tmp.exists(): shutil.rmtree(tmp)                   # my own unfinished folder
    tmp.mkdir(parents=True); cache = {}
    def put(name, a):
        p = tmp/name; p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f: np.save(f, a, allow_pickle=False)
        return dict(path=name, sha256=sha(p))
    def traces(name):
        """Signals of one run, written once and shared (the healthy ones are used by all plates)."""
        if name not in cache:
            r = read_run(root/'source-copies'/name); s = signals(cfg, r, t); i = IDS.index(r['sender'])
            cache[name] = r, {(f, j): put(f'signals/{name}/{r["sender"]}-{IDS[j]}-{f//1000}kHz.npy', s[f][:, j]) for f in freqs for j in range(8) if j != i}; print('split', name, flush=True)
        return cache[name]
    samples = []; b = cfg['burst']; note = 'the burst is not confirmed by the user yet'; label = voltage_label(cfg)
    for p in cfg['plates']:
        got, first, runs = {}, None, {}
        for tx, name in p['runs'].items():
            r, w = traces(name); h, base = traces(p['healthy_runs'][tx]); bad = same_physics(r, h)
            if bad or h['defects'] or r['sender'] != tx or h['sender'] != tx: raise ValueError(f'{name}: healthy partner does not fit: {bad}')
            if first and (first['defects'] != r['defects'] or first['mesh'] != r['mesh']): raise ValueError(f'{p["id"]}: its runs are different plates')
            first = first or r; got[IDS.index(tx)] = w, base; runs[tx] = dict(run=name, sha256=r['sha256'], healthy_run=h['name'], healthy_sha256=h['sha256'], simulator_commit=r['meta']['git']['commit'])
        c = first['meta']['config']; plate = [c['plate']['L_m'], c['plate']['L_m'], c['plate']['thickness_m']]; records = []
        for f in freqs:
            for i in range(8):
                for j in range(8):
                    if i == j: continue
                    if i in got: records.append(dict(tx=i, rx=j, frequency_hz=float(f), valid=True, waveform=got[i][0][f, j], baseline=got[i][1][f, j]))
                    else: records.append(dict(tx=i, rx=j, frequency_hz=float(f), valid=False, missing_reason=f'no finished simulator run with {IDS[i]} as sender'))
        m = maps(plate, first['defects'], cfg['map_size']); ok = put(f'maps/{p["id"]}-valid.npy', np.ones((cfg['map_size'],)*2, bool)); key = '; '.join(f"{d['center_m']} D{d['diameter_m']} d{d['depth_m']}" for d in first['defects']) or 'healthy'
        samples.append(dict(id=f'{p.get("family", "traxis-dsm-stage3")}:{p["id"]}', group_id=f'traxis-sim:500mm-8pzt:{key}', geometry_id=f'traxis-sim:500mm-8pzt:{key}', split=p.get('split', cfg['split']), domain='traxis-simulation', domain_type='simulation', observable='voltage_v', damage_kind='material_loss',
                            material='aluminium, alloy unidentified (simulator default values, not measured)', material_properties=dict(density_kg_m3=2700., young_modulus_pa=68.9e9, poisson_ratio=.33, source='configs/materials/aluminum-plate.json'), license='project-owned',
                            source=f'TRAXIS Q5 full-plate pulse runs ({", ".join(p["runs"].values())}), split by plate_recordings', validation_status='numerically_verified', validation_note='Simulation only. The runs passed the simulator project\'s own acceptance checks. Nothing was compared with a real plate.',
                            compatibility=dict(reviewed=yes, group=f'traxis-sim-500mm-8pzt-hann{b["cycles"]}-{"real" if b["voltage_is_real"] else "norm"}{b["voltage_peak_v"]:g}Vpeak', source=f'burst shape and cycles confirmed by the user; {label}' if yes else 'NOT REVIEWED: '+note),
                            plate_m=plate, sensors_xy_m=[c['pzt_id_to_position_m'][k] for k in IDS], sensor_ids=IDS, dt_s=cfg['recording']['dt_s'], t0_s=0., n_time=len(t), signal_units=f'V at the open receiver, {label}', voltage_normalization=dict(label=label, reference_peak_v=b['voltage_peak_v'], is_real_drive_voltage=b['voltage_is_real'], peak_means='height of the Hann window; the highest instantaneous voltage of a 5-cycle burst is 0.976 of it', to_rescale='multiply waveform AND baseline by (wanted peak V / reference_peak_v)'), time_zero='start of the burst at the sender',
                            burst=dict(shape=b['shape'], cycles=b['cycles'], voltage_peak_v=b['voltage_peak_v'], voltage_label=label, confirmed_by_user=yes), noise='none added', receivers='open circuit (no cable or oscilloscope load)', defects=first['defects'], runs=runs, records=records, **speeds.entries(cfg, plate[2]),
                            labels={k: dict(value=put(f'maps/{p["id"]}-{k}.npy', a), valid=ok) for k, a in m.items()}))
    (tmp/'manifest.json').write_text(json.dumps(dict(schema_version=2, made_by='plate_recordings', samples=samples), indent=1), encoding='utf-8')
    tmp.rename(out); files = [f for f in out.rglob('*') if f.is_file()]
    info = dict(folder=str(out), voltage=label, files=len(files), megabytes=round(sum(f.stat().st_size for f in files)/1e6, 2), manifest_sha256=sha(out/'manifest.json'), plates={s['id']: dict(present=sum(r['valid'] for r in s['records']), missing=sum(not r['valid'] for r in s['records'])) for s in samples})
    (HERE/f'results/{cfg["bundle"]}.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('step', choices=('inventory', 'copy', 'build')); p.add_argument('--volts', type=float); p.add_argument('--name'); p.add_argument('--real', action='store_true'); a = p.parse_args(); c = load_config()
    if (a.volts is not None or a.real) and not (a.volts and a.volts > 0 and a.name): p.error('another voltage needs --volts above 0 and a new --name')
    if a.volts: c['burst'].update(voltage_peak_v=a.volts, voltage_is_real=a.real)
    if a.name:
        if Path(a.name).name != a.name or a.name in ('source-copies', '.', '..'): p.error('--name must be a plain new folder name')
        c['bundle'] = a.name
    stay_out_of_the_way(); dict(inventory=inventory, copy=copy, build=build)[a.step](c)
