"""Apply the realistic pass metrics to the archived coarse/fine defect study.

Read-only inputs:
  --run       archived results folder (receiver voltages, runs/<mesh>/<khz>khz/waveforms.npz)
  --analysis  dd828e8 adaptive analysis folder (results.json + products/*.npz with the
              separated, band-limited S0/A0 forward histories at the reference points)
Uses the COMMON-window products so both meshes share one analysis window, and the
near-field margin selected in dd828e8. No propagation, no alignment.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from traxis.mesh_pass_metrics import analytical_group_velocity, compare, defect_induced, first_edge_reflection_s

PLATE = (.5, .5); ACTUATOR = (.15, .25); PZT_RADIUS = .0035
REGIONS = dict(upstream=(.20, 'source-defect'), downstream=(.30, 'defect-receiver'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    R = json.loads((a.analysis/'results.json').read_bytes())
    margin = {(m['fc'], m['region']): m['multiple'] for m in R['margins']}
    common = {(w['fc'], w['region']): w['common']['end_s'] for w in R['windows']}
    rows = []
    for fc in sorted({m['fc'] for m in R['margins']}):
        cg = analytical_group_velocity(fc, 'S0')
        for region, (x_ref, model) in REGIONS.items():
            end = first_edge_reflection_s(ACTUATOR, (x_ref, .25), PLATE, cg, source_radius_m=PZT_RADIUS)
            n = margin[(fc, region)]; Z = {}
            for mesh in ('coarse', 'fine'):
                f = a.analysis/'products'/f'{mesh}-{fc}-{region}-{model}-n{n}-common-0.6-1.4.npz'
                Z[mesh] = np.load(f) if f.exists() else None
            for mode in ('S0', 'A0'):
                base = dict(frequency_hz=fc, signal=f'{mode} separated forward history', location_x_mm=x_ref*1e3, region=region)
                if Z['coarse'] is None or Z['fine'] is None or common.get((fc, region)) is None:
                    rows.append(dict(base, status='no common-window product')); continue
                t = Z['fine']['t']; assert np.array_equal(t, Z['coarse']['t'])
                r = compare(t, Z['coarse'][f'{mode}_forward'], Z['fine'][f'{mode}_forward'], fc, end, prefiltered=True,
                            arrival_interval=(0., common[(fc, region)]))
                rows.append({**base, 'status': 'computed', **r})
        # Receiver voltage: both modes mixed, so no per-mode arrival; windowed + raw L2 only.
        V = {}
        for mesh in ('coarse', 'fine'):
            with np.load(a.run/'runs'/mesh/f'{fc//1000}khz/waveforms.npz', allow_pickle=False) as z:
                V[mesh] = (z['time_s'], z['voltage_v'][:, 1].copy())
        assert np.array_equal(V['coarse'][0], V['fine'][0])
        end = first_edge_reflection_s(ACTUATOR, (.35, .25), PLATE, cg, source_radius_m=PZT_RADIUS)
        r = compare(V['fine'][0], V['coarse'][1], V['fine'][1], fc, end, arrival=False)
        rows.append({**r, 'signal': 'receiver voltage (S0+A0 mixed)', 'location_x_mm': 350., 'region': 'receiver', 'status': 'computed'})
    healthy = defect_induced(None, None, None, None, None, None, None)
    a.output.mkdir(parents=True, exist_ok=True)
    keys = ['frequency_hz', 'region', 'signal', 'location_x_mm', 'status', 'window_end_s', 'coarse_arrival_s', 'fine_arrival_s',
            'arrival_difference_periods', 'arrival_pass', 'direct_packet_inside_window', 'envelope_relative', 'phase_periods',
            'windowed_pass', 'raw_l2_relative']
    with (a.output/'archive-pass-metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    (a.output/'archive-pass-metrics.json').write_text(json.dumps(dict(rows=rows, defect_induced=healthy,
        inputs=dict(run=str(a.run), analysis=str(a.analysis)), new_plate_steps=0, RunPod_operations=0), indent=1, default=float))
    print('WROTE', a.output)


if __name__ == '__main__':
    main()
