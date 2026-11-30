"""Collect completed contact-enrichment components without running a solver."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT, FREQUENCIES, save
from examples.defect_contact_resolution import CASES

PAIRS = [
    ('q2-coarse', 'q2-both-2'),
    ('q2-both-2', 'q2-both-4'),
    ('q2-both-4', 'q2-both-6'),
    ('q3-coarse', 'q3-source-2'),
    ('q3-source-2', 'q3-source-4'),
    ('q3-coarse', 'q3-receiver-2'),
    ('q3-receiver-2', 'q3-receiver-4'),
    ('q3-coarse', 'q3-both-2'),
    ('q3-source-2', 'q3-both-2'),
    ('q3-receiver-2', 'q3-both-2'),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    """Unfitted complex differences, with the second vector as reference."""
    a, b = np.asarray(a), np.asarray(b)
    delta = a - b
    floor = 1e-12
    return dict(
        absolute_l2_v=float(np.linalg.norm(delta)),
        relative_l2_percent=float(100*np.linalg.norm(delta)/max(np.linalg.norm(b), floor)),
        selected_receiver_1_percent=float(100*abs(delta[0])/max(abs(b[0]), floor)),
        max_receiver_percent=float(np.max(100*abs(delta)/np.maximum(abs(b), floor))),
        reference_l2_below_floor=bool(np.linalg.norm(b) < floor),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    folder = args.input.resolve()
    if not folder.is_relative_to(ROOT/'outputs'):
        raise ValueError('Results must be in project outputs')
    summary = json.loads((folder/'summary.json').read_text())
    if not summary['completed']:
        raise ValueError('Study incomplete')
    before_path = folder.parent/'sources-before.json'
    before = json.loads(before_path.read_text())
    changed = [name for name, sha in before.items() if not (ROOT/name).is_file() or digest(ROOT/name) != sha]
    if changed:
        raise AssertionError(f'Existing files modified: {changed}')
    baselines = json.loads((folder/'reused-baselines.json').read_text())
    data = {}
    for row in baselines:
        path = ROOT/row['source_path']
        if digest(path) != row['sha256']:
            raise AssertionError('Reused reference file changed')
        data[f'q{row["order"]}-coarse', row['defective'], row['frequency_hz']] = np.load(path)['voltage_v']
    configurations = []
    records = []
    bounds = []
    for case in CASES:
        for defective in (False, True):
            state = 'defect' if defective else 'intact'
            directory = folder/f'{case["name"]}-{state}'
            config = json.loads((directory/'configuration.json').read_text())
            configurations.append(config)
            path = directory/'element-spectral-bound.json'
            if path.exists():
                bounds.append(dict(configuration=case['name'], scope='aluminum host only; excludes all PZT bodies and electrodes', **json.loads(path.read_text())))
            for f in FREQUENCIES:
                z = np.load(directory/f'{f}.npz')
                v = z['voltage_v']
                if v.shape != (8,) or not np.isfinite(v).all() or abs(v[0]-1) > 1e-12:
                    raise AssertionError('Invalid receiver or prescribed source data')
                data[case['name'], defective, f] = v
                record = json.loads((directory/f'{f}.json').read_text())
                record['maximum_open_electrode_charge_c'] = float(np.max(abs(z['electrode_charge_c'][1:])))
                record['npz_sha256'] = digest(directory/f'{f}.npz')
                records.append(record)
    comparisons, channels = [], []
    for first, second in PAIRS:
        for f in FREQUENCIES:
            for kind in ('intact', 'defect', 'defect-induced'):
                def voltage(name):
                    if kind == 'defect-induced':
                        return data[name, True, f][1:] - data[name, False, f][1:]
                    return data[name, kind == 'defect', f][1:]
                a, b = voltage(first), voltage(second)
                common = dict(first=first, second=second, frequency_hz=f, quantity=kind)
                comparisons.append(dict(**common, **compare(a, b)))
                for port, (x, y) in enumerate(zip(a, b), 1):
                    resolved = abs(x) >= 1e-12 and abs(y) >= 1e-12
                    channels.append(dict(**common, receiver=port,
                        first_real_v=float(x.real), first_imag_v=float(x.imag),
                        second_real_v=float(y.real), second_imag_v=float(y.imag),
                        absolute_difference_v=float(abs(x-y)),
                        relative_difference_percent=float(100*abs(x-y)/max(abs(y), 1e-12)),
                        amplitude_ratio=float(abs(x)/max(abs(y), 1e-12)),
                        phase_difference_degrees=float(np.angle(x*np.conj(y), deg=True)) if resolved else None,
                        phase_resolved=bool(resolved), reference_below_floor=bool(abs(y) < 1e-12)))
    with (folder/'all-receiver-comparisons.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(channels[0]))
        writer.writeheader()
        writer.writerows(channels)
    report = dict(
        scope='16 x 12 x 3.175 mm harmonic periodic waveguide component; eight PZTs; local contact enrichment only',
        configuration_count=len(CASES), harmonic_solves=len(records),
        frequencies_hz=FREQUENCIES, source_port=0, selected_receiver_port=1,
        denominator='Second configuration; seven passive receivers only; no phase, delay or gain fitting; floor 1e-12 V',
        reference_is_exact_truth=False, temporal_waveform_convergence_tested=False,
        full_plate_simulations=0, shortened_full_plate_simulations=0, runpod_operations=0,
        summary=summary, configurations=configurations, comparisons=comparisons,
        channels=channels, numerical_records=records, host_only_spectral_bounds=bounds,
        source_preservation=dict(previous_commit='30d552a', sha256_files_checked=len(before),
                                 modified_existing_files=changed, snapshot_sha256=digest(before_path),
                                 sha256_before=before, all_after_hashes_equal_before=True),
        reused_baselines=[{k: v for k, v in r.items() if k != 'voltage_v'} for r in baselines],
        diagnostics=dict(
            max_power_balance_relative=max(r['power_balance_relative'] for r in records),
            max_linear_residual=max(r['linear_residual'] for r in records),
            max_open_charge_c=max(r['maximum_open_electrode_charge_c'] for r in records),
            max_coarse_stiffness_error=max(c['host']['embedded_coarse_stiffness_relative'] for c in configurations),
            max_coarse_mass_error=max(c['host']['embedded_coarse_mass_relative'] for c in configurations),
            total_solve_seconds=sum(r['solve_seconds'] for r in records),
            total_initialization_seconds=sum(c['initialization_seconds'] for c in configurations),
        ),
    )
    field_path = folder/'strain-charge-analysis.json'
    if field_path.exists():
        report['saved_field_diagnostics'] = json.loads(field_path.read_text())
        report['saved_field_diagnostics_sha256'] = digest(field_path)
    artifacts = []
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix in ('.npz', '.json') and path.name not in ('analysis.json', 'artifact-manifest.json'):
            artifacts.append(dict(path=str(path.relative_to(folder)), bytes=path.stat().st_size, sha256=digest(path)))
    save(folder/'artifact-manifest.json', artifacts)
    report['raw_artifact_manifest_sha256'] = digest(folder/'artifact-manifest.json')
    report['raw_artifact_bytes'] = sum(a['bytes'] for a in artifacts)
    save(folder/'analysis.json', report)
    evidence = args.evidence.resolve()
    if not evidence.is_relative_to(ROOT/'docs/evidence'):
        raise ValueError('Evidence destination must be in docs/evidence')
    save(evidence, report)
    # Repository JSON is literal-text; keep Windows newline translation out of it.
    evidence.write_bytes(evidence.read_bytes().replace(b'\r\n', b'\n'))
    os.environ.setdefault('MPLCONFIGDIR', str(folder/'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    shown = [('q2-both-2', 'q2-both-4'), ('q2-both-4', 'q2-both-6'),
             ('q3-source-2', 'q3-source-4'), ('q3-receiver-2', 'q3-receiver-4')]
    for a, b in shown:
        for ax, kind in zip(axes, ('defect', 'defect-induced')):
            rows = [r for r in comparisons if r['first'] == a and r['second'] == b and r['quantity'] == kind]
            ax.plot([r['frequency_hz']/1000 for r in rows], [r['relative_l2_percent'] for r in rows], 'o-', label=f'{a} to {b}')
            ax.set(title=kind+' receiver voltage', xlabel='Frequency (kHz)', ylabel='Complex relative L2 difference (%)')
            ax.grid(alpha=.3)
            ax.axhline(1., color='k', ls=':', lw=.8)
    axes[1].legend(fontsize=7)
    fig.savefig(folder/'contact-convergence.png', dpi=160)
    plt.close(fig)
    print(json.dumps(dict(completed=True, configurations=len(CASES), harmonic_solves=len(records),
                         diagnostics=report['diagnostics'],
                         preservation={k: v for k, v in report['source_preservation'].items() if k != 'sha256_before'}), indent=2))


if __name__ == '__main__':
    main()
