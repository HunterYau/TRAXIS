"""Reconstruct PZT strain/charge from saved contact-component solutions only."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from traxis.defect_contact_research import affine_surface_batch
from traxis.defect_bond_research import curved_component
from traxis.defect_electrical_fields import fields
from traxis.piezoelectric import PiezoMaterial, read_profile
from traxis.pzt_receiver import DiskGeometry
from examples.defect_physics_phase2 import host, CENTERS
from examples.defect_physics_audit import ROOT, FREQUENCIES, save
from examples.defect_contact_resolution import CASES
from examples.defect_contact_resolution_report import PAIRS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    root = args.input.resolve()
    if not root.is_relative_to(ROOT/'outputs') or not json.loads((root/'summary.json').read_text())['completed']:
        raise ValueError('Completed project component results required')
    material = PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    component = curved_component(DiskGeometry((0, 0), .0008, .0002, 'top', 1), material, sectors=8)
    n, nf = len(component.mesh.points_m), len(component.free)
    data, records = {}, []
    for name in ['q2-coarse', 'q3-coarse'] + [c['name'] for c in CASES]:
        coarse = name.endswith('coarse')
        p = int(name[1])
        if coarse:
            h = host(order=p)
            mesh = h.mesh
            nh = len(mesh.points_m)
        else:
            directory = root/f'{name}-defect'
            saved = np.load(directory/'host-mapping.npz')
            xyz, ids = saved['expanded_points_m'], saved['element_nodes']
            nh = len(saved['free_points_m'])
            faces = []
            for e, nodes in enumerate(ids):
                tensor = xyz[nodes].reshape((p+1, p+1, p+1, 3))
                if np.max(abs(tensor[:, :, -1, 2]-.003175)) < 1e-12:
                    faces.append(('top', e, 2, 1))
            # All requested contacts are on certified affine exterior faces.
            # Isoparametric field-node coordinates reproduce those faces exactly.
            mesh = SimpleNamespace(order=p, geometry_order=p, points_m=xyz,
                geometry_points_m=xyz, element_nodes=ids, geometry_elements=ids, boundary_faces=faces)
        contacts = [affine_surface_batch(mesh, component.mesh.points_m[component.lower, :2]+CENTERS[j]) for j in (0, 1)]
        for f in FREQUENCIES:
            if coarse:
                folder = ROOT/'outputs/defect-physics-phase2'/('run-001' if p == 2 else 'order-001')
                path = folder/f'{"defect" if p == 2 else "q3-defect"}-{f}-voltage.npz'
                z = np.load(path)
                u = z['displacement_m']
                host_u = u[:3*nh].reshape(3, nh)
            else:
                z = np.load(directory/f'{f}.npz')
                u = z['joint_displacement_m']
                host_u = z['host_expanded_displacement_m'].reshape(3, len(mesh.points_m))
            for j, contact in enumerate(contacts):
                body = np.zeros((3, n), complex)
                body[:, component.lower] = (contact@host_u.T).T
                body[:, component.free] = u[3*nh+j*3*nf:3*nh+(j+1)*3*nf].reshape(3, nf)
                result = fields(component, body.ravel(), z['voltage_v'][j])
                data[name, f, j] = body, result
                records.append(dict(configuration=name, frequency_hz=f, port=j,
                    voltage_v=z['voltage_v'][j], generated_charge_c=result['generated_charge_c'],
                    generated_charge_by_strain_c=result['generated_charge_by_strain_c'],
                    quadrature_unsigned_charge_c=result['quadrature_unsigned_charge_c'],
                    cancellation_fraction=result['quadrature_cancellation_fraction'],
                    charge_reconstruction_relative=result['strain_charge_reconstruction_relative'],
                    electrode_balance_relative=result['electrode_charge_reconstruction_relative'],
                    energy_identity_relative=result['energy_identity_relative']))
    comparisons = []
    for first, second in PAIRS:
        for f in FREQUENCIES:
            for j in (0, 1):
                ua, a = data[first, f, j]
                ub, b = data[second, f, j]
                weights = b['volume_weights_m3'][:, :, None]*np.array([1, 1, 1, .5, .5, .5])
                denominator = np.sum(weights*abs(b['strain_eng'])**2)
                error = np.sum(weights*abs(a['strain_eng']-b['strain_eng'])**2)
                comparisons.append(dict(first=first, second=second, frequency_hz=f, port=j,
                    body_displacement_relative_percent=float(100*np.linalg.norm(ua-ub)/max(np.linalg.norm(ub), 1e-30)),
                    strain_relative_percent=float(100*np.sqrt(error/max(denominator, 1e-60))),
                    generated_charge_relative_percent=float(100*abs(a['generated_charge_c']-b['generated_charge_c'])/max(abs(b['generated_charge_c']), 1e-30))))
    save(root/'strain-charge-analysis.json', dict(records=records, comparisons=comparisons,
        note='Saved defective harmonic solutions only; source port 0 and receiver port 1. Same PZT mesh/quadrature; no new linear system solve, fitting, phase correction or rigid-motion removal. Strain uses tensor norm from engineering shear components.'))
    print('Reconstructed', len(records), 'PZT fields from saved solutions; no propagation solves.')


if __name__ == '__main__':
    main()
