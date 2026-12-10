"""Step 1b cause test 3 (mirror check): one stiffness application on a mirror-symmetric field, as built and with
exactly mirror-symmetric coordinates. python examples/q5_recess_mirror_check.py (PYTHONPATH=.)"""
def as_built():
    import warnings; warnings.filterwarnings('ignore')
    import json, numpy as np, cupy as cp
    from scipy.spatial import cKDTree
    import examples.q5_recess_patch as Q
    from traxis.recess_slab import HostOperator
    Q.INTERFACE_Z = Q.DEPTH
    m = Q.mesh_for('Q5-2.5', full_width=True); P = m.points; ns = len(P)
    mir = P*np.array([1, -1, 1]); d, j = cKDTree(P).query(mir)
    res = dict(mirror_coordinate_mismatch_m=float(d.max()), mirror_coordinate_exact_pairs=float(np.mean(d == 0)))
    Pm = P.copy(); Pm[:, 1] = .5*(P[:, 1]-P[j, 1])                      # symmetrized coordinates
    rng = np.random.default_rng(3)
    for det in (False, True):
        op = HostOperator(m, Q.material(), keep_elements=~m.recess_elements, power_iterations=3, deterministic=det)
        v = rng.standard_normal((3, ns)); v = .5*(v+v[:, j]*np.array([[1], [-1], [1]]))   # mirror-symmetric field
        x = cp.asarray(v.ravel()); y = cp.empty_like(x); op.apply(x, y); Y = cp.asnumpy(y).reshape(3, ns)
        a = np.abs(Y-Y[:, j]*np.array([[1], [-1], [1]])).max()/np.abs(Y).max()
        res[f'one_apply_asymmetry_rel_{"det" if det else "atomic"}'] = float(a)
    res['eps'] = float(np.finfo(float).eps)
    print(json.dumps(res, indent=1)); json.dump(res, open('docs/research-results/q5-recess-causes/mirror_check.json', 'w'), indent=1)

def symmetrized():
    import warnings; warnings.filterwarnings('ignore')
    import json, numpy as np, cupy as cp
    from scipy.spatial import cKDTree
    import examples.q5_recess_patch as Q
    from traxis.recess_slab import HostOperator
    Q.INTERFACE_Z = Q.DEPTH
    m = Q.mesh_for('Q5-2.5', full_width=True); P = m.points; ns = len(P)
    d, j = cKDTree(P).query(P*np.array([1, -1, 1]))
    Ps = P.copy(); Ps[:, 1] = .5*(P[:, 1]-P[j, 1]); Ps[:, [0, 2]] = .5*(P[:, [0, 2]]+P[j][:, [0, 2]])
    m.points = Ps; m.X = Ps[m.elements]
    d2, _ = cKDTree(Ps).query(Ps*np.array([1, -1, 1])); res = dict(sym_mismatch=float(d2.max()))
    rng = np.random.default_rng(3)
    for det in (False, True):
        op = HostOperator(m, Q.material(), keep_elements=~m.recess_elements, power_iterations=3, deterministic=det)
        v = rng.standard_normal((3, ns)); v = .5*(v+v[:, j]*np.array([[1], [-1], [1]]))
        x = cp.asarray(v.ravel()); y = cp.empty_like(x); op.apply(x, y); Y = cp.asnumpy(y).reshape(3, ns)
        res[f'one_apply_asym_symmetrized_{"det" if det else "atomic"}'] = float(np.abs(Y-Y[:, j]*np.array([[1], [-1], [1]])).max()/np.abs(Y).max())
        g = np.abs(op.mass-op.mass[j]).max()/op.mass.max() if op.mass.ndim == 1 and len(op.mass) == ns else None
        res['mass_asym'] = None if g is None else float(g)
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    as_built(); symmetrized()
