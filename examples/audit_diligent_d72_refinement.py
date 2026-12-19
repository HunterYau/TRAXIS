"""Separate, resumable D72 sharp-recess FD convergence study at saved benchmark frequencies.

Run from the dataset worktree. Outputs are confined to a new study directory.
No time stepping or production cache writes are performed.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import psutil
from scipy.optimize import brentq, minimize_scalar
from scipy.special import h2vp, hankel2

from examples.audit_diligent_fig511 import BASE, MAT, ScatteringCache, independent_k, metrics, verdict
from traxis.dispersion import mode_velocity, wavenumber_rad_m
from examples.dataset_step2_tables import fit_nodes, geometry, sources
from traxis import axisym_fd as fd, axisym_harmonic as ax, axisym_waves as aw, pardiso_mkl as pm


OUTPUT = Path("outputs/dataset-step2/diligent-d72-refinement")
REPORT = BASE / "diligent-d72-refinement"
AUDIT = BASE / "diligent-figure-audit/audit.json"
D, DEPTH, T = 72, 2.5, .005
ALUMINUM = (70.75e9, .33, 2700.)
SOURCE, RECEIVER = 1.020, .425
CONTROL_ROWS = (0, 3, 5, 6, 7, 8, 9, 10)
# (radial corner level, floor-adjacent thickness level, layer width, keep old axis clamp, dt divisor)
CASES = {
    "nominal": (0, 0, .54, True, 1),
    "radial": (1, 0, .54, True, 1),
    "thickness": (0, 1, .54, True, 1),
    "combined": (1, 1, .54, True, 1),
    "finer": (2, 2, .54, True, 1),
    "unclamped": (0, 0, .54, False, 1),
    "long-layer": (0, 0, .675, True, 1),
    "half-dt": (0, 0, .54, True, 2),
    "chord-proxy": (0, 0, .54, True, 1),
}
REFINEMENT_CASES = ("nominal", "radial", "thickness", "combined", "finer")


def mesh_geometry(name):
    radial_level, thickness_level, layer_width, _, _ = CASES[name]
    # Geometry of the brick-grid sensitivity, independently set by the
    # strict center mask at zero offset, never used as a corrected diameter.
    diameter = 70.5 if name == "chord-proxy" else D
    radius, depth, r0, z0, fit1, fit2, source, layer_start, h = geometry(diameter, DEPTH, False, T)
    # Preserve the axis, both fit annuli and the source grid. The same
    # physical band within 6 mm of the sharp recess wall is refined by 2x/4x.
    if radial_level:
        r = [r0[0]]
        for left, right in zip(r0[:-1], r0[1:]):
            cells = 2**radial_level if abs((left+right)/2-radius) < .006 else 1
            r.extend(np.linspace(left, right, cells+1)[1:])
        r0 = np.array(r)
    if thickness_level == 1:
        z0 = np.linspace(0, T, 5)
    elif thickness_level == 2:
        # Halve only the intervals touching the floor at the next level.
        # This retains a 1:2 grading without doubling all of the outer layers.
        z0 = np.array([0, .00125, .001875, .0025, .003125, .00375, T])
    if layer_width > .54:
        r0 = np.r_[r0, ax.segment_edges([r0[-1],layer_start+layer_width],h)[1:]]
    return radius, depth, np.asarray(r0), np.asarray(z0), fit1, fit2, source, layer_start, layer_width, h


def get_benchmark():
    all_rows = json.loads(AUDIT.read_text())["fe"]["reconstructed"]
    return [all_rows[i] for i in CONTROL_ROWS]


def guard(where, needed_bytes=0):
    fd.swap_check(where)
    free = psutil.virtual_memory().available
    if free < max(1.1e9, needed_bytes) or fd.available_commit() < 3e9:
        raise MemoryError(f"{where}: {free/1e9:.2f} GB RAM available; require "
                          f"{max(1.1e9,needed_bytes)/1e9:.2f} GB and 3 GB commit headroom")


def spectral_fit(modes, n, fields, fit1, fit2, nz):
    all_t, diagnostics = [], []
    for freq_index, mode in enumerate(modes):
        trow, checks = [], []
        for section, radii in ((slice(None,len(fit1)),fit1),(slice(len(fit1),None),fit2)):
            healthy, defective = [v[freq_index].reshape(-1,nz,3,6)[section].reshape(-1,6) for v in fields]
            solved = aw.split(mode,n,radii,np.arange(nz),healthy,defective-healthy)
            i = solved["labels"].index("S0")
            trow.append(solved["T"][i,i])
            checks.append([solved[k] for k in ("residual_healthy","residual_scattered","incoming_return_rel","cond_A")])
        all_t.append(trow)
        diagnostics.append(checks)
    return np.array(all_t), np.array(diagnostics)


def run_case(name, destination, orders, threads):
    pm.set_threads(threads)
    timing = time.perf_counter()
    cache = ScatteringCache(D,T)
    frequencies = np.array([b["frequency_hz"] for b in get_benchmark()])
    radius, depth, r, z, fit1, fit2, source, layer_start, width, h = mesh_geometry(name)
    dt = cache.state["dt_s"]/CASES[name][4]
    guard(name + " before mesh")
    mesh = ax.build(r,z,recess=(radius,depth),layer_start=layer_start,layer_m=width,material=ALUMINUM)
    print(f"{name}: {mesh.info['dofs_full']:,} DOFs, {len(frequencies)} frequencies, CD parameter {dt*1e9:.3f} ns",flush=True)
    path = destination/name
    path.mkdir(parents=True,exist_ok=True)
    maps = np.concatenate(fit_nodes(mesh,fit1+fit2))
    gather = (3*maps[:,None]+np.arange(3)).ravel()
    loads = sources(mesh,source,T)
    cells = {kind:aw.cell(mesh.order,h,z,mesh.lam,mesh.mu,mesh.rho,kind) for kind in ("lamb","sh")}
    modes = [aw.ModeSet(cells,h,f,dt) for f in frequencies]
    for n in orders:
        target = path/f"order-{n:02}.npz"
        if target.exists():
            with np.load(target) as old:
                np.testing.assert_array_equal(old["frequencies"],frequencies)
                np.testing.assert_array_equal(old["radial_edges"],r)
                np.testing.assert_array_equal(old["z_edges"],z)
                assert float(old["dt"]) == dt
            continue
        guard(f"{name}, order {n} before assembly", mesh.info["elements"]*195_000)
        start = time.perf_counter()
        clamp = cache.state["orders"][str(n)]["clamp_r_m"] if CASES[name][3] else 0.
        fields, solves = [], []
        for defect in (False,True):
            sys = mesh.system(n,defect=defect,clamp_r=clamp)
            build_done = time.perf_counter()
            guard(f"{name}, order {n} before solve")
            field, residual = fd.solve(sys,2*np.pi*frequencies,dt,loads,gather)
            pardiso = sys._pardiso
            solves.append(dict(defect=defect,dofs=sys.dofs,nnz=sys.K.nnz,residual=residual,
                               solve_seconds=time.perf_counter()-build_done,factor_nnz=pardiso.factor_nnz,
                               process_peak_rss=getattr(psutil.Process().memory_info(),"peak_wset",0)))
            fields.append(field)
            pardiso.release()
            del sys,pardiso
        values,diag = spectral_fit(modes,n,fields,fit1,fit2,len(z)*5-4)
        fd.atomic_savez(target,frequencies=frequencies,radial_edges=r,z_edges=z,dt=dt,clamp=clamp,
                        scatter=values,fit_diagnostic=diag,stats=json.dumps(solves),
                        wall_s=time.perf_counter()-start,mesh=json.dumps(mesh.info))
        print(f"  order {n:02d}: {time.perf_counter()-start:.1f} s; "
              f"max residual {max(s['residual'] for s in solves):.2e}",flush=True)
    print(f"{name} stage done after {time.perf_counter()-timing:.1f} s",flush=True)
    del mesh
    gc.collect()


def reconstruct(coeff, frequencies, orders, radius):
    waves = np.array([independent_k(float(f),T) for f in frequencies])[:,None]
    multiplicity = np.where(orders==0,1,2)
    incident = hankel2(1,waves[:,0]*(SOURCE-RECEIVER))
    factor = multiplicity*hankel2(orders,waves*(SOURCE+radius))*h2vp(orders,waves*(RECEIVER+radius))
    return coeff*factor/incident[:,None]


def read_case(name, directory):
    path = directory/name
    files = sorted(path.glob("order-[0-9][0-9].npz"))
    if not files:
        return None
    orders = np.array([int(f.stem[6:]) for f in files])
    records = []
    for file in files:
        with np.load(file) as result:
            records.append({k:result[k] for k in result.files})
    frequencies = records[0]["frequencies"]
    mesh = json.loads(str(records[0]["mesh"]))
    terms = [reconstruct(np.stack([r["scatter"][:,i] for r in records],axis=1),frequencies,orders,
                         mesh["recess"][0]) for i in (0,1)]
    c1,c2 = [x.sum(axis=1) for x in terms]
    significance = abs(terms[0]) >= .01*np.max(abs(terms[0]),axis=1,keepdims=True)
    diag = np.stack([r["fit_diagnostic"] for r in records],axis=1)
    return dict(orders=orders.tolist(),full_set=orders.tolist()==list(range(18)),frequencies_hz=frequencies.tolist(),
                mesh=mesh,clamps_m=[float(r["clamp"]) for r in records],
                walls_s=[float(r["wall_s"]) for r in records],solver_records=[json.loads(str(r["stats"])) for r in records],
                fit_diagnostic=diag.tolist(),
                worst_fit_diagnostics_contributing_orders=diag[significance].max(axis=(0,1)).tolist(),
                ratio=abs(c1).tolist(),annulus2=abs(c2).tolist(),complex_ratio=np.c_[c1.real,c1.imag].tolist(),
                order_terms=np.stack([terms[0].real,terms[0].imag],axis=2).tolist(),
                sum_absolute_order_terms=abs(terms[0]).sum(axis=1).tolist(),
                last_three_coherent=abs(terms[0][:,-3:].sum(axis=1)).tolist())


def complex_response(run):
    r = np.asarray(run["complex_ratio"])
    return r[:,0]+1j*r[:,1]


def staircase_grid():
    """Geometric sensitivity only. No reproduction of the unknown brick mask."""
    h = .0015
    radius = D/2000
    ix,iy = np.meshgrid(np.arange(-26,27),np.arange(-26,27),indexing="ij")
    result = []
    for dx,dy in ((0.,0.),(.25,0.),(.5,0.),(.25,.25),(.25,.5),(.5,.5)):
        x,y = h*(ix+dx),h*(iy+dy)
        keep = x*x+y*y < radius**2
        cross = keep & (abs(y)<=h/2)
        area = int(keep.sum())*h*h
        result.append(dict(grid_offset_cells=[dx,dy],cells=int(keep.sum()),area_mm2=area*1e6,
                           equal_area_diameter_mm=2000*math.sqrt(area/math.pi),
                           centerline_extent_mm=1000*(x[cross].max()-x[cross].min()+h)))
    focus = get_benchmark()[-1]["frequency_hz"]
    v = mode_velocity(focus,T,"S0",MAT)
    cache = ScatteringCache(D,T)
    for row in result:
        for field in ("equal_area_diameter_mm","centerline_extent_mm"):
            # Phase scale only: this does not reproduce stair faces, angular
            # mode coupling, or scattering from the pixelated model.
            delta_f = focus*v.group_m_s/v.phase_m_s*(row[field]-D)/D
            row[field+"_phase_proxy"] = dict(equivalent_frequency_shift_hz=delta_f,
                                              cached_R=cache.ratio(focus+delta_f,SOURCE,RECEIVER))
    return result


def mesh_volume_checks():
    result = {}
    for name in ("nominal","radial","thickness","combined","finer"):
        r0,d,r,z,*_ = mesh_geometry(name)
        ring = np.pi*np.diff(r*r)
        heights = np.diff(z)
        cells = ring[:,None]*heights[None,:]
        recess = ((r[:-1]+r[1:])/2 < r0)[:,None] & ((z[:-1]+z[1:])/2 < d)[None,:]
        measured = float(cells[recess].sum())
        exact = math.pi*r0*r0*d
        result[name] = dict(removed_elements=int(recess.sum()),removed_volume_m3=measured,
                            analytic_volume_m3=exact,relative_error=abs(measured/exact-1),
                            shortest_wall_element_m=float(np.diff(r)[np.argmin(abs((r[:-1]+r[1:])/2-r0))]),
                            shortest_floor_layer_m=float(heights.min()),min_cell_volume_m3=float(cells.min()))
    return result


def analytical_vs_bloch():
    checks = {}
    frequencies = [b["frequency_hz"] for b in get_benchmark()]
    nominal_dt = ScatteringCache(D,T).state["dt_s"]
    lam,mu = ax.lame(*ALUMINUM[:2])
    for name in ("nominal","combined","finer","half-dt"):
        _,_,_,z,_,_,_,_,_,h = mesh_geometry(name)
        cells = {kind:aw.cell(5,h,z,lam,mu,ALUMINUM[2],kind) for kind in ("lamb","sh")}
        rows = []
        for f in frequencies:
            mode = aw.ModeSet(cells,h,f,nominal_dt/CASES[name][4])
            kb = float(mode.k[mode.index("S0")].real)
            ka = independent_k(float(f),T)
            rows.append(dict(frequency_hz=f,bloch_rad_m=kb,analytical_rad_m=ka,
                             relative=abs(kb/ka-1),phase_over_longest_leg_rad=(kb-ka)*1.056))
        checks[name]=rows
    return checks


def bloch_transport(run,checks):
    terms = np.asarray(run["order_terms"])
    coeff_times_continuum = terms[:,:,0]+1j*terms[:,:,1]
    orders = np.asarray(run["orders"])
    source,receiver = SOURCE+D/2000,RECEIVER+D/2000

    def weight(k):
        k = np.array(k)[:,None]
        return hankel2(orders,k*source)*h2vp(orders,k*receiver)/hankel2(1,k*(SOURCE-RECEIVER))

    old = weight([x["analytical_rad_m"] for x in checks])
    new = weight([x["bloch_rad_m"] for x in checks])
    alt = (coeff_times_continuum*new/old).sum(axis=1)
    return dict(ratios=abs(alt).tolist(),delta_R=(abs(alt)-np.asarray(run["ratio"])).tolist())


def possible_sh_projection():
    """Bound the difference between pure S0 and an axial mid-plane point signal.

    Even on a symmetry line, angular SH waves can have a small radial
    component. Mid-plane sampling removes A0 axial displacement by parity.
    The relative coefficient and phase here use the archived modal convention.
    This is a nominal-mesh diagnostic, not a replica of the historical gate.
    """
    cache = ScatteringCache(D,T)
    n = cache.orders
    lam,mu = ax.lame(*ALUMINUM[:2])
    z = np.array([0,T/2,T])
    cells = {kind:aw.cell(5,.0015,z,lam,mu,ALUMINUM[2],kind) for kind in ("lamb","sh")}
    freqs = np.array([b["frequency_hz"] for b in get_benchmark()])
    raw = []
    for order in n:
        with np.load(cache.folder/f"n{order}.npz") as data:
            raw.append(data["T1"][:,2,0])
    out = []
    for f in freqs:
        modes = aw.ModeSet(cells,.0015,f,cache.state["dt_s"])
        i,j = [modes.index(mode) for mode in ("S0","SH0")]
        k_s,k_h = [float(modes.k[m].real) for m in (i,j)]
        rr = RECEIVER+D/2000
        radial_sh = -n*hankel2(n,k_h*rr)/(k_h*rr)
        src_factor = np.where(n==0,1,2)*hankel2(n,k_s*(SOURCE+D/2000))
        t = np.array([np.interp(f,cache.freqs[cache.sorted],a[cache.sorted].real)
                      +1j*np.interp(f,cache.freqs[cache.sorted],a[cache.sorted].imag) for a in raw])
        projection = modes.prof[j][5,1]/modes.prof[i][5,0]*math.sqrt(k_h/k_s)
        sh = projection*np.sum(src_factor*t*radial_sh)/hankel2(1,k_s*(SOURCE-RECEIVER))
        ts = np.array([np.interp(f,cache.freqs[cache.sorted],a[cache.sorted].real)
                       +1j*np.interp(f,cache.freqs[cache.sorted],a[cache.sorted].imag) for a in cache.t["T1"]])
        s = np.sum(src_factor*ts*h2vp(n,k_s*rr))/hankel2(1,k_s*(SOURCE-RECEIVER))
        out.append(dict(frequency_hz=f,pure_s0_R=abs(s),sh_radial_amplitude=abs(sh),
                        s0_plus_sh_R=abs(s+sh),delta_R=abs(s+sh)-abs(s)))
    return out


def verify_element():
    """Independent Cartesian strain energy on a cylindrical element wedge.

    Compare the harmonic assembly to angular integration of the 3D
    constitutive law. Also compare GLL to 12-point Gauss quadrature for
    a smooth field; that comparison pertains to one element, not the corner.
    """
    order = 5
    r0,r1,z0,z1 = .036,.0375,.0025,.005
    lam,mu = ax.lame(*ALUMINUM[:2])
    x,w,_ = ax.gll_rule(order)
    theta = np.arange(64)*2*np.pi/64
    basis = np.stack([np.cos(theta),np.sin(theta),np.zeros_like(theta)],axis=1)
    tangent = np.stack([-np.sin(theta),np.cos(theta),np.zeros_like(theta)],axis=1)
    normal = np.broadcast_to([0.,0.,1.],basis.shape)
    orientation = np.stack([basis,tangent,normal],axis=2)
    rr,zz = np.meshgrid(r0+(x+1)*(r1-r0)/2,z0+(x+1)*(z1-z0)/2,indexing="ij")
    smooth = np.stack([np.cos(220*(rr-r0))*(1+zz/T),np.sin(190*(rr-r0))+.2*zz/T,.3*np.cos(250*(rr-r0))],
                      axis=-1)
    rng = np.random.default_rng(721)
    k00,k01,k11,mass = ax.element_matrices(r0,r1,z0,z1,axis=False,lam=lam,mu=mu,order=order)

    def quadrature(n,nodal,q,v):
        polynomial = np.polynomial.legendre.legvander(x,order)
        restore = np.linalg.inv(polynomial)
        shape = np.polynomial.legendre.legvander(q,order)@restore
        deriv = np.column_stack([np.polynomial.legendre.legval(q,np.polynomial.legendre.legder(c))
                                 if j else np.zeros_like(q) for j,c in enumerate(np.eye(order+1))])@restore
        u = np.einsum("ai,bj,ijc->abc",shape,shape,nodal)
        ur = np.einsum("ai,bj,ijc->abc",deriv,shape,nodal)*2/(r1-r0)
        uz = np.einsum("ai,bj,ijc->abc",shape,deriv,nodal)*2/(z1-z0)
        c,s = np.cos(n*theta),np.sin(n*theta)
        modes = np.stack([c,s if n else c,c],axis=1)
        derivative_modes = n*np.stack([-s,c,-s],axis=1)
        values = u[:,:,None,:]*modes
        theta_derivative = u[:,:,None,:]*derivative_modes
        # Derivatives of e_r and e_theta contribute to the Cartesian gradient.
        theta_derivative[...,0] -= values[...,1]
        theta_derivative[...,1] += values[...,0]
        radii = r0+(q+1)*(r1-r0)/2
        gradient = np.stack([ur[:,:,None,:]*modes,theta_derivative/radii[:,None,None,None],
                             uz[:,:,None,:]*modes],axis=-1)
        cartesian = orientation[None,None]@gradient@orientation[None,None].swapaxes(-2,-1)
        strain = (cartesian+cartesian.swapaxes(-1,-2))/2
        energy = lam*np.trace(strain,axis1=-2,axis2=-1)**2+2*mu*np.sum(strain**2,axis=(-2,-1))
        factor = (2 if n else 1)*np.outer(v*radii,v)*(r1-r0)*(z1-z0)/4
        return float(np.sum(factor*energy.mean(axis=2))),float(np.sum(factor*np.sum(values**2,axis=-1).mean(axis=2)))

    output = []
    gauss_x,gauss_w = np.polynomial.legendre.leggauss(12)
    for n in (0,1,5,12):
        nodal = rng.normal(size=smooth.shape)
        matrix = k00+n*k01+n*n*k11
        energy = float(nodal.ravel()@matrix@nodal.ravel())
        gll_energy,gll_mass = quadrature(n,nodal,x,w)
        smooth_gll,smooth_mass = quadrature(n,smooth,x,w)
        smooth_gauss,gauss_mass = quadrature(n,smooth,gauss_x,gauss_w)
        output.append(dict(order=n,cartesian_same_quadrature_rel=abs(energy/gll_energy-1),
                           diagonal_mass_same_quadrature_rel=abs(float(np.dot(mass,np.sum(nodal.reshape(-1,3)**2,axis=1)))/gll_mass-1),
                           smooth_energy_gauss_vs_gll_rel=abs(smooth_gll/smooth_gauss-1),
                           smooth_mass_gauss_vs_gll_rel=abs(smooth_mass/gauss_mass-1)))
    return output


def brick_dispersion_proxy():
    """Spatial dispersion of a conventional fully integrated Q1 strip.

    The historical solver's element formulation / integration is not
    established. This is a sensitivity to plausible low-order discretization,
    without a defect or receiver fit.
    """
    lam,mu = ax.lame(*ALUMINUM[:2])
    elastic = np.array([[lam+2*mu,lam,0],[lam,lam+2*mu,0],[0,0,mu]])
    rho = ALUMINUM[2]
    h,hz = .0015,.0025
    g = 1/math.sqrt(3)
    K = np.zeros((8,8))
    M = np.zeros((8,8))
    nodes = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    for xi in (-g,g):
        for zi in (-g,g):
            a,b = nodes.T
            shape = .25*(1+a*xi)*(1+b*zi)
            dx = .5/h*a*(1+b*zi)
            dz = .5/hz*b*(1+a*xi)
            B = np.zeros((3,8))
            B[0,0::2],B[1,1::2],B[2,0::2],B[2,1::2] = dx,dz,dz,dx
            K += h*hz/4*(B.T@elastic@B)
            M += rho*h*hz/4*np.kron(np.outer(shape,shape),np.eye(2))

    rows = []
    for layers in (1,2):
        section = 2*(layers+1)
        stiffness,mass = np.zeros((2*section,2*section)),np.zeros((2*section,2*section))
        for layer in range(layers):
            elem = np.r_[np.arange(2*layer,2*layer+4),section+np.arange(2*layer,2*layer+4)]
            stiffness[np.ix_(elem,elem)] += K
            mass[np.ix_(elem,elem)] += M
        for k in ("S0","A0"):
            signs = [1,-1] if k=="S0" else [-1,1]
            span = []
            for iz in range((layers+2)//2):
                for component,sign in enumerate(signs):
                    iz2 = layers-iz
                    if iz2 == iz and sign==-1:
                        continue
                    v = np.zeros(section)
                    v[2*iz+component] = 1
                    v[2*iz2+component] = sign
                    span.append(v/np.linalg.norm(v))
            transform = np.array(span).T
            for entry in get_benchmark():
                f = entry["frequency_hz"]
                exact = wavenumber_rad_m(f,layers*hz,k,MAT)
                for scheme, m in (("consistent",mass),("row-lumped",np.diag(mass.sum(axis=1)))):
                    A = stiffness-(2*np.pi*f)**2*m
                    D0 = A[:section,:section] + A[section:,section:]
                    D1 = A[:section,section:]

                    def det(wave):
                        q = np.exp(-1j*wave*h)
                        small = transform.T@(D0 + q*D1 + q.conjugate()*D1.T)@transform
                        return float(np.linalg.det(small).real)

                    grid = np.linspace(.7*exact,1.6*exact,100)
                    roots = [brentq(det,a,b) for a,b in zip(grid[:-1],grid[1:]) if det(a)*det(b)<0]
                    if len(roots)!=1:
                        raise ArithmeticError(f"Ambiguous Q1 {k} root: {len(roots)} at {f:.1f} Hz")
                    numerical = roots[0]
                    rows.append(dict(thickness_mm=layers*2.5,mode=k,mass=scheme,frequency_hz=f,
                                     continuum_k=exact,q1_k=numerical,relative_k_error=numerical/exact-1,
                                     phase_delta_over_72mm_roundtrip_deg=math.degrees((numerical-exact)*.144)))
    return rows


def analyze(runs, benchmark):
    result = dict(staircase_geometry=staircase_grid(),mesh_volume=mesh_volume_checks(),analytical_bloch=analytical_vs_bloch(),
                  independent_element=verify_element(),possible_sh_projection=possible_sh_projection(),
                  brick_dispersion_proxy=brick_dispersion_proxy())
    table = ScatteringCache(D,T)
    trough = minimize_scalar(lambda f:table.ratio(float(f),SOURCE,RECEIVER),
                             bounds=(184_000,194_000),method="bounded")
    result["nominal_cached_trough"] = dict(frequency_hz=float(trough.x),ratio=float(trough.fun),
                                           band_hz=[184_000,194_000])
    result["bloch_transport"] = {name:bloch_transport(runs[name],rows)
                                  for name,rows in result["analytical_bloch"].items() if name in runs}
    if not all(k in runs for k in REFINEMENT_CASES):
        return result
    a,b,c,d,e = [complex_response(runs[k]) for k in REFINEMENT_CASES]
    records = []
    for row,ca,cb,cc,cd,ce in zip(benchmark,a,b,c,d,e):
        inc1,inc2 = cd-ca,ce-cd
        nonzero = abs(inc1)>0 and abs(inc2)>0
        beta = math.log2(abs(inc1)/abs(inc2)) if nonzero else None
        direction = float((inc1.conjugate()*inc2).real/(abs(inc1)*abs(inc2))) if nonzero else None
        # A projection is useful only where increments decrease and their
        # directions are sufficiently aligned. This is not an error bound.
        extrap = ce+inc2/(2**beta-1) if nonzero and beta>.1 and direction>.8 else None
        records.append(dict(frequency_hz=row["frequency_hz"],radial_delta_R=abs(cb)-abs(ca),
                            thickness_delta_R=abs(cc)-abs(ca),combined_delta_R=abs(cd)-abs(ca),
                            finer_delta_R=abs(ce)-abs(cd),interaction_abs_complex=abs(cd-cb-cc+ca),
                            coarse_to_combined_abs_complex=abs(inc1),combined_to_finer_abs_complex=abs(inc2),
                            apparent_beta=beta,increment_direction_cosine=direction,
                            extrapolated_ratio=abs(extrap) if extrap is not None else None,
                            extrapolation_abs_complex_delta=abs(extrap-ce) if extrap is not None else None))
    result["convergence"]=records
    if "nominal" in runs:
        ref = complex_response(runs["nominal"])
        result["sensitivity"] = {k:dict(delta_R=(abs(complex_response(v))-abs(ref)).tolist(),
                                           abs_complex_delta=abs(complex_response(v)-ref).tolist())
                                    for k,v in runs.items() if k in ("unclamped","long-layer","half-dt","chord-proxy")}
    return result


def plot(report,runs,benchmark,findings):
    if "convergence" not in findings:
        return
    from matplotlib import pyplot as plt

    f = np.array([r["frequency_hz"]/1000 for r in benchmark])
    ref = np.array([r["reference"] for r in benchmark])
    x = np.arange(len(f))
    fig,axes = plt.subplots(2,1,figsize=(10,7),layout="constrained",sharex=True)
    styles = dict(nominal=("#4e6881","o"),radial=("#8d735c","v"),thickness=("#78a18b","^"),
                  combined=("#277d80","s"),finer=("#094c56","D"))
    axes[0].scatter(x,ref,facecolor="white",edgecolor="#ad512d",marker="o",s=85,label="Diligent FE",zorder=6)
    for name,(color,marker) in styles.items():
        y = np.asarray(runs[name]["ratio"])
        axes[0].plot(x,y,marker=marker,color=color,ms=4,label=name.capitalize())
        axes[1].plot(x,100*(y/ref-1),marker=marker,color=color,ms=4,label=name.capitalize())
    tol = 100*np.array([r["tolerance"] for r in benchmark])
    axes[1].bar(x,2*tol,bottom=-tol,width=.54,color="#e3ebea",label="Original tolerance")
    for ax_ in axes:
        ax_.grid(axis="y",alpha=.25)
    axes[0].set(ylabel="S0 reflection amplitude ratio")
    axes[0].legend(ncol=3,frameon=False)
    axes[1].set(xticks=x,xticklabels=[f"{y:.2f}" for y in f],xlabel="Inferred frequency (kHz)",
                ylabel="Signed difference from Diligent (%)")
    axes[1].legend(handles=[axes[1].containers[0]],labels=["Original tolerance"],loc="lower left",frameon=False)
    fig.savefig(report/"reflection-refinement.png",dpi=180)
    plt.close(fig)

    focus = len(f)-1
    fig,axes = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    names = ("nominal","combined","finer")
    ratios = [runs[k]["ratio"][focus] for k in names]
    axes[0].plot([0,1,2],ratios,"o-",color="#146075",label="TRAXIS sharp circle")
    axes[0].axhline(ref[focus],color="#ad512d",ls="--",label="Diligent FE")
    axes[0].set(xticks=[0,1,2],xticklabels=["Nominal","Both refined","Finer"],
                ylabel="S0 reflection amplitude ratio",title=f"{f[focus]:.2f} kHz")
    axes[0].legend(frameon=False)
    for name in names:
        terms = np.asarray(runs[name]["order_terms"])[focus]
        walk = np.vstack((np.zeros(2),np.cumsum(terms,axis=0)))
        axes[1].plot(walk[:,0],walk[:,1],".-",label=name.capitalize())
        axes[1].plot(walk[-1,0],walk[-1,1],"*",ms=9)
    axes[1].set(xlabel="Real component of normalized reflection",ylabel="Imaginary component",
                title="Coherent sum of orders 0–17")
    axes[1].legend(frameon=False,fontsize=8)
    for ax_ in axes:
        ax_.grid(alpha=.25)
    fig.savefig(report/"187khz-cancellation.png",dpi=180)
    plt.close(fig)

    fig,ax_ = plt.subplots(figsize=(8.2,4.5),layout="constrained")
    fs = np.linspace(181_000,200_000,301)
    cache = ScatteringCache(D,T)
    ax_.plot(fs/1000,[cache.ratio(float(v),SOURCE,RECEIVER) for v in fs],color="#146075",
             label="Archived D72 spectrum, interpolated")
    all_rows = json.loads(AUDIT.read_text())["fe"]["reconstructed"]
    shown = [r for r in all_rows if r["frequency_hz"] >= fs.min()]
    scored = [r for r in shown if r["status"] in ("PASS","FAIL")]
    unscored = [r for r in shown if r["status"] not in ("PASS","FAIL")]
    ax_.scatter([r["frequency_hz"]/1000 for r in scored],[r["reference"] for r in scored],
                facecolors="white",edgecolors="#ad512d",s=70,label="Diligent judged marker")
    ax_.scatter([r["frequency_hz"]/1000 for r in unscored],[r["reference"] for r in unscored],
                facecolors="white",edgecolors="#898989",s=50,label="Diligent markers below judging floor")
    for name,marker,col,label in (("finer","D","#094c56","Finest D72 mesh"),
                                  ("chord-proxy","s","#87619b","70.5 mm circular sensitivity")):
        if name in runs:
            ax_.scatter(f[focus],runs[name]["ratio"][focus],marker=marker,color=col,label=label,zorder=5)
    ax_.set(xlabel="Inferred frequency (kHz)",ylabel="S0 reflection amplitude ratio",xlim=(181,200),
            title="Location of the nominal cancellation trough")
    ax_.legend(frameon=False,fontsize=8)
    ax_.grid(alpha=.24)
    fig.savefig(report/"trough-near-188khz.png",dpi=180)
    plt.close(fig)


def collect(directory, report):
    benchmark = get_benchmark()
    report.mkdir(parents=True,exist_ok=True)
    runs = {}
    for name in CASES:
        d = read_case(name,directory)
        if not d or not d["full_set"]:
            continue
        role = "refinement" if name in REFINEMENT_CASES else "diagnostic"
        rows = []
        for entry,pred in zip(benchmark,d["ratio"]):
            ref,tol = entry["reference"],entry["tolerance"]
            rows.append(dict(frequency_hz=entry["frequency_hz"],reference=ref,prediction=pred,
                             previous_cached_prediction=entry["prediction"],
                             signed_relative_pct=100*(pred/ref-1),tolerance=tol,
                             status=verdict(pred,ref,tol,.0034/tol)))
        d.update(role=role,rows=rows,summary=metrics(rows))
        runs[name]=d
        print(name,d["summary"],flush=True)
    findings = analyze(runs,benchmark)
    with AUDIT.open("rb") as source:
        audit_hash = hashlib.file_digest(source,"sha256").hexdigest()
    fd.atomic_text(report/"refinement.json",json.dumps(dict(benchmark_audit_sha256=audit_hash,
                                                          benchmark=benchmark,runs=runs,analysis=findings),
                                                     indent=2,allow_nan=False))
    with (report/"reflection-ratios.csv").open("w",newline="",encoding="utf-8") as stream:
        fields = ["mesh", "role", "frequency_hz", "reference", "previous_cached_prediction", "prediction",
                  "signed_relative_pct", "tolerance", "status"]
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for k,run in runs.items():
            writer.writerows(dict(mesh=k,role=run["role"],**row) for row in run["rows"])
    plot(report,runs,benchmark,findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",nargs="*",choices=None)
    parser.add_argument("--out",type=Path,default=OUTPUT)
    parser.add_argument("--report",type=Path,default=REPORT)
    parser.add_argument("--orders",default=",".join(map(str,range(18))))
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    orders = [int(n) for n in args.orders.split(",")]
    if not all(n in range(18) for n in orders) or args.threads not in range(1,9):
        parser.error("Use existing orders 0–17 and 1–8 PARDISO threads")
    for case in args.cases:
        run_case(case,args.out,orders,args.threads)
    collect(args.out,args.report)


if __name__ == "__main__":
    main()
