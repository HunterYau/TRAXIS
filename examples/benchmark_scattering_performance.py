"""Bounded rounded-recess pilots. Each invocation runs one angular order.

Run from the dataset worktree. See docs/scattering-table-performance.md.
All generated order files stay in a separate research output directory.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import psutil

from examples import dataset_step2_fillet as fillet
from traxis import axisym_fd as fd
from traxis import axisym_harmonic as ax
from traxis import scattering_table_performance as perf


ROOT = Path("outputs/dataset-step2/scattering-performance")


def fixed_grid_mesh(diameter, depth, level, radius, outer=0):
    """A common undeformed grid for a bounded family of physical fillet radii."""
    anchor = fillet.RHO_F
    if not .5*anchor <= radius <= 1.5*anchor:
        raise ValueError("Fixed-grid pilot supports radii from 0.125 to 0.375 mm")
    mesh = study_mesh(diameter, depth, level, anchor, outer)
    r, d = mesh.recess
    mapped = mesh.points.copy()
    # Redistribute the nodes along the straight wall and floor and inside the
    # material. The arc endpoints land at the same radius as the native mesh.
    for axis, corner, edges in ((0,r,mesh.r_edges), (1,d,mesh.z_edges)):
        shoulder = edges[edges < corner-anchor-1e-12][-1]
        knots = [shoulder, corner-anchor, corner]
        values = [shoulder, corner-radius, corner]
        if values[1] <= shoulder:
            raise ValueError("Radius overlaps fixed transition")
        original = mesh.points[:,axis]
        inside = (original >= shoulder) & (original <= corner)
        transverse = abs(mesh.points[inside,1-axis]-(d if axis == 0 else r))
        taper = np.minimum(transverse/(2*fillet.LB),1)
        weight = (1-taper)**3*(1+3*taper)
        mapped[inside,axis] += weight*(np.interp(original[inside],knots,values)-original[inside])
    mesh.points_def = fillet.fillet_map(mapped, r, d, radius)
    mesh.moved_el = (mesh.points_def != mesh.points).any(axis=1)[mesh.elements].any(axis=1) & ~mesh.recess_el
    mesh.info["rho_m"] = radius
    return mesh


def study_mesh(diameter, depth, level, radius, outer):
    if outer == 0:
        return fillet.fillet_mesh(diameter,depth,radius,level)
    r, d, radial, vertical, _, _, _, layer_start = fillet.fillet_edges(diameter,depth,radius,level)
    edge = int(np.searchsorted(radial,layer_start+outer/1000))
    radial = np.r_[radial[:edge],radial[edge:-1:2],radial[-1]]
    mesh = ax.build(radial,vertical,recess=(r,d),layer_start=layer_start,layer_m=fillet.LAYER)
    mesh.__class__ = fillet.FilletMesh
    mesh.points_def = fillet.fillet_map(mesh.points,r,d,radius)
    mesh.moved_el = (mesh.points_def != mesh.points).any(axis=1)[mesh.elements].any(axis=1) & ~mesh.recess_el
    return mesh


def prepare(diameter, depth, level, radius, kernel, grid, outer):
    start = time.perf_counter()
    if grid == "native":
        mesh = study_mesh(diameter, depth, level, radius, outer)
    else:
        mesh = fixed_grid_mesh(diameter, depth, level, radius, outer)
    if kernel == "baseline":
        weights = None
    else:
        weights = perf.flat_weights
    return mesh, weights, time.perf_counter()-start


def solve_job(config, order, defect, clamp, freqs, loads, gather):
    start = time.perf_counter()
    cpu = time.process_time()
    fallbacks_before = dict(fd.STATS)
    refinements_before = fillet.REFINED[0]
    mesh, _, mesh_s = prepare(*config[:7])
    kernel, ordering, factor_mode = config[4], config[7], config[8]
    if kernel == "fast":
        system = perf.assemble_order(mesh, order, defect=defect, clamp_r=clamp,
                                     curved_element=fillet.curved_element_matrices)
    else:
        system = mesh.system(order, defect=defect, clamp_r=clamp)
    mesh._cache.clear()
    assembly_s = time.perf_counter()-start-mesh_s
    solver = perf.TimedPardiso(system.K, ordering, factor_mode)
    system._pardiso = solver
    try:
        data, residual = fillet.solve_refined(
            system, 2*np.pi*freqs, fillet.DT_FIX, loads, gather,
            residual_vector=perf.residual_real if kernel in ("residual", "fast") else None)
        factors = dict(solver.mem_kb)
        factor_nnz = solver.factor_nnz
    finally:
        solver.release()
    mem = psutil.Process().memory_info()
    return data, dict(
        defect=defect, wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu,
        mesh_s=mesh_s, assembly_s=assembly_s, dofs=system.dofs, nnz=system.K.nnz,
        phases=solver.phase_seconds, calls=solver.phase_calls, factor_memory_kib=factors,
        factor_nnz=factor_nnz, n_freq=len(freqs), residual=residual, peak_rss=getattr(mem,"peak_wset",mem.rss),
        peak_commit=getattr(mem,"peak_pagefile",0), refinements=fillet.REFINED[0]-refinements_before,
        fallbacks={k: fd.STATS[k]-v for k,v in fallbacks_before.items()})


def collect(shape, order, healthy, defect):
    fit_len = len(shape.gfit)
    fields = {"healthy":healthy[:,:fit_len,:6], "defect":defect[:,:fit_len,:6]}
    result = shape.split_fd(order, fields, shape.dt)
    for key, output in (("rec_h",healthy),("rec_d",defect)):
        n = len(shape.freqs)
        u = np.einsum("qj,mjc->mqc",shape.Wr,output[:,fit_len:,6].reshape(n,len(shape.rnodes),3))
        result[key] = np.stack([
            np.stack(ax.cartesian(u[:,j,0],u[:,j,1],u[:,j,2],shape.th[j],order),axis=-1)
            for j in range(len(shape.rnames))],axis=1)
    return result


def healthy_cache_key(shape, config, order, clamp, loads):
    """The defect radius is absent. All data defining the healthy solve are included."""
    digest = hashlib.sha256()
    engine = (fillet, ax, fd, perf, perf.pm)
    for module in engine:
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    dll = Path(perf.pm.lib()._name).resolve(strict=True)
    stamp = dll.stat()
    digest.update(repr((str(dll),stamp.st_size,stamp.st_mtime_ns)).encode())
    digest.update(repr((np.__version__,config[4:],shape.dt,order,clamp)).encode())
    for array in (shape.mesh.points, shape.mesh.elements, shape.mesh.eta_node,
                  shape.mesh.lam,shape.mesh.mu,shape.mesh.rho,shape.freqs,loads,shape.gather):
        a = np.ascontiguousarray(array)
        digest.update(repr((a.shape,a.dtype.str)).encode())
        digest.update(a.view(np.uint8))
    return digest.hexdigest()


def cache_healthy(path, values):
    """An interrupted or concurrent writer cannot expose a partial archive."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as stream:
        temp = Path(stream.name)
        np.savez(stream,values=values,key=path.stem)
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def run(args):
    if not 1 <= args.workers <= 6 or not 1 <= args.threads <= 8:
        raise ValueError("Select 1–6 workers and 1–8 threads")
    if args.workers*args.threads > 12:
        raise ValueError("Pilot thread limit is 12 physical cores")
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    path = ROOT/f"{args.name}.npz"
    if path.exists():
        raise FileExistsError(path)
    if not args.name.replace("-","").replace("_","").isalnum():
        raise ValueError("Use a simple output name")
    if args.freq == "study":
        freq = fillet.FREQS_C
    elif args.freq == "short":
        # Band endpoints, low-frequency ill-conditioning and high-frequency mode openings.
        freq = fillet.BINS[[0,13,26,59,116,161,206,251,280,300,330,362,386,395,402,403]]
    else:
        if not 12 <= args.stride <= 60:
            raise ValueError("Choose a bounded sample count")
        freq = fillet.BINS[np.unique(np.r_[np.arange(0,len(fillet.BINS),args.stride),len(fillet.BINS)-1])]
    config = (args.diameter,args.depth,args.level,args.radius/1000,args.kernel,args.grid,
              args.outer_coarsen_after_mm,args.ordering,args.factor_mode)
    t0 = time.perf_counter()
    mesh, weights, _ = prepare(*config[:7])
    # Peak reservations measured by the historic study, plus margin for the parent and OS.
    estimated_rss = ({1:1.70e9,2:2.5e9,3:3.5e9} if args.kernel == "fast"
                     else {1:2.55e9,2:3.7e9,3:5.4e9})[args.level]
    if psutil.virtual_memory().available < args.workers*estimated_rss+0.65e9:
        raise MemoryError("Insufficient physical headroom for the requested layout")
    fd.swap_check("pilot preflight")
    shape = fillet.StudyShape("fillet",args.diameter,args.depth,args.level,freqs=freq,
                             rho=config[3],mesh=mesh,load_weights=weights)
    loads = shape.load(args.order)
    clamp = fillet.clamp_radii(args.diameter,args.depth,[args.order])[args.order]
    start = time.perf_counter()
    cache_path = None
    healthy = None
    if args.share_healthy:
        if args.grid != "fixed":
            raise ValueError("Shared healthy fields require the fixed grid")
        key = healthy_cache_key(shape,config,args.order,clamp,loads)
        cache_path = ROOT/"healthy"/(key+".npz")
        if cache_path.exists():
            with np.load(cache_path,allow_pickle=False) as saved:
                healthy = saved["values"]
                expected = (len(freq),len(shape.gather),loads.shape[1])
                if str(saved["key"]) != key or healthy.shape != expected or not np.isfinite(healthy).all():
                    raise ValueError("Invalid healthy field checkpoint")
    cache_hit = healthy is not None
    jobs = []
    for defect in ((True,) if cache_hit else (False,True)):
        groups = args.workers if cache_hit else max(1,(args.workers+1)//2)
        chunks = np.array_split(freq,min(len(freq),groups))
        jobs.extend((config,args.order,defect,clamp,part,loads,shape.gather) for part in chunks)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=fd._init,
                             initargs=("pardiso",args.threads)) as pool:
        results = list(pool.map(solve_star,jobs))
    solved = time.perf_counter()
    nh = 0 if cache_hit else len(results)//2
    if not cache_hit:
        healthy = np.concatenate([a for a,_ in results[:nh]])
        if cache_path is not None:
            cache_healthy(cache_path,healthy)
    defect = np.concatenate([a for a,_ in results[nh:]])
    result = collect(shape,args.order,healthy,defect)
    metadata = dict(**vars(args),dt=fillet.DT_FIX,clamp=clamp,setup_s=start-t0,
                    solve_s=solved-start,post_s=time.perf_counter()-solved,
                    reused_healthy=cache_hit,jobs=[m for _,m in results])
    ROOT.mkdir(parents=True,exist_ok=True)
    fd.atomic_savez(path,**result,stats=json.dumps(metadata))
    print(json.dumps(metadata),flush=True)


def solve_star(args):
    return solve_job(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--diameter",type=float,default=30)
    parser.add_argument("--depth",type=float,default=1.5)
    parser.add_argument("--level",type=int,choices=[1,2,3],default=1)
    parser.add_argument("--radius",type=float,default=.25)
    parser.add_argument("--order",type=int,default=8)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--ordering",type=int,choices=[2,3],default=2)
    parser.add_argument("--factor-mode",type=int,choices=[0,1],default=0)
    parser.add_argument("--kernel",choices=["baseline","residual","fast"],default="fast")
    parser.add_argument("--grid",choices=["native","fixed"],default="native")
    parser.add_argument("--share-healthy",action="store_true")
    parser.add_argument("--outer-coarsen-after-mm",type=int,choices=[0,50,150,300],default=0)
    parser.add_argument("--freq",choices=["short","study","stride"],default="short")
    parser.add_argument("--stride",type=int,default=24)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
