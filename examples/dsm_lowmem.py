"""Plate set-up with a small RAM peak. The arrays and their values are those of dsm_plate / recess_slab.geometry; only where they are kept changes:
mesh arrays, inverse Jacobians and volumes live in temporary files (memory mapped), and the geometry is computed once instead of twice.
"""
import contextlib
import ctypes
import gc
import shutil
from pathlib import Path

import numpy as np


def trim():
    """Give file-backed and idle pages back to the system."""
    gc.collect(); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessWorkingSetSize(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t(-1), ctypes.c_size_t(-1))


def to_disk(a, path): np.save(path, a); return np.load(path, mmap_mode='r')


def spill(mesh, folder):
    """Mesh arrays -> read-only memory maps."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for n in ('X', 'points', 'elements'): a = getattr(mesh, n); setattr(mesh, n, None); setattr(mesh, n, to_disk(a, folder/f'{n}.npy')); del a
    trim(); return mesh


@contextlib.contextmanager
def geometry_on_disk(folder):
    """recess_slab.geometry with the same arithmetic per chunk of 2000 elements, results in files; the second call of the same mesh reuses them."""
    from traxis import recess_slab as rs
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); real = rs.geometry; memo = {}

    def geometry(mesh, subset=None, chunk=2000):
        keep = np.ones(len(mesh.X), bool) if subset is None else np.asarray(subset, bool); h = (id(mesh), keep.tobytes())
        if h not in memo:
            idx = np.flatnonzero(keep); ne = len(idx); n = mesh.X.shape[1]; t = len(memo); fi, fv = folder/f'inv{t}.npy', folder/f'vol{t}.npy'
            inv = np.lib.format.open_memmap(fi, 'w+', float, (ne, n, 3, 3)); vol = np.lib.format.open_memmap(fv, 'w+', float, (ne, n)); dm, hm, ra = np.inf, np.inf, 0.
            for a in range(0, ne, chunk):
                i = idx[a:a+chunk]; sub = type(mesh)(order=mesh.order, X=np.asarray(mesh.X[i])); x, v, d, e, r = real(sub); inv[a:a+chunk] = x; vol[a:a+chunk] = v; dm, hm, ra = min(dm, d), min(hm, e), max(ra, r)
                if a % (10*chunk) == 0: inv.flush(); vol.flush(); trim()
            inv.flush(); vol.flush(); del inv, vol; trim(); memo[h] = (fi, fv, dm, hm, ra)
        fi, fv, dm, hm, ra = memo[h]; return np.load(fi, mmap_mode='r'), np.load(fv, mmap_mode='r'), dm, hm, ra
    rs.geometry = geometry
    try: yield
    finally: rs.geometry = real; trim()


def clean(folder): gc.collect(); shutil.rmtree(folder, ignore_errors=True)
