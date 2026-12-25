"""The one data folder: maps, tables, walls, fits, plates, refused plates, logs. No other place outside this repository is read or written by the run.

  maps/thin_P1, thin_P2     healthy maps and records        walls/ fits/ shared/     built once, with checksums       plates/ refused/ run/   results and log
  tables/fits, material, scattering, CW.npy                 reference/  test/        3 sample plates; test folder     manifest.json           sizes and checksums of the delivered files

Set by   python plates510.py setup --data "<folder>"   (stored in dataset510/local.cfg), or by the environment variable TRAXIS_DATA. Any drive, spaces allowed.
"""
import configparser
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; KIT = ROOT/'dataset510'; CFG = KIT/'local.cfg'; RES = ROOT/'docs/research-results/dsm/dataset_prep'


def folder():
    if os.environ.get('TRAXIS_DATA'): return Path(os.environ['TRAXIS_DATA'])
    c = configparser.ConfigParser(interpolation=None); c.read(CFG, encoding='utf-8'); return Path(c.get('dataset', 'data', fallback=str(ROOT/'data')))


def commit():
    """Commit of this repository, read from its own files (no git program needed); 'unknown' for a copy without them."""
    try:
        g = ROOT/'.git'; g = g if g.is_dir() else (ROOT/g.read_text(encoding='utf-8').split('gitdir:')[1].strip()); h = (g/'HEAD').read_text(encoding='utf-8').strip()
        if not h.startswith('ref: '): return h
        base = (g/(g/'commondir').read_text(encoding='utf-8').strip()) if (g/'commondir').exists() else g; r = h[5:]
        for d in (g, base):
            if (d/r).exists(): return (d/r).read_text(encoding='utf-8').strip()
        return next(l.split()[0] for l in (base/'packed-refs').read_text(encoding='utf-8').splitlines() if l.endswith(' '+r))
    except (OSError, IndexError, StopIteration): return 'unknown'


DATA = folder(); MAPS = DATA/'maps'; TABLES = DATA/'tables'
