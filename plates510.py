"""The 510 plates of the dataset: one command file for Windows and Linux (x86-64; there python3.12 instead of py -3.12), needs only Python 3.12 (64 bit) to begin with. See dataset510/README.md.

  py -3.12 plates510.py setup --data "X:\\folder with the data package"
  py -3.12 plates510.py check
  py -3.12 plates510.py test
  py -3.12 plates510.py run [--workers N]      the same command continues an interrupted run
  py -3.12 plates510.py status | verify | stop
"""
import argparse
import configparser
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent; KIT = ROOT/'dataset510'; VENV = KIT/'venv'; PY = VENV/('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python'); CFG = KIT/'local.cfg'


def config(data=None):
    """Data folder; with `data` it is stored first."""
    c = configparser.ConfigParser(interpolation=None)
    if data:
        p = Path(data.strip().strip('"')).resolve()
        if not (p/'manifest.json').is_file(): sys.exit(f'{p}: no manifest.json there. Give the folder of the data package.')
        c['dataset'] = {'data': str(p)}
        with open(CFG, 'w', encoding='utf-8') as f: c.write(f)
    c.read(CFG, encoding='utf-8'); return c.get('dataset', 'data', fallback=None)


def call(*a, env=None):
    """Runs the program in this folder; Ctrl+C goes to it, and its own ending is waited for."""
    e = {k: v for k, v in os.environ.items() if k.upper() not in ('PYTHONPATH', 'PYTHONHOME', 'TRAXIS_DATA') and not k.upper().startswith('PIP_')}; e.update(PYTHONNOUSERSITE='1', PYTHONUTF8='1', **(env or {})); p = subprocess.Popen([str(x) for x in a], cwd=ROOT, env=e)
    while True:
        try: return p.wait()
        except KeyboardInterrupt: pass


def install():
    """Own Python environment in dataset510/venv with the exact versions of dataset510/requirements-lock.txt (checksums included)."""
    if not (sys.platform == 'win32' or sys.platform == 'linux' and platform.machine() == 'x86_64') or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32: sys.exit(f'needs 64-bit Python 3.12 on Windows or Linux x86-64; this is {sys.version} on {sys.platform} {platform.machine()}')
    if not PY.exists() and call(sys.executable, '-m', 'venv', VENV):
        uv = shutil.which('uv') if sys.platform == 'linux' else None; shutil.rmtree(VENV, ignore_errors=True)                # Linux without ensurepip (python3-venv not installed): uv
        if not uv or call(uv, 'venv', '--seed', '--python', sys.executable, VENV): sys.exit('could not make the Python environment')
    t = VENV/'tmp'; t.mkdir(exist_ok=True)
    if call(PY, '-m', 'pip', 'install', '--isolated', '--no-cache-dir', '--disable-pip-version-check', '--only-binary', ':all:', '--no-deps', '--require-hashes', '-r', KIT/'requirements-lock.txt', env=dict(TEMP=str(t), TMP=str(t), TMPDIR=str(t))): sys.exit('setup FAILED: packages could not be installed (internet connection?)')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('command', choices=('setup', 'check', 'test', 'run', 'status', 'verify', 'stop')); a.add_argument('--data', help='data folder; stored for the next commands'); a.add_argument('--workers', type=int, help='run: fewer workers than the check found safe'); a = a.parse_args(); d = config(a.data)
    if not d: sys.exit('Give the data folder once: py -3.12 plates510.py setup --data "X:\\folder"')
    if not Path(d, 'manifest.json').is_file(): sys.exit(f'{d}: no manifest.json there. Other drive letter? Give the folder again with --data.')
    if a.workers is not None and a.workers < 1: sys.exit('--workers: at least 1')
    if a.command == 'setup': install()
    elif not PY.exists(): sys.exit('Run setup first.')
    m = 'examples.dsm_first500_kit' if a.command in ('setup', 'check', 'test') else 'examples.dsm_first500_run'; sys.exit(call(PY, '-W', 'ignore', '-m', m, a.command, *([a.workers] if a.command == 'run' and a.workers else [])))


if __name__ == '__main__': main()
