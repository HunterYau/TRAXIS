"""One command that sets up everything on the Linux computer. No sudo needed. It may be repeated.

  python3.12 reconstruction_ai/large/setup_linux.py

Makes its own Python environment in TRAXIS-ai/env inside data_folder (settings.json), installs PyTorch for the RTX 5090 and four packages, gets the branch with the glue tool, and tests the GPU.
It changes nothing outside that folder and this repository. Uses only Python's own library, so it runs before anything is installed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; PACKAGES = ('numpy==2.5.4', 'scipy==1.18.1', 'psutil==7.2.2', 'matplotlib==3.11.2')
TORCH = ((580, 'torch==2.15.0', 'cu132'), (570, 'torch==2.11.0', 'cu128'))          # oldest NVIDIA driver, version, CUDA build. The RTX 5090 needs CUDA 12.8 or newer
TEST = "import torch; p = torch.cuda.get_device_properties(0); a = torch.randn(1000, 1000, device='cuda'); (a@a).sum().item(); print('GPU works:', p.name, f'{p.total_memory/2**30:.0f} GB,', 'PyTorch', torch.__version__, '| made for', ' '.join(torch.cuda.get_arch_list()))"


def run(*a, **k): print('>', *a, flush=True); subprocess.run(list(map(str, a)), check=True, **k)


def driver():
    try: out = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError): raise SystemExit('nvidia-smi does not work: the NVIDIA driver is missing. An administrator has to install it')
    print('GPU:', out); return int(out.rsplit(',', 1)[1].strip().split('.')[0])


def choose(version):
    for oldest, torch, build in TORCH:
        if version >= oldest: return torch, build
    raise SystemExit(f'NVIDIA driver {version} is too old for the RTX 5090: at least {TORCH[-1][0]} is needed, {TORCH[0][0]} is better. An administrator has to install it')


def environment(folder):
    """A Python environment with pip, also where the system has no ensurepip (Debian and Ubuntu without python3-venv)."""
    python = folder/'bin/python'
    if not python.exists() or subprocess.run([python, '-m', 'pip', '--version'], capture_output=True).returncode:
        folder.parent.mkdir(parents=True, exist_ok=True)
        if subprocess.run([sys.executable, '-m', 'venv', folder]).returncode:
            print('venv without pip, pip comes from bootstrap.pypa.io'); run(sys.executable, '-m', 'venv', '--without-pip', '--clear', folder); f = folder/'get-pip.py'; urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', f); run(python, f); f.unlink()
    return python


def main():
    if sys.version_info[:2] != (3, 12): raise SystemExit(f'start this with python3.12 (this is {sys.version.split()[0]})')
    if not sys.platform.startswith('linux'): raise SystemExit('this script is for Linux only')
    data = Path(json.loads((HERE/'settings.json').read_text(encoding='utf-8'))['data_folder'])
    if not data.is_dir() or not os.access(data, os.W_OK): raise SystemExit(f'{data} does not exist or can not be written to: change data_folder in {HERE/"settings.json"}')
    torch, build = choose(driver()); python = environment(data/'TRAXIS-ai/env'); pip = (python, '-m', 'pip', 'install', '--no-cache-dir')
    run(*pip, torch, '--index-url', f'https://download.pytorch.org/whl/{build}'); run(*pip, *PACKAGES); run(python, '-c', TEST)
    if build != TORCH[0][2]: print(f'NOTE: the driver is older than {TORCH[0][0]}, so an older PyTorch was installed. The AI program was tested with {TORCH[0][1]} only.')
    run('git', 'fetch', 'origin', 'research/glue-table', cwd=REPO); (data/'TRAXIS-ai/results').mkdir(exist_ok=True)
    print(f'\nDONE. Next, from {REPO}:\n  {python} -m reconstruction_ai.large ready')


if __name__ == '__main__': main()
