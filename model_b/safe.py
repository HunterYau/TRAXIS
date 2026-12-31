"""The Model B programs can only write inside TRAXIS-model-b. Linux enforces it (Landlock): opening, making, renaming or deleting a file anywhere else fails with "permission denied", also in libraries and
in programs that this one starts. It can't be switched off again. Import this first."""
import ctypes
import os
from pathlib import Path
import struct
import tempfile

HOME = Path.home(); OUT = HOME/'TRAXIS-model-b'; COPIES, WORK, RESULTS, LOGS, PICTURES, TMP = (OUT/k for k in ('copies', 'work', 'results', 'logs', 'pictures', 'tmp'))
WRITE = sum(1 << k for k in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))          # write a file, remove, make (folder, file, link, ...), rename between folders, shorten a file
CREATE, ADD, RESTRICT = 444, 445, 446; O_PATH = 0o10000000


def lock():
    for k, v in dict(TMPDIR=TMP, XDG_CACHE_HOME=TMP/'cache', CUDA_CACHE_PATH=TMP/'cuda', MPLCONFIGDIR=TMP/'mpl', TORCH_HOME=TMP/'torch', NUMBA_CACHE_DIR=TMP/'numba').items(): Path(v).mkdir(parents=True, exist_ok=True); os.environ[k] = str(v)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; tempfile.tempdir = str(TMP); c = ctypes.CDLL(None, use_errno=True); call = lambda *a: c.syscall(*a)
    rules = ctypes.create_string_buffer(struct.pack('Q', WRITE)); fd = call(CREATE, rules, ctypes.c_size_t(8), 0)
    if fd < 0: raise SystemExit('the write protection does not work on this computer')
    devices = [Path('/dev')/k for k in os.listdir('/dev') if k.startswith('nvidia') or k in ('null', 'zero', 'tty', 'pts')]
    for p in (OUT, *devices, Path('/proc/self')):
        f = os.open(p, O_PATH); right = WRITE if p.is_dir() else (1 << 1 | 1 << 14); rule = ctypes.create_string_buffer(struct.pack('=Qi', right, f)); bad = call(ADD, fd, 1, rule, 0); os.close(f)
        if bad: raise SystemExit(f'write protection: {p}: {os.strerror(ctypes.get_errno())}')
    if c.prctl(38, 1, 0, 0, 0) or call(RESTRICT, fd, 0): raise SystemExit('the write protection could not be switched on')
    os.close(fd)


def check():
    """Really tries to write in forbidden places, without changing anything there. -> list of what was refused"""
    out = []
    for p in (HOME, HOME/'TRAXIS-ai', HOME/'TRAXIS-ai/plates', HOME/'TRAXIS-ai-code', HOME/'TRAXIS-visuals', HOME/'TRAXIS-backup', HOME/'TRAXIS-rl', HOME/'TRAXIS-takehome', HOME/'TRAXIS-model-b-code', Path('/tmp'), Path('/dev/shm')):
        f = p/'model_b_write_test'
        try: f.touch()
        except PermissionError: out.append(str(p))
        else: f.unlink(); raise SystemExit(f'the program could write in {p}')
    try: open(HOME/'TRAXIS-ai/plates/split.json', 'r+').close()          # opening for writing is refused before anything is written
    except PermissionError: out.append('an existing file')
    else: raise SystemExit('the program could change a finished file')
    (OUT/'tmp/model_b_write_test').touch(); (OUT/'tmp/model_b_write_test').unlink(); return out


lock()
