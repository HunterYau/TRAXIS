"""Stored walls and fits with version and checksum: next to every file X a small file X.json, written after X is complete. No X.json means: not finished, make it again."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

VERSION = 'store-1'


class BadFile(RuntimeError): pass


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def side(p): return Path(f'{p}.json')


def commit(): return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()


def dump(p, obj): t = Path(f'{p}.{os.getpid()}.tmp'); t.write_text(json.dumps(obj, indent=1, default=float), encoding='utf-8'); os.replace(t, p)


def seal(p, **info): p = Path(p); dump(side(p), dict(store_version=VERSION, file=p.name, bytes=p.stat().st_size, sha256=sha(p), commit=commit(), **info))


def ready(p): return Path(p).exists() and side(p).exists()


def check(p):
    i = json.loads(side(p).read_text(encoding='utf-8'))
    if i['store_version'] != VERSION: raise BadFile(f'{p}: version {i["store_version"]}, expected {VERSION}')
    if Path(p).stat().st_size != i['bytes'] or sha(p) != i['sha256']: raise BadFile(f'{p}: checksum differs from {side(p).name}')
    return i
