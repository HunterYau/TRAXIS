"""Loads the frozen AIs on a graphics card or on the processor. The AIs, their inputs and every step stay exactly as in the tests: this file only says WHERE to calculate."""
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', str(max(1, (os.cpu_count() or 2)//2)))          # before torch; half of the processor

import numpy as np
import torch

from adaptive_ai import selector as Sel
from adaptive_ai.methods import FixedList, Random
from adaptive_ai.rule import Geometry
from reconstruction_ai.large import adaptive as ad
from reconstruction_ai.large.bad import Check
from reconstruction_ai.large.core import CFG, KHZ, OPT
from reconstruction_ai.large.fit import load_model

BOOK = 'first_guess_table.pt'; HOME = Path(__file__).resolve().parents[2]; NAMES = {OPT.name(o): o for o in range(OPT.n)}
METHODS = {'adaptive': 'adaptive AI', 'pattern': 'my pattern', 'old list': 'old fixed list', 'new list': 'new fixed list', 'random': 'random'}


def ai_folder():
    """TRAXIS-takehome/ai beside the program, or the folder in the environment variable TRAXIS_AI."""
    f = Path(os.environ.get('TRAXIS_AI') or HOME/'ai')
    if not (f/'setup.json').exists(): raise SystemExit(f'the AIs are not in {f}. Start the program inside TRAXIS-takehome/program.')
    return f


def device(want='auto'):
    """'auto': the graphics card if there is one that PyTorch can use, otherwise the processor."""
    if want == 'cuda' and not torch.cuda.is_available(): raise SystemExit('PyTorch finds no graphics card. Use --device cpu, or look at "No graphics card is found" in the instructions.')
    return want if want != 'auto' else 'cuda' if torch.cuda.is_available() else 'cpu'


class Link(ad.Link):
    """ad.Link for any device. Only the parts that a scan needs."""

    def __init__(self, path, dev):
        net, self.prep, z = load_model(path, None, dev); self.models = [net]; self.settings = z['settings']; self.start = {k: v.to(dev) for k, v in z['start'].items()}; self.provenance = [z['provenance']]; self.d = dev; self.level = torch.ones(5, device=dev)


class AIs:
    def __init__(self, dev='auto', folder=None, reconstruction=None):
        self.folder = f = Path(folder or ai_folder()); self.d = d = device(dev); self.setup = s = json.loads((f/'setup.json').read_text(encoding='utf-8')); self.link = Link(reconstruction or f/'reconstruction_ai.pt', d); t = s['adaptive_tables']; self.link.level = torch.tensor(t['change_level'], device=d, dtype=torch.float32); cfg = json.loads(json.dumps(CFG)); cfg['rule'].update(t['rule'])
        if (f/BOOK).exists(): o = self.link.prep.other; z = torch.load(f/BOOK, map_location=d, weights_only=True); o.book, o.look, o.grid = (z['numbers'], z['shapes']), z['look'], z['grid']          # calculated once, because it takes minutes without a graphics card and much memory with one
        self.geo = Geometry(cfg, OPT, d, np.array(t['sensitivity'])); self.adaptive, self.meta = Sel.load(f/'adaptive_ai.pt', self.geo); self.group, self.phase = (torch.tensor(s['wave_speeds'][k], device=d, dtype=torch.float32) for k in ('group', 'phase')); self.usual = torch.tensor(s['usual_volts'], device=d); self.check = Check(self.link.settings['bad_readings'], self.usual, device=d); self.healthy = np.load(f/'healthy_signals.npy')[:, :2000].astype(np.float32)          # simulated healthy plate, volts [280, 2000]

    def method(self, name):
        if name == 'adaptive': return self.adaptive
        if name == 'random': return Random(OPT, False)
        return FixedList(OPT, [[o] for o in self.setup['orders'][{'pattern': 'my pattern', 'old list': 'old fixed list', 'new list': 'new fixed list'}[name]]])

    def scan(self, raw, base, have, places=(None, None), thickness=None):
        """raw, base [280, 2000] volts on the AI's scale, have [280]: recordings that can be used. -> Scan"""
        return Scan(self, raw, base, have, places, thickness)


class One:
    """The recordings of one plate, in the form that ad.Scans uses for the simulated plates (ad.Bench)."""

    def __init__(self, ais, raw, base, have, places):
        d = ais.d; T = lambda v: torch.nan_to_num(torch.as_tensor(np.asarray(v), dtype=torch.float32, device=d))[None]; self.link = ais.link; self.healthy = True; self.raw, self.base = T(raw), T(base); self.have = torch.as_tensor(np.asarray(have), dtype=torch.bool, device=d)[None]; self.group, self.phase = ais.group[None], ais.phase[None]; self.places = None if all(p is None for p in places) else [None if p is None else p[None] for p in places]
        self.reason = ais.check(self.raw[0], self.base[0], torch.arange(280, device=d))[None]


class Scan(ad.Scans):
    """One running scan. take(recording) adds a recording, maps() draws, next(method) names the next recording."""

    def __init__(self, ais, raw, base, have, places=(None, None), thickness=None): self.ais = ais; self.thickness = thickness; super().__init__(One(ais, raw, base, have, places), [0])

    def inputs(self, rows, sets, given=None):
        if self.thickness is None: return super().inputs(rows, sets, given)
        prep = self.t.link.prep; self.t.link.prep = lambda *a, **k: prep(*a, **k, thickness=self.thickness)
        try: return super().inputs(rows, sets, given)
        finally: self.t.link.prep = prep

    def take(self, o): self.acquire([o])

    def numpy(self): return {k: v[0].float().cpu().numpy() for k, v in self.maps().items()}

    def next(self, policy):
        """The number of the next recording, or None if none is left."""
        try: return int(policy(self.view(policy.needs_maps))[0])
        except LookupError: return None


def make_book(ais, path):
    """The table of the first guess (thickness, direction, speed), as the correction calculates it."""
    o = ais.link.prep.other; U, V = o.tables(); torch.save(dict(numbers=U.cpu(), shapes=V.cpu(), look=o.look.cpu(), grid=o.grid.cpu(), lost=o.lost), path)
