"""A game for visitors: find the hidden holes with 10 recordings, against the adaptive AI.   python -m take_home game [--recordings 10] [--plate P05]

Click a sender, then a receiver. The reconstruction AI draws both maps in the same way; only the choice of the recordings differs. The map of the opponent stays covered until the end.
The plates are the simulated scans of the self-test (copies of P02 to P06). The AIs are only used, never changed. The result of one game says nothing about how good the AI is: that is what the final test is for."""
import random

import numpy as np

from reconstruction_ai.large.core import FREQ, KHZ, OPT
from reconstruction_ai.large.safeguard import FEWEST
from reconstruction_ai.large.score import Judge
from .ai import AIs, ai_folder
from .draw import DEPTH, INK, PZT, SOFT, holes, plt

YOU, AI = '#d2601f', '#257de0'; NAMES = ('P02', 'P03', 'P04', 'P05', 'P06'); OPTION = {(int(OPT.tx[o]), int(OPT.rx[o]), KHZ[FREQ[o]]): o for o in range(280)}


class Player:
    def __init__(self, ais, new, healthy, true): self.scan = ais.scan(new, healthy, np.ones(280, bool)); self.judge = Judge(true); self.path = []; self.map = None; self.score = 0.; self.found = self.false = 0

    def take(self, o):
        self.scan.take(o); self.path.append(int(o)); m = {k: v.float().cpu() for k, v in self.scan.maps().items()}; j = self.judge(m, 0); self.map = {k: v[0].numpy() for k, v in m.items()}; self.score, self.found, self.false = float(j['score']), int(sum(bool(v) for v in j['found'])), int(j['facts'][2])


class Game:
    def __init__(self, ais, recordings=10, plate=None):
        from matplotlib.widgets import Button
        home = ai_folder().parent/'selftest'; self.ais, self.n, self.fixed, self.last = ais, recordings, plate, None
        with np.load(home/'scans.npz') as X, np.load(home/'expected.npz') as E: self.data = {k: (X[f'{k}_new'], X[f'{k}_healthy'], E[f'{k}_holes']) for k in NAMES}
        self.g = g = plt.figure(figsize=(16, 9), facecolor='white'); self.A = [g.add_axes([x, .17, .37, .37*16/9]) for x in (.06, .57)]; self.title = g.text(.06, .955, '', fontsize=25, fontweight='bold', va='center'); self.say = g.text(.06, .905, '', fontsize=18, va='center'); g.text(.06, .025, f'SIMULATED plates, no real measurement  |  only a game: a map can be trusted from {FEWEST} good recordings on', fontsize=13, color=SOFT, va='center')
        self.buttons = []; g.text(.06, .095, 'frequency:', fontsize=16, va='center')
        for i, k in enumerate(KHZ): b = Button(g.add_axes([.15+.057*i, .07, .052, .05]), f'{k} kHz', color='#f3f2ee', hovercolor='#e2e0d8'); b.label.set_fontsize(13); b.on_clicked(lambda _, k=k: self.tune(k)); self.buttons.append(b)
        self.again = Button(g.add_axes([.80, .07, .14, .05]), 'new plate', color='#f3f2ee', hovercolor='#e2e0d8'); self.again.label.set_fontsize(15); self.again.on_clicked(lambda _: self.start()); g.canvas.mpl_connect('button_press_event', self.click); self.khz = 200; self.start()

    def start(self):
        self.last = self.fixed or random.choice([k for k in NAMES if k != self.last]); new, healthy, true = self.data[self.last]; self.true = np.atleast_2d(true); self.you, self.ai = Player(self.ais, new, healthy, true), Player(self.ais, new, healthy, true); self.sender = None; self.note = 'Click a sender (circle), then a receiver.'; self.draw()

    @property
    def over(self): return len(self.you.path) >= self.n

    def tune(self, k): self.khz = k; self.draw()

    def click(self, e):
        if e.inaxes is not self.A[0] or self.over or e.xdata is None: return
        d = np.hypot(PZT[:, 0]-e.xdata, PZT[:, 1]-e.ydata); k = int(d.argmin())
        if d[k] > 35: return
        if self.sender is None: self.sender = k; self.note = f'P{k+1} sends. Now click a receiver.'
        elif self.sender == k: self.sender = None; self.note = 'Click a sender, then a receiver.'
        else:
            o = OPTION[self.sender, k, self.khz]; self.sender = None
            if o in self.you.path: self.note = 'You have this recording already. Choose another one.'
            else: self.choose(o)
        self.draw()

    def choose(self, o):
        """One recording for the visitor, one for the AI."""
        self.note = 'The next one: click a sender, then a receiver.'; self.you.take(o); self.ai.take(self.ai.scan.next(self.ais.adaptive))

    def draw(self):
        k, end = len(self.you.path), self.over; word = lambda p: f"{p.found} of {len(self.true)} found, {p.false} false, score {p.score:.2f}"
        for ax, p, c, name in ((self.A[0], self.you, YOU, 'You'), (self.A[1], self.ai, AI, 'Adaptive AI')):
            ax.clear(); ax.set(xlim=(0, 500), ylim=(0, 500), xticks=[], yticks=[], aspect='equal'); open_ = end or p is self.you
            if p.map is not None and open_: ax.imshow(np.where(p.map['probability'] >= .5, p.map['depth'], 0), origin='lower', extent=(0, 500, 0, 500), cmap=DEPTH, vmin=0, vmax=2, interpolation='nearest')
            for i, o in enumerate(p.path): a, b = PZT[OPT.tx[o]], PZT[OPT.rx[o]]; now = i == len(p.path)-1 and not end; ax.plot(*zip(a, b), color=c, lw=5 if now else 1.8, alpha=1 if now else .4, zorder=3, solid_capstyle='round')
            if not open_: ax.text(250, 250, 'map covered\nuntil the end', fontsize=22, color=SOFT, ha='center', va='center', zorder=8, bbox=dict(fc='white', ec='#cccccc', pad=12))
            if end: [ax.add_patch(plt.Circle(h[:2], h[2]/2, fill=False, ec=INK, lw=2.2, ls='--', zorder=5)) for h in self.true]
            for i, (x, y) in enumerate(PZT): ax.plot(x, y, 'o', ms=20, mfc=YOU if self.sender == i and p is self.you else 'white', mec=INK, mew=2, zorder=6); ax.text(x+(28 if x < 400 else -28), y+(22 if y < 400 else -22), f'P{i+1}', fontsize=14, ha='center', va='center', zorder=6)
            ax.set_title(name+(': '+word(p) if end else ''), fontsize=17, color=INK, loc='left', fontweight='bold')
        self.title.set_text('Find the hidden holes' if not end else 'You win!' if self.you.score > self.ai.score+.005 else 'The AI wins' if self.ai.score > self.you.score+.005 else 'A draw')
        self.say.set_text(f'recording {k+1} of {self.n}.  {self.note}' if not end else f'after {k} recordings each. Dashed: the true holes. Plate {self.last}.  Score 1 = a perfect map.'); [b.ax.set_facecolor('#f6c9a8' if q == self.khz else '#f3f2ee') or setattr(b, 'color', '#f6c9a8' if q == self.khz else '#f3f2ee') for b, q in zip(self.buttons, KHZ)]; self.g.canvas.draw_idle()


def main(a):
    if not 1 <= a.recordings <= 100: raise SystemExit('--recordings must be between 1 and 100')
    print('loading the AIs ...', flush=True); ais = AIs(a.device)
    try: plt.switch_backend('TkAgg')
    except ImportError as e: raise SystemExit(f'the window can not be opened ({e}). On Windows: start the installer of Python 3.12 again, choose Modify, and tick tcl/tk.')
    game = Game(ais, a.recordings, a.plate); game.g.canvas.manager.set_window_title('TRAXIS: you against the AI'); plt.show()
