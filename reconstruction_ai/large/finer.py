"""Measures the holes of a map finer than one cell (3.9 mm). Which cells are a hole is decided as always (adaptive_ai.score.find_defects); only its place and width are measured again.
How it was chosen: rehearsal/REPORT.md, Later work 34. The AIs, the benchmarks and the verdict keep the old measuring."""
import numpy as np
from scipy import ndimage

from adaptive_ai.score import find_defects, match

from .core import CFG

FINE = 8          # the outline is read on points of 1/8 cell
CHOSEN = dict(how='outline', level=.6)          # chosen on the 483 adaptive training plates (small differences, 35 and 70 recordings), committed before the one test on the checking plates
GAIN = .5          # mm: it is used only if the average width error of the checking plates gets smaller by at least this much


def alone(p, found, i, rim):
    """Cut-out of the probability around hole i, `rim` cells wider; cells of other holes, and those next to them that are closer to them, count as 0. -> cut-out, first row, first column, cells of the hole"""
    y, x = found[i]['cells']; n = p.shape[0]; a, b, c, d = max(0, y.min()-rim), min(n, y.max()+rim+1), max(0, x.min()-rim), min(n, x.max()+rim+1); own = np.zeros((b-a, d-c), bool); own[y-a, x-c] = True; q = p[a:b, c:d].copy(); others = np.zeros_like(own)
    for j, f in enumerate(found):
        if j != i: v, w = f['cells']; k = (v >= a) & (v < b) & (w >= c) & (w < d); others[v[k]-a, w[k]-c] = True
    near = ndimage.distance_transform_edt(~own)
    if others.any(): q[ndimage.distance_transform_edt(~others) < near] = 0.
    q[near > rim+.01] = 0.; return q, a, c, own


def weighted(p, found, i, lo, hi, rim=3):
    """Every cell counts with its probability, 0 below lo and 1 above hi."""
    q, a, c, _ = alone(p, found, i, rim); w = ((q-lo)/(hi-lo)).clip(0, 1); s = w.sum(); y, x = np.mgrid[:q.shape[0], :q.shape[1]]; return (float((w*x).sum()/s+c+.5), float((w*y).sum()/s+a+.5), float(2*np.sqrt(s/np.pi))) if s > 0 else None


def outline(p, found, i, level, rim=3):
    """The line where the probability crosses `level`, interpolated between the centres of the cells."""
    q, a, c, own = alone(p, found, i, rim); h, w = q.shape; Y, X = (np.arange(n*FINE)/FINE+.5/FINE-.5 for n in (h, w)); z = ndimage.map_coordinates(q, np.meshgrid(Y, X, indexing='ij'), order=1, mode='nearest') >= level; lab, n = ndimage.label(z)
    if not n: return None
    k = np.bincount(lab[np.kron(own, np.ones((FINE, FINE), bool))], minlength=n+1); k[0] = 0
    if not k.any(): return None
    m = lab == k.argmax(); y, x = np.nonzero(m); return float(X[x].mean()+c+.5), float(Y[y].mean()+a+.5), float(2*np.sqrt(m.sum()/np.pi)/FINE)


def measured(p, depth, way):
    """The holes of find_defects, measured again. way: dict(how='weighted', lo, hi) or dict(how='outline', level), and line = [a, b, c]: width = a + b * measured width + c * measured depth (mm)."""
    F = find_defects(CFG, p, depth); cell = CFG['setup']['plate_mm'][0]/p.shape[0]; out = []
    for i, f in enumerate(F):
        r = weighted(p, F, i, way['lo'], way['hi']) if way['how'] == 'weighted' else outline(p, F, i, way['level'])
        if r is not None:
            x, y, w = (v*cell for v in r); a, b, c = way.get('line', (0., 1., 0.)); f = dict(f, x=x, y=y, diameter=max(cell, a+b*w+c*f['depth']))
        out.append(f)
    return out


def judged(p, depth, truth, way=None):
    """-> per true hole None or [position, width, depth error in mm], number of false holes, and signed [width, measured width, measured depth]. way None: whole cells, as always."""
    p, depth = np.asarray(p, float), np.asarray(depth, float); F = find_defects(CFG, p, depth) if way is None else measured(p, depth, way); T = truth.defects; each = [None]*len(T); more = [None]*len(T); pairs = match(CFG, F, truth)
    for a, b in pairs: f = F[a]; each[b] = [float(np.hypot(f['x']-T[b][0], f['y']-T[b][1])), abs(f['diameter']-T[b][2]), abs(f['depth']-T[b][3])]; more[b] = [float(f['diameter']-T[b][2]), float(f['diameter']), float(f['depth'])]
    return each, len(F)-len(pairs), more
