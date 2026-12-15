"""Digitise the published curves chosen for the literature validation (Stage 0). Report only.

Needs PyMuPDF (not a project dependency): run it in a separate tool environment, e.g.
    python -m venv pdfenv && pdfenv/Scripts/python -m pip install pymupdf numpy scipy pillow
    pdfenv/Scripts/python -I examples/validation_literature_digitise.py <sources dir> <output dir>
Tested with PyMuPDF 2.2 (MuPDF 1.28.6).

Sources (in <sources dir>):
  santoni_2007.pdf   Santoni, Yu, Xu, Giurgiutiu, J. Vib. Acoust. 129(6) 752-762 (2007), LAMSS author copy.
  diligent_thesis.pdf  O. Diligent, PhD thesis, Imperial College London (2003).

Figures:
  Santoni Fig. 6(a): experiment, receiver voltage (mV) of S0 and A0 vs frequency, 1.07 mm 2024-T3, 7 mm square PWAS.
      Raster image (page 4). Markers found by colour; axes calibrated by a straight-line fit to the 15 x / 11 y tick
      marks; error = tick residuals + marker-centroid scatter vs the nominal 20 kHz frequency grid.
  Santoni Fig. 6(b): the paper's prediction (Eq. 3, ideal bond, 6.4 mm effective length), strain (arb.) vs frequency.
      Raster image; curves found by colour column by column; axes from 4 x / 7 y ticks.
  Diligent Fig. 5.11: S0 reflection ratio vs hole diameter / wavelength, 50 % deep flat-bottom holes; experiment
      (open circles) and FE (filled markers). Vector paths (PDF page 118): marker centres read exactly; axes from the
      frame rectangle and the end labels (0, 3; 0, 0.22).
"""
import json
import sys
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------------------------------------- raster helpers
def _blobs(mask, min_area=25):
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask); out = []
    for i, s in enumerate(ndi.find_objects(lab)):
        area = int((lab[s] == i+1).sum())
        if area < min_area: continue
        cy, cx = ndi.center_of_mass(lab == i+1)
        out.append(dict(px=(float(cx), float(cy)), w=s[1].stop-s[1].start, h=s[0].stop-s[0].start, area=area))
    return out


def _ticks(profile, thr=3):
    from scipy import ndimage as ndi
    lab, n = ndi.label(profile >= thr)
    return [float(ndi.center_of_mass(profile, lab, i+1)[0]) for i in range(n)]


def _fit(px, val):
    p = np.polyfit(px, val, 1); r = np.asarray(val)-np.polyval(p, px)
    return p, dict(rms=float(r.std()), max=float(abs(r).max()))


def santoni_fig6(pdf, page=4):
    import pymupdf
    from PIL import Image
    doc = pymupdf.open(pdf); xref = doc[page-1].get_images()[0][0]; pix = pymupdf.Pixmap(doc, xref)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    # ---- (a) experiment
    dark = (a.max(2) < 140) & (abs(R-B) < 30)
    xt = np.array(_ticks(dark[565:572, 90:870].sum(0)))+90; yt = np.array(_ticks(dark[5:580, 98:106].sum(1)))+5
    if len(xt) != 15 or len(yt) != 11: raise RuntimeError(f'Fig 6a ticks: {len(xt)} x, {len(yt)} y')
    px, ex = _fit(xt, np.arange(15)*50.); py, ey = _fit(yt, np.arange(10, -1, -1.))
    red = (R > 170) & (G < 120) & (B < 120); blue = (B > 150) & (R < 110) & (G < 140)
    red[:, 900:] = blue[:, 900:] = False; red[485:545, 490:680] = blue[485:545, 490:680] = False   # panel b, legend
    from scipy import ndimage as ndi
    red = ndi.binary_fill_holes(ndi.binary_closing(red, iterations=1))
    exp = {}; notes = []
    for mode, m in (('A0', red), ('S0', blue)):
        pts = []
        for b in _blobs(m):
            f = float(np.polyval(px, b['px'][0])); v = float(np.polyval(py, b['px'][1]))
            if b['w'] > 16:                       # two touching markers (A0 at 690 and 700 kHz): split evenly
                half = (b['w']/2)*px[0]/2
                pts += [(f-half, v), (f+half, v)]; notes.append(f'{mode}: merged markers at {f:.0f} kHz split into two at the same value')
            else: pts.append((f, v))
        pts.sort(); f = np.array([p[0] for p in pts]); v = np.array([p[1] for p in pts])
        nom = np.where(f > 695, 700., 10+20*np.round((f-10)/20))
        exp[mode] = dict(freq_khz_nominal=nom.tolist(), freq_khz_read=f.round(2).tolist(), volts_mV=v.round(4).tolist(),
                         freq_offset_vs_nominal_khz=dict(mean=float((f-nom).mean()), sd=float((f-nom).std())))
    marker_sd_mV = 0.5*abs(py[0])                         # +-0.5 px centroid
    err_a = dict(x_tick_fit_khz=ex, y_tick_fit_mV=ey, marker_centroid_mV=marker_sd_mV,
                 volts_abs_mV=float(np.hypot(ey['max'], marker_sd_mV)),
                 note='frequencies are taken as the nominal 20 kHz grid (10..690 kHz) plus 700 kHz; the read positions agree within the listed offsets')
    # ---- (b) prediction
    dark2 = (a.max(2) < 160) & (abs(R-B) < 40)
    xt2 = np.array(_ticks(dark2[626:636, 985:1795].sum(0)))+985; xt2 = xt2[xt2 > 1100]
    yt2 = np.array(_ticks(dark2[5:640, 993:1003].sum(1)))+5; yt2 = yt2[yt2 < 632]
    xv2 = np.array([200., 300, 400, 600]); yv2 = np.array([.45, .4, .35, .15, .1, .05, 0.])
    if len(xt2) != 4 or len(yt2) != 7: raise RuntimeError(f'Fig 6b ticks: {len(xt2)} x, {len(yt2)} y')
    px2, ex2 = _fit(xt2, xv2); py2, ey2 = _fit(yt2, yv2)
    red2 = (R > 170) & (G < 130) & (B < 130); blue2 = (B > 150) & (R < 120) & (G < 150)
    for m in (red2, blue2): m[:, :990] = False; m[20:80, 1480:1770] = False
    blue2[270:300, 1255:1300] = False; red2[60:95, 1100:1145] = False                              # curve labels
    pred = {}
    for mode, m in (('A0', red2), ('S0', blue2)):
        f, v = [], []
        for c in range(996, 1779):
            r = np.flatnonzero(m[5:640, c])
            if len(r): f.append(float(np.polyval(px2, c))); v.append(float(np.polyval(py2, r.mean()+5)))
        pred[mode] = dict(freq_khz=np.round(f, 2).tolist(), strain=np.round(v, 5).tolist())
    err_b = dict(x_tick_fit_khz=ex2, y_tick_fit=ey2, khz_per_px=float(px2[0]), strain_per_px=float(abs(py2[0])))
    return dict(source='Santoni et al. 2007, Fig. 6', page=page, image_px=[pix.width, pix.height],
                fig6a_experiment=dict(quantity='receiver voltage, mV (peak, per mode)', data=exp, error=err_a, notes=notes),
                fig6b_prediction=dict(quantity='normalised strain (arb.), Eq. 3, ideal bond, 6.4 mm effective length', data=pred, error=err_b))


# ------------------------------------------------------------------------------------------------- vector: Diligent
def diligent_fig5_11(pdf, page=118):
    import pymupdf
    p = pymupdf.open(pdf)[page-1]; dr = p.get_drawings()
    frame = [g for g in dr if g['type'] == 's' and 150 < g['rect'].width < 250 and 120 < g['rect'].height < 200]
    if len(frame) != 1: raise RuntimeError('Fig 5.11 frame not found')
    fr = frame[0]['rect']
    words = {w[4]: w[:4] for w in p.get_text('words') if fr.y0-10 < w[1] < fr.y1+20}
    X = lambda x: (x-fr.x0)/fr.width*3.; Y = lambda y: (fr.y1-y)/fr.height*.22
    label_check = dict(x3_label_centre_minus_frame_pt=(words['3'][0]+words['3'][2])/2-fr.x1,
                       y022_label_centre_minus_frame_pt=(words['0.22'][1]+words['0.22'][3])/2-fr.y0)
    legend = lambda c: c[0] < fr.x0+32 and c[1] < fr.y0+82 or (300 < c[0] < 312 and c[1] < fr.y0+20)   # legend symbols
    # group every small primitive by its centre, then classify each group by shape (vertices), fill and inner lines
    prims = []
    for g in dr:
        r = g['rect']; c = ((r.x0+r.x1)/2, (r.y0+r.y1)/2)
        if not (fr.x0-3 < c[0] < fr.x1+3 and fr.y0-3 < c[1] < fr.y1+3) or legend(c) or max(r.width, r.height) > 5 or min(r.width, r.height) < 1: continue
        if g['type'] == 'f' and len(g['items']) >= 5: continue                       # pieces of the connecting polylines
        prims.append((c, g))
    groups = []
    for c, g in prims:
        for G in groups:
            if abs(G['c'][0]-c[0]) < .7 and abs(G['c'][1]-c[1]) < .7: G['g'].append(g); break
        else: groups.append(dict(c=c, g=[g]))
    marks = {}
    for G in groups:
        c = G['c']; kinds = {''.join(it[0] for it in g['items']) for g in G['g']}
        dark = any(g.get('fill') is not None and max(g['fill']) < .5 and min(g['rect'].width, g['rect'].height) > 2.5 for g in G['g'])
        pts = [q for g in G['g'] for it in g['items'] if it[0] == 'l' for q in it[1:3]]
        if any(k == 'cccc' for k in kinds): key = 'FE_30mm_filled_circle' if dark else 'exp_open_circle'
        elif any(k in ('re', 'qu') for k in kinds) or (pts and all(min(abs(q.x-c[0]), abs(q.y-c[1])) > 1.2 or (abs(q.x-c[0]) < .3 or abs(q.y-c[1]) < .3) for q in pts) and len(pts) >= 8):
            cross = any(abs(it[1].x-c[0]) < .3 and abs(it[2].x-c[0]) < .3 and abs(it[2].y-it[1].y) > 2.5 for g in G['g'] for it in g['items'] if it[0] == 'l')
            diamond = pts and sum(abs(q.x-c[0]) < .3 or abs(q.y-c[1]) < .3 for q in pts) >= len(pts)-1 and not cross
            if diamond: key = 'FE_60mm_filled_diamond'
            elif cross: key = 'FE_57mm_boxed_plus'
            else: key = 'FE_36mm_filled_square' if dark else 'FE_66mm_open_square'
        elif pts and len(pts) >= 3:
            tri = [g for g in G['g'] if g['type'] == 'fs' and len(g['items']) == 3]
            if not tri: continue
            ys = [it[1].y for it in tri[0]['items']]; yb = sorted(ys)[1]          # apex = the vertex away from the shared base
            key = 'FE_50mm_up_triangle' if min(ys) < yb-1 else 'FE_72mm_down_triangle'
        else: continue
        marks.setdefault(key, []).append(c)
    for k in marks: marks[k] = sorted({(round(X(c[0]), 4), round(Y(c[1]), 5)) for c in marks[k]})
    return dict(source='Diligent 2003 thesis, Fig. 5.11', pdf_page=page, frame_pt=[fr.x0, fr.y0, fr.x1, fr.y1],
                axes=dict(x='hole diameter / S0 wavelength, 0..3 over the frame', y='S0 reflection ratio, 0..0.22 over the frame'),
                markers=marks, label_check_pt=label_check,
                error=dict(marker_centre_pt=0.05, x_per_pt=3/fr.width, y_per_pt=.22/fr.height,
                           y_abs_from_label_alignment=abs(label_check['y022_label_centre_minus_frame_pt'])*.22/fr.height,
                           note='vector coordinates; the calibration error is bounded by the end-label alignment'),
                notes=['18 experimental circles are drawn; the text (p. 94) states 3 holes x 5 frequencies = 15 measurements.',
                       'FE series are assigned by marker shape (caption: 30 filled circle, 36 filled square, 50 up-triangle, 57 boxed plus, '
                       '60 diamond, 66 open square, 72 down-triangle; the in-figure legend labels the boxed plus 72 mm, a typo). '
                       'Check the overlay image before use.'])


def main(src, out):
    src, out = Path(src), Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, fn, f in (('santoni2007_fig6.json', santoni_fig6, 'santoni_2007.pdf'), ('diligent2003_fig5_11.json', diligent_fig5_11, 'diligent_thesis.pdf')):
        d = fn(src/f); (out/name).write_text(json.dumps(d, indent=1)); print('wrote', out/name)


if __name__ == '__main__':
    main(*sys.argv[1:3])
