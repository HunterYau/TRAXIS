"""Overview page (HTML and PDF) with a small copy of every picture and one sentence each. The sentences are in results/captions.json, written after looking at the pictures.  python -m rl_side_test.overview"""
from . import safe  # noqa: F401
import html
import json

from PIL import Image

Image.MAX_IMAGE_PIXELS = None; P = safe.PICTURES; S = safe.OUT/'previews'; S.mkdir(exist_ok=True)


def small(n): i = Image.open(P/f'{n}.png').convert('RGB'); i.thumbnail((1500, 1500), Image.LANCZOS); i.save(S/f'{n}.jpg', quality=88)


def card(n, t, c):
    kinds = [k for k in ('png', 'pdf', 'mp4', 'gif') if (P/f'{n}.{k}').exists()]; assert 'png' in kinds and 'pdf' in kinds, n; small(n)
    return f'<figure><a href="pictures/{n}.png"><img src="previews/{n}.jpg" alt="{html.escape(t)}"></a><figcaption><b>{html.escape(t)}</b><br>{html.escape(c)}<br><span>'+' &nbsp; '.join(f'<a href="pictures/{n}.{k}">{k.upper()}</a>' for k in kinds)+'</span></figcaption></figure>'


if __name__ == '__main__':
    C = json.loads((safe.RESULTS/'captions.json').read_text()); assert {f.stem for f in P.iterdir()} == {c[0] for c in C['pictures']}
    page = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>RL side test</title><style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1500px;padding:28px;font:18px/1.45 Arial,Helvetica,sans-serif;color:#161616;background:#fff}h1{font-size:36px;margin:0 0 8px}.g{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin-top:22px}figure{margin:0;border:1px solid #dddbd4;border-radius:8px;padding:14px;break-inside:avoid;display:flex;flex-direction:column}figure>a{flex:1;display:flex;align-items:center;justify-content:center}img{max-width:100%;max-height:560px}figcaption{margin-top:10px}a{color:#1a5fae}span{font-size:16px}@media(max-width:800px){.g{grid-template-columns:1fr}}@page{size:A3 portrait;margin:12mm}@media print{body{padding:0;font-size:15px;max-width:none}img{max-height:390px}}
</style></head><body><h1>Side test: RL against our adaptive AI</h1>'''+''.join(f'<p>{html.escape(t)}</p>' for t in C['text'])+'<div class="g">'+''.join(card(*c) for c in C['pictures'])+'</div></body></html>'; (safe.OUT/'OVERVIEW.html').write_text(page); print('overview written')
