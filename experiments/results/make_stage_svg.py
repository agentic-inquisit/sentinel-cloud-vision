"""Combine frcnn_stages.py figures into one SVG: stage | output image, in pipeline order."""
import base64, json, os, re, struct, sys
from html import escape
d = sys.argv[1]
html = open(os.path.join(d, "index.html"), encoding="utf-8").read()
figs = re.findall(r'<figcaption><b>(.*?)</b> · (.*?)</figcaption><img src="(.*?)">', html)
check = re.search(r"</h1><p>(.*?)</p>", html).group(1)
LW, IW, PAD, HEAD = 300, 1100, 16, 70
def size(p):
    with open(p, "rb") as f: h = f.read(24)
    return struct.unpack(">II", h[16:24])
def wrap(t, n=38):
    out, line = [], ""
    for w in t.split():
        if len(line) + len(w) + 1 > n: out.append(line); line = w
        else: line = (line + " " + w).strip()
    return out + [line]
rows, y = [], HEAD
for i, (stage, cap, fn) in enumerate(figs):
    w, h = size(os.path.join(d, fn)); ih = round(IW * h / w); rh = ih + 2 * PAD
    b64 = base64.b64encode(open(os.path.join(d, fn), "rb").read()).decode()
    fill = "#f6f7f9" if i % 2 == 0 else "#ffffff"
    txt = [f'<text x="{PAD}" y="{y+PAD+22}" font-size="20" font-weight="700" fill="#111">{escape(stage)}</text>',
           f'<text x="{PAD}" y="{y+PAD+46}" font-size="13" fill="#555" font-family="monospace">{escape(fn)}</text>']
    txt += [f'<text x="{PAD}" y="{y+PAD+74+k*19}" font-size="14" fill="#333">{escape(l)}</text>' for k, l in enumerate(wrap(cap))]
    rows.append(f'<rect x="0" y="{y}" width="{LW+IW+2*PAD}" height="{rh}" fill="{fill}"/>' + "".join(txt) +
                f'<image x="{LW+PAD}" y="{y+PAD}" width="{IW}" height="{ih}" href="data:image/png;base64,{b64}"/>'
                f'<line x1="0" y1="{y+rh}" x2="{LW+IW+2*PAD}" y2="{y+rh}" stroke="#ddd"/>')
    y += rh
W = LW + IW + 2 * PAD
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{y}" viewBox="0 0 {W} {y}" font-family="system-ui,Segoe UI,Arial,sans-serif">'
       f'<rect width="{W}" height="{y}" fill="#fff"/>'
       f'<text x="{PAD}" y="30" font-size="22" font-weight="700">Faster R-CNN (ResNet-50 FPN, COCO) — stage | output</text>'
       f'<text x="{PAD}" y="54" font-size="14" fill="#555">{escape(check)}</text>'
       f'<line x1="{LW}" y1="{HEAD}" x2="{LW}" y2="{y}" stroke="#ccc"/>' + "".join(rows) + "</svg>")
out = os.path.join(d, "pipeline_stages.svg")
open(out, "w", encoding="utf-8").write(svg)
print(out, len(figs), "rows", f"{W}x{y}px", f"{os.path.getsize(out)/2**20:.1f} MiB")
