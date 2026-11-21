"""Read the plotted points of Figure 5 (page 23) out of the article PDF and convert them to axis units.

Needs PyMuPDF and the article PDF saved as sources/10.3390--s26154994.pdf (open access, not
redistributed with this repository). Writes:

  axes.csv      the grid lines (axis tick positions in PDF points) of each panel with their tick label
  <name>.csv    one row per plotted point: panel, point number, PDF x/y (pt) and the value read off
                each axis (x = "Predicted Value", y = "True Value")

How it works: each sample is a filled circle (eight Bezier segments, 1.6 pt wide); its centre is the
centre of its bounding box. The PDF draws the 300 samples of a panel in order, then one legend marker.
Each panel has light-grey grid lines at the ticks; the tick labels are matched to them and
value = a + b * coordinate is fitted by least squares per panel and axis (largest tick residual printed).
Run:  python extract_figure_points.py
"""
import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26154994.pdf"
OUT = HERE / "Sensors-2026-PMC13469155-10.3390--s26154994-prediction-scatter-plots.csv"
AXES = HERE / "axes.csv"
PAGE = 23


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    dots, hgrid, vgrid = [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        r, ops = d["rect"], "".join(it[0] for it in d["items"])
        if d.get("type") == "fs" and ops == "cccccccc" and abs(r.width - 1.6) < 0.2:
            dots.append((order, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d.get("type") == "s" and ops == "l" and d.get("color") and min(d["color"]) > 0.6:
            if r.height == 0 and 70 < r.width < 85:
                hgrid.append((r.x0, r.x1, r.y0))     # horizontal grid line -> y tick
            elif r.width == 0 and 70 < r.height < 85:
                vgrid.append((r.y0, r.y1, r.x0))     # vertical grid line -> x tick
    # panels: runs of consecutive drawing orders; 300 samples then one legend marker
    runs = [[dots[0]]]
    for a, b in zip(dots, dots[1:]):
        (runs.append([b]) if b[0] - a[0] > 1 else runs[-1].append(b))
    panels = [r for r in runs if len(r) == 300]
    legend = [r[0] for r in runs if len(r) == 1]
    words = page.get_text("words")
    titles = {}
    rows = sorted({round(p[0][2], -1) for p in panels})
    print(f"{len(dots)} circles: {len(panels)} panels of 300 samples + {len(legend)} legend markers")
    out, axes = [], []
    for k, pn in enumerate(panels):
        xs = np.array([d[1] for d in pn]); ys = np.array([d[2] for d in pn])
        xc, yc = xs.mean(), ys.mean()
        # the panel's own grid lines: the box that contains the samples' centre
        hh = [h for h in hgrid if h[0] < xc < h[1]]
        left, right = hh[0][0], hh[0][1]
        vv = [v for v in vgrid if v[0] < yc < v[1] and left < v[2] < right]
        top, bottom = vv[0][0], vv[0][1]
        hg = [g for g in hh if top < g[2] < bottom]
        vg = vv
        fits = {}
        for axis, grid in (("x", vg), ("y", hg)):
            pts = []
            for g in grid:
                pos = g[2]
                if axis == "y":   # label immediately left of the box, same height
                    lab = [w for w in words if abs((w[1] + w[3]) / 2 - pos) < 2.5 and g[0] - 25 < w[2] < g[0] + 0.5
                           and re.fullmatch(r"\d+", w[4])]
                else:             # label immediately below the box, same x
                    lab = [w for w in words if abs((w[0] + w[2]) / 2 - pos) < 3 and g[1] - 2 < w[1] < g[1] + 14
                           and re.fullmatch(r"\d+", w[4])]
                if lab:
                    pts.append((pos, float(lab[0][4])))
            pos = np.array([p[0] for p in pts]); val = np.array([p[1] for p in pts])
            b, a = np.polyfit(pos, val, 1)
            fits[axis] = (a, b)
            res = np.abs(a + b * pos - val).max()
            print(f"panel {k + 1}: {axis} axis {len(pts)} ticks, value = {a:.4f} + {b:.6f} * pt, largest tick residual {res:.4f}")
            for p in pts:
                axes.append({"panel": k + 1, "axis": axis, "tick_pt": f"{p[0]:.4f}", "tick_label": f"{p[1]:g}"})
        for i, (o, x, y) in enumerate(pn, 1):
            out.append({"panel": k + 1, "point": i, "draw_order": o, "x_pt": f"{x:.5f}", "y_pt": f"{y:.5f}",
                        "Predicted Value": f"{fits['x'][0] + fits['x'][1] * x:.5f}",
                        "True Value": f"{fits['y'][0] + fits['y'][1] * y:.5f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes[0])); w.writeheader(); w.writerows(axes)
    print(f"wrote {OUT.name}: {len(out)} points in {len(panels)} panels; wrote {AXES.name}")


if __name__ == "__main__":
    main()
