"""Overlay the generated values on Figure 5 (page 23) of the article PDF.

Left: the figure as published. Right: the same figure with
  - a red ring around every plotted point that replay.py reproduces (both axes within TOL),
  - a black + at the generated value (x = generated Predicted Value, y = generated True Value, each
    converted to PDF points with the panel's own axis calibration),
  - a grey ring around every plotted point that is not reproduced (none in this figure),
  - one label per panel with its draws and constants.
Also writes a close-up of one panel. Needs PyMuPDF, NumPy and matplotlib; run replay.py first
(it writes compare.csv). Writes overlays/figure_5_overlay.png and overlays/figure_5_zoom_maion.png.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import MODELS, R2, TOL  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26154994.pdf"
POINTS = HERE / "Sensors-2026-PMC13469155-10.3390--s26154994-prediction-scatter-plots.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
RED = "#d62728"


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    gen = {(int(r["panel"]), int(r["point"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    d = []
    for r in csv.DictReader(open(POINTS)):
        g = gen[(int(r["panel"]), int(r["point"]))]
        d.append({"panel": int(r["panel"]), "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                  "px": float(r["Predicted Value"]), "ty": float(r["True Value"]),
                  "gx": float(g["Predicted Value_generated"]), "gy": float(g["True Value_generated"]),
                  "dx": float(g["Predicted Value_published"]) - float(g["Predicted Value_generated"]),
                  "dy": float(g["True Value_published"]) - float(g["True Value_generated"])})
    for k in range(1, 12):
        pts = [r for r in d if r["panel"] == k]
        bx, ax = np.polyfit([r["px"] for r in pts], [r["x"] for r in pts], 1)   # x_pt = ax + bx * value
        by, ay = np.polyfit([r["ty"] for r in pts], [r["y"] for r in pts], 1)
        for r in pts:
            r["gx_pt"], r["gy_pt"] = ax + bx * r["gx"], ay + by * r["gy"]
            r["ok"] = abs(r["dx"]) <= TOL and abs(r["dy"]) <= TOL
    return d


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    page = fitz.open(PDF)[22]
    xs, ys = [r["x"] for r in d], [r["y"] for r in d]
    clip = fitz.Rect(min(xs) - 28, min(ys) - 24, max(xs) + 16, max(ys) + 24)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    ok = [r for r in d if r["ok"]]
    bad = [r for r in d if not r["ok"]]
    w_in = 7.2
    h_in = w_in * clip.height / clip.width + 1.0
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=150)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 5 as published", fontsize=11)
    axes[1].set_title(f"Figure 5: {len(ok)} of {len(d)} points reproduced by NumPy seed 42, normal draws", fontsize=11)
    ax = axes[1]
    if bad:
        ax.scatter([r["x"] for r in bad], [r["y"] for r in bad], s=14, facecolors="none", edgecolors="0.55", linewidths=0.5)
    ax.scatter([r["x"] for r in ok], [r["y"] for r in ok], s=14, facecolors="none", edgecolors=RED, linewidths=0.5)
    ax.scatter([r["gx_pt"] for r in ok], [r["gy_pt"] for r in ok], s=7, marker="+", color="black", linewidths=0.4)
    for k in range(1, 12):
        pts = [r for r in ok if r["panel"] == k]
        if not pts:
            continue
        s = 20 * np.sqrt(1 - R2[k - 1])
        lab = f"draws {600 * (k - 1)}-{600 * k - 1}\nT = 100 + 20 z\nP = T + {s:.2f} z'"
        # top-left corner of the panel box: above the diagonal band, where the panel is empty
        ax.annotate(lab, (min(r["x"] for r in d if r["panel"] == k) - 3, min(r["y"] for r in d if r["panel"] == k) - 1),
                    ha="left", va="top", fontsize=5, color=RED,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.3, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published point, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label=f"published point, not reproduced ({len(bad)})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    worst = max(max(abs(r["dx"]), abs(r["dy"])) for r in d)
    fig.text(0.5, 0.045, f"largest |published - generated| in this figure: {worst:.5f} axis units "
             "(T = True Value, P = Predicted Value, z = normal draw)", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.1, wspace=0.03)
    fig.savefig(OUT / "figure_5_overlay.png")
    plt.close(fig)

    # close-up of the MAION panel (panel 11)
    pts = [r for r in d if r["panel"] == 11]
    cx, cy = [r["x"] for r in pts], [r["y"] for r in pts]
    zc = fitz.Rect(min(cx) - 6, min(cy) - 6, max(cx) + 6, max(cy) + 6)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(6, 6 * zc.height / zc.width + 0.6), dpi=130)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    okp = [r for r in pts if r["ok"]]
    axz.scatter([r["x"] for r in okp], [r["y"] for r in okp], s=45, facecolors="none", edgecolors=RED, linewidths=0.6)
    axz.scatter([r["gx_pt"] for r in okp], [r["gy_pt"] for r in okp], s=30, marker="+", color="black", linewidths=0.6)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title(f"Figure 5, MAION panel (close-up): {len(okp)} of {len(pts)} points reproduced\n"
                  "red ring = published point, black + = generated value (draws 6000-6599)", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_5_zoom_maion.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
