"""Regenerate the plotted points of Figure 5 (page 23) of the article with NumPy only.

One program, one seed, drawn in order. For each of the 11 panels (models, in page order):
  True Value      = 100 + 20 z                      (300 normal draws)
  Predicted Value = True Value + 20 sqrt(1 - R2) z' (the next 300 normal draws)
with np.random.seed(42). Compares every plotted point (read from the article PDF by
extract_figure_points.py, in axis units) with the generated value, writes compare.csv and exits
non-zero unless every point is within TOL of its generated value.

TOL: the figure has no printed digits; the PDF stores point positions as 32-bit floats and the axes
are calibrated from grid lines, so published values are known to about 0.001 axis units.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Sensors-2026-PMC13469155-10.3390--s26154994-prediction-scatter-plots.csv"
TOL = 0.001

MODELS = ["Random Forest", "XGBoost", "LSTM", "GRU", "Transformer", "Late Fusion Net",
          "Multimodal Transformer", "DDPG", "PPO", "SAC", "MAION"]
R2 = [0.781, 0.806, 0.827, 0.836, 0.858, 0.872, 0.887, 0.861, 0.876, 0.882, 0.914]


def generate():
    np.random.seed(42)
    out = []
    for model, r2 in zip(MODELS, R2):
        true = np.random.normal(100, 20, 300)
        noise = np.random.normal(0, 20 * np.sqrt(1 - r2), 300)
        out.append((true, true + noise))
    return out


def main():
    gen = generate()
    pts = list(csv.DictReader(open(POINTS)))
    rows, worst, bad = [], 0.0, 0
    for r in pts:
        k, i = int(r["panel"]) - 1, int(r["point"]) - 1
        row = {"panel": k + 1, "model": MODELS[k], "point": i + 1,
               "stream_position_true": 600 * k + i, "stream_position_noise": 600 * k + 300 + i}
        for col, g in (("True Value", gen[k][0][i]), ("Predicted Value", gen[k][1][i])):
            p = float(r[col])
            d = p - g
            row[f"{col}_published"] = repr(p)
            row[f"{col}_generated"] = repr(float(g))
            row[f"{col}_diff"] = "0" if d == 0 else f"{d:.2e}"
            worst = max(worst, abs(d))
            bad += abs(d) > TOL
        rows.append(row)
    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = 2 * len(rows)
    print(f"largest |published - generated|: {worst:.5f} axis units (tolerance {TOL})")
    print(f"{n - bad} of {n} plotted values reproduced (True Value and Predicted Value, 11 panels x 300 points)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
