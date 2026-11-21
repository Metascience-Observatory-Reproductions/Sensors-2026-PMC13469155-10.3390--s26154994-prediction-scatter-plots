"""Consistency checks on the plotted points of Figure 5 that need no random-number generator.

Reads the points CSV (axis units, written by extract_figure_points.py) and compares it with the
article's own numbers (Table 2 yield R2 and RMSE, the 70/15/15 split and the 1280 plot-level yield
labels of Table 1). Run:  python checks.py
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Sensors-2026-PMC13469155-10.3390--s26154994-prediction-scatter-plots.csv"

MODELS = ["Random Forest", "XGBoost", "LSTM", "GRU", "Transformer", "Late Fusion Net",
          "Multimodal Transformer", "DDPG", "PPO", "SAC", "MAION"]
# Table 2 of the article, Yield Prediction: RMSE, R2 (transcribed from the article's table)
TABLE2_RMSE = [0.841, 0.797, 0.758, 0.743, 0.705, 0.680, 0.656, 0.696, 0.671, 0.662, 0.585]
TABLE2_R2 = [0.785, 0.807, 0.822, 0.837, 0.859, 0.869, 0.884, 0.863, 0.877, 0.880, 0.914]


def load():
    rows = list(csv.DictReader(open(POINTS)))
    T = {k: np.array([float(r["True Value"]) for r in rows if int(r["panel"]) == k]) for k in range(1, 12)}
    P = {k: np.array([float(r["Predicted Value"]) for r in rows if int(r["panel"]) == k]) for k in range(1, 12)}
    return T, P


def main():
    T, P = load()
    print("1. Per panel: sample statistics of the plotted points (axis units)")
    print(f"   {'panel':>5} {'model':<24}{'n':>4} {'mean T':>8} {'sd T':>7} {'mean P-T':>9} {'sd P-T':>7} "
          f"{'R2 sample':>9} {'R2 Table2':>9} {'diff':>7} {'sd P-T / RMSE':>14}")
    r2s = []
    for k in range(1, 12):
        t, p = T[k], P[k]
        sse = ((p - t) ** 2).sum()
        r2 = 1 - sse / ((t - t.mean()) ** 2).sum()
        r2s.append(r2)
        print(f"   {k:>5} {MODELS[k - 1]:<24}{len(t):>4} {t.mean():8.3f} {t.std(ddof=1):7.3f} "
              f"{(p - t).mean():9.3f} {(p - t).std(ddof=1):7.3f} {r2:9.4f} {TABLE2_R2[k - 1]:9.3f} "
              f"{r2 - TABLE2_R2[k - 1]:7.4f} {np.sqrt(sse / len(t)) / TABLE2_RMSE[k - 1]:14.2f}")
    d = np.array(r2s) - np.array(TABLE2_R2)
    print(f"   sample R2 minus Table 2 R2: min {d.min():.4f}, max {d.max():.4f}; the plotted points reproduce "
          f"Table 2's R2 to 3 decimals in {int((abs(d) < 0.0005).sum())} of 11 panels")

    print("2. Is the 'True Value' set the same in every panel? (a test set shared by all models would be)")
    gaps = []
    for a in range(1, 12):
        for b in range(a + 1, 12):
            gaps.append(np.abs(np.sort(T[a]) - np.sort(T[b])))
    gaps = np.concatenate(gaps)
    print(f"   |sorted True Values of panel a - panel b| over the 55 panel pairs: median {np.median(gaps):.2f}, "
          f"largest {gaps.max():.1f} axis units (all 0 if the 300 True Values were the same in every panel)")

    print("3. Number of points against the paper's data split")
    print("   Table 1: Plot-level Yield Labels, 1280 records; the paper: split 70%:15%:15% (train:validation:test)")
    print(f"   15% of 1280 = {0.15 * 1280:.0f} test records; points plotted per panel: {len(T[1])}")

    print("4. True Value range per panel (min, max)")
    print("   " + "; ".join(f"{k}: {T[k].min():.1f}, {T[k].max():.1f}" for k in range(1, 12)))

    print("5. Constants recovered from the plotted points when the draws of np.random.seed(42) are used as regressors")
    print("   (T = a + b z over draws 600(k-1)..600(k-1)+299; P - T = s z' over the next 300 draws; R2 = 1 - (s/b)^2)")
    z = np.random.RandomState(42).standard_normal(6600)
    for k in range(1, 12):
        z1, z2 = z[600 * (k - 1):600 * (k - 1) + 300], z[600 * (k - 1) + 300:600 * k]
        b, a = np.polyfit(z1, T[k], 1)
        s2 = np.polyfit(z2, P[k] - T[k], 1)[0]
        print(f"   panel {k:>2}: a = {a:8.4f}, b = {b:7.4f}, s = {s2:7.4f}, R2 = {1 - (s2 / b) ** 2:.4f}")


if __name__ == "__main__":
    main()
