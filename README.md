# Reproducing data in "Sensor-Based Cross-Modal Spatiotemporal Alignment and Causal Profit Modeling for Agricultural Input Optimization" with a random number generator

**Summary**

- All 3,300 points of the 11 prediction scatter panels of Figure 5 (page 23), in both coordinates, equal the output of NumPy's legacy generator seeded with 42: 6,600 of 6,600 plotted values (`python replay.py`).
- The recipe for each panel (a model) is `True Value = 100 + 20 z` (300 draws), then `Predicted Value = True Value + 20 sqrt(1 - R2) z'` (the next 300 draws). The panels follow each other in the stream, 600 draws each.
- The caption presents the panels as "Prediction scatter matrix of different models" and the y axis is labelled "True Value". The paper does not say the points were simulated.
- The R2 values of the recipe (0.781, 0.806, ..., 0.914) are close to the yield R2 of Table 2, and for MAION equal to it (0.914), but they differ from it for the ten other models.

## Paper

Fu Z, Zhang Y, Yu S, Lv W, Ru S, Wang W, Song Y. "Sensor-Based Cross-Modal Spatiotemporal Alignment and Causal Profit Modeling for Agricultural Input Optimization". *Sensors* 2026; 26(15): 4994.
DOI: [10.3390/s26154994](https://doi.org/10.3390/s26154994). Europe PMC: [PMC13469155](https://europepmc.org/article/PMC/PMC13469155).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 5 is a 4 x 3 matrix of scatter plots (11 panels: Random Forest, XGBoost, LSTM, GRU, Transformer, Late Fusion Net, Multimodal Transformer, DDPG, PPO, SAC, MAION), each with 300 points, "Predicted Value" on the x axis and "True Value" on the y axis. The points are vector circles in the article PDF, so there are no printed digits: `extract_figure_points.py` reads their positions and converts them to axis units with each panel's grid lines. The result is `Sensors-2026-PMC13469155-10.3390--s26154994-prediction-scatter-plots.csv`.

What the paper says (Section 4.2, Prediction Performance Comparison, and the caption):

> "Figure 5. Prediction scatter matrix of different models with 95% confidence ellipses and the y = x reference line, showing that MAION produces predictions more closely aligned with the true values."

Section 3.1, Data Collection: "The data used in this study were collected from the Smart Agriculture Demonstration Base in the Hetao Irrigation District, Wuyuan County, Bayannur City, Inner Mongolia Autonomous Region, China, together with supplementary online data sources." Section 4.1.1: "the dataset was split into training, validation, and test sets at a ratio of 70%:15%:15%" and "random seeds were fixed in all experiments" (about training). Data Availability Statement: "The data presented in this study are available on request from the corresponding author." No sentence says that the plotted values were generated.

## Finding

```python
import numpy as np

models = ["Random Forest", "XGBoost", "LSTM", "GRU", "Transformer", "Late Fusion Net",
          "Multimodal Transformer", "DDPG", "PPO", "SAC", "MAION"]
r2 = [0.781, 0.806, 0.827, 0.836, 0.858, 0.872, 0.887, 0.861, 0.876, 0.882, 0.914]

np.random.seed(42)
for model, r in zip(models, r2):
    true_value = np.random.normal(100, 20, 300)                    # y axis, "True Value"
    noise = np.random.normal(0, 20 * np.sqrt(1 - r), 300)
    predicted_value = true_value + noise                           # x axis, "Predicted Value"
    print(model, true_value[0], predicted_value[0])
```

- Every panel has the same true-value distribution (mean 100, SD 20), each panel drawing its own 300 values; the draws are consecutive, 600 per panel, from stream position 0 to 6599.
- `Predicted Value` is `True Value` plus noise of SD `20 sqrt(1 - R2)`, so the unrounded sums are plotted. R2 is a three-decimal constant per panel.
- The replay screen found only the y axis (3,300 values, 11 blocks, positions 0-6299 in steps of 600). The x axis is a sum of two blocks, so no single-block match exists; the `rngdetect screen` of the 11 columns (`screen/`) reported nothing.
- The paper does not say that the plotted values were simulated.

Run `python replay.py`; it ends with: `6600 of 6600 plotted values reproduced (True Value and Predicted Value, 11 panels x 300 points)`. The tolerance is 0.001 axis units (largest difference 0.00076), see Technical notes.

## Published vs generated values

<table>
<tr><th>Panel</th><th>Model</th><th>Draws (true, noise)</th><th>Noise SD</th><th>R&sup2; in the recipe</th><th>R&sup2; in Table 2 (yield)</th><th>Points reproduced</th><th>Largest |diff|</th></tr>
<tr><td>1</td><td>Random Forest</td><td>0-299, 300-599</td><td>9.3595</td><td>0.781</td><td>0.785</td><td>300 of 300</td><td>0.00025</td></tr>
<tr><td>2</td><td>XGBoost</td><td>600-899, 900-1199</td><td>8.8091</td><td>0.806</td><td>0.807</td><td>300 of 300</td><td>0.00030</td></tr>
<tr><td>3</td><td>LSTM</td><td>1200-1499, 1500-1799</td><td>8.3187</td><td>0.827</td><td>0.822</td><td>300 of 300</td><td>0.00032</td></tr>
<tr><td>4</td><td>GRU</td><td>1800-2099, 2100-2399</td><td>8.0994</td><td>0.836</td><td>0.837</td><td>300 of 300</td><td>0.00069</td></tr>
<tr><td>5</td><td>Transformer</td><td>2400-2699, 2700-2999</td><td>7.5366</td><td>0.858</td><td>0.859</td><td>300 of 300</td><td>0.00053</td></tr>
<tr><td>6</td><td>Late Fusion Net</td><td>3000-3299, 3300-3599</td><td>7.1554</td><td>0.872</td><td>0.869</td><td>300 of 300</td><td>0.00070</td></tr>
<tr><td>7</td><td>Multimodal Transformer</td><td>3600-3899, 3900-4199</td><td>6.7231</td><td>0.887</td><td>0.884</td><td>300 of 300</td><td>0.00041</td></tr>
<tr><td>8</td><td>DDPG</td><td>4200-4499, 4500-4799</td><td>7.4565</td><td>0.861</td><td>0.863</td><td>300 of 300</td><td>0.00076</td></tr>
<tr><td>9</td><td>PPO</td><td>4800-5099, 5100-5399</td><td>7.0427</td><td>0.876</td><td>0.877</td><td>300 of 300</td><td>0.00050</td></tr>
<tr><td>10</td><td>SAC</td><td>5400-5699, 5700-5999</td><td>6.8702</td><td>0.882</td><td>0.880</td><td>300 of 300</td><td>0.00032</td></tr>
<tr><td>11</td><td>MAION</td><td>6000-6299, 6300-6599</td><td>5.8652</td><td>0.914</td><td>0.914</td><td>300 of 300</td><td>0.00039</td></tr>
</table>

First three and last two points of the first and last panels (the rest is in `compare.csv`):

<table>
<tr><th rowspan="2">Panel</th><th rowspan="2">Point</th><th colspan="2">True Value (y axis)</th><th colspan="2">Predicted Value (x axis)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Random Forest</td><td>1</td><td>109.934</td><td>109.934</td><td>102.175</td><td>102.175</td></tr>
<tr><td>Random Forest</td><td>2</td><td>97.235</td><td>97.235</td><td>91.992</td><td>91.992</td></tr>
<tr><td>Random Forest</td><td>3</td><td>112.954</td><td>112.954</td><td>119.948</td><td>119.948</td></tr>
<tr><td>Random Forest</td><td>299</td><td>116.257</td><td>116.257</td><td>112.099</td><td>112.099</td></tr>
<tr><td>Random Forest</td><td>300</td><td>112.592</td><td>112.593</td><td>116.124</td><td>116.124</td></tr>
<tr><td>MAION</td><td>1</td><td>77.718</td><td>77.718</td><td>76.419</td><td>76.419</td></tr>
<tr><td>MAION</td><td>2</td><td>87.381</td><td>87.381</td><td>78.930</td><td>78.930</td></tr>
<tr><td>MAION</td><td>3</td><td>81.159</td><td>81.159</td><td>86.782</td><td>86.782</td></tr>
<tr><td>MAION</td><td>299</td><td>93.065</td><td>93.065</td><td>82.710</td><td>82.710</td></tr>
<tr><td>MAION</td><td>300</td><td>88.284</td><td>88.284</td><td>98.495</td><td>98.495</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value; grey ring: published point not reproduced (there is none).

![Figure 5: 3300 of 3300 points reproduced](overlays/figure_5_overlay.png)

Figure 5 of Fu et al. 2026 (CC BY 4.0), with markers added.

![Figure 5, MAION panel: 300 of 300 points reproduced](overlays/figure_5_zoom_maion.png)

Close-up of the MAION panel of Figure 5 of Fu et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. The fit of the plotted True Values on the draws of positions 600(k-1)...600k-1 gives intercept 100.000 and slope 20.0000 in all 11 panels (check 5); the recipe constants are round numbers, and the noise slopes are `20 sqrt(1 - R2)` for R2 = 0.781, 0.806, 0.827, 0.836, 0.858, 0.872, 0.887, 0.861, 0.876, 0.882, 0.914 to four decimals.
2. The R2 computed from the 300 plotted points is 0.7908 (Random Forest) to 0.9044 (MAION); it differs from Table 2's yield R2 by -0.018 to +0.009, and matches it to three decimals in no panel (check 1).
3. The 300 True Values differ between panels (median gap between sorted values of two panels 1.58 axis units, largest 33.1), although all models would be evaluated on the same test set (check 2).
4. 15% of the 1,280 plot-level yield labels of Table 1 is 192 records; 300 points are plotted per panel (check 3).
5. The residual SD of the points divided by the yield RMSE of Table 2 is 10.2 to 11.3, not a constant (check 1); the units of the yield are not stated.

## Not explained

- Why the recipe's R2 values differ from Table 2's (0.781 vs 0.785, 0.827 vs 0.822, 0.872 vs 0.869, and so on); only MAION (0.914) agrees.
- Why 300 points are plotted per panel when the stated test split gives about 192 records, and why every panel has its own True Values.
- The 95% confidence ellipses and the y = x lines were not tested. Figures 6-8 and Tables 2-7 were not tested against the stream beyond the original screen, which reported no other finding for this paper.
- Stream positions after 6599 are not accounted for.

## Open checks

- Whether the test records and the models' predictions exist (the data are "available on request").
- Whether the same stream draws other numbers of the paper (the Figure 6 bars, Figure 8 box plots, the ± values of Table 2).

## Technical notes

- The replay kit's own check read "1 of 3286 values reproduced": it compares positions in PDF points to 1e-8, but the PDF stores positions as 32-bit floats. In axis units the differences are at most 0.00076, and the constants are round (100, 20), so `replay.py` uses 0.001 axis units.
- `np.random.normal` in the legacy generator draws pairs by the polar method and caches one value. Every call here draws 300 (even) values, so the cache is empty at each call and the blocks equal consecutive `standard_normal` stream positions (generator `numpy_legacy:normal:even`).
- Axis calibration: the grid lines of each panel are matched to their tick labels and a line is fitted per axis (largest tick residual 0.0001 axis units).

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

- [Sensors-2026-PMC13165761-10.3390--s26092877-pest-density-figures](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13165761-10.3390--s26092877-pest-density-figures): Zhang Y, Chen J, Zeng X, Chen R, Chen L, Xiao S, Song Y. "A Multimodal UAV-IoT Sensing Framework for Intelligent Pest Density Estimation in Smart Agricultural Systems". *Sensors* 2026; 26(9): 2877. Shared author: Yihong Song (China Agricultural University). That repository reports "true" against "predicted" scatter panels of the same kind, also from NumPy seed 42, with a predicted value built from the printed R2 of each panel.
- [Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots): Shi L, Chen Z, Li C, Hu Y, Wang X, Wang H, Song Y. "An AI-Driven Dual-Spectral Vision-Language Sensing Framework for Intelligent Agricultural Phenotyping". *Sensors* 2026; 26(7): 2045. Shared author: Yihong Song (China Agricultural University). That repository reports figure dots equal to NumPy seed-42 normal draws.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam0' | `np.random.seed(42)`, then `272.1456367923732 + -9.421830996280269 * np.random.standard_normal(300)` | — | 0–299 | 0 of 298 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam2' | `np.random.seed(42)`, then `267.7123489302283 + -10.257107530468815 * np.random.standard_normal(900)` | — | 600–899 | 0 of 300 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam3' | `np.random.seed(42)`, then `270.42904090468335 + -11.501895220029375 * np.random.standard_normal(1500)` | — | 1200–1499 | 0 of 300 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam4' | `np.random.seed(42)`, then `269.26527946396095 + -10.481861152097192 * np.random.standard_normal(2100)` | — | 1800–2099 | 0 of 298 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam5' | `np.random.seed(42)`, then `369.4279047061658 + -10.576987300816475 * np.random.standard_normal(2700)` | — | 2400–2699 | 0 of 299 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam6' | `np.random.seed(42)`, then `368.3530424996568 + -10.072514893361522 * np.random.standard_normal(3300)` | — | 3000–3299 | 0 of 298 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam7' | `np.random.seed(42)`, then `370.1687811276258 + -10.946336877144775 * np.random.standard_normal(3900)` | — | 3600–3899 | 0 of 299 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam8' | `np.random.seed(42)`, then `364.46230947731016 + -11.937193402643352 * np.random.standard_normal(4500)` | — | 4200–4499 | 1 of 299 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam9' | `np.random.seed(42)`, then `469.42777922356873 + -10.868540094665772 * np.random.standard_normal(5100)` | — | 4800–5099 | 0 of 298 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam10' | `np.random.seed(42)`, then `465.4715427985721 + -10.790866967730215 * np.random.standard_normal(5700)` | — | 5400–5699 | 0 of 299 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13469155.1/PMC13469155.1.pdf [page 23], y 'p23-fam11' | `np.random.seed(42)`, then `464.5366471066586 + -11.094317458149794 * np.random.standard_normal(6300)` | — | 6000–6299 | 0 of 298 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13469155-10.3390--s26154994-prediction-scatter-plots.csv` | the plotted points of Figure 5 in axis units, with PDF coordinates |
| `axes.csv` | grid-line positions and tick labels used for the calibration |
| `extract_figure_points.py` | reads the points and axes from `sources/10.3390--s26154994.pdf` |
| `replay.py` | regenerates every point with NumPy and writes `compare.csv` |
| `compare.csv` | published, generated and difference for every value |
| `checks.py` | consistency checks without a generator (and the constants fit) |
| `make_overlays.py`, `overlays/` | overlay figures |
| `screen/` | `rngdetect screen` of the 11 Predicted Value columns (no match) |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--s26154994.pdf (open access, not redistributed)
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (funding statement). "This research was funded by National Natural Science Foundation of China grant number 61202479."
