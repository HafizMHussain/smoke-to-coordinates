# Step 3c: transfer to new camera views and locations (`y8s_640_e50_b32`, τ 0.06)

Definitions: see the docstring of `experiments/site_transfer.py` (tol ±30°, locations ≤ 1 km; CIs only with ≥ 5 locations per group). Test TP/FP/FN = 352/135/135 (repo function agrees).

Camera ids are spelled differently across sources (e.g. HPWREN `mlnmoboc` vs `ml-n-mobo-c`) and some towers carry two cameras facing the same way (IQeye and Mobotix, colour and monochrome Mobotix), so views are matched by location + direction, not by camera id. HPWREN `mw` shares a tower with `wc` (0.1 km); `ml` = `mlo` is an assumption (manual_sites.csv).

## Test (main)

| network | level | loc | n | boxes | P | R | F1 [95% CI] | TP/FP/FN | dF1 vs same view [95% CI] | km |
|---|---|---|---|---|---|---|---|---|---|---|
| HPWREN | same view | 14 | 226 | 219 | 0.766 | 0.703 | 0.733 [0.65, 0.80] | 154/47/65 | – | – |
| HPWREN | new view | 1 | 8 | 7 | 0.444 | 0.571 | 0.500 | 4/5/3 | -0.233 | – |
| ALERTWildfire | same view | 3 | 14 | 12 | 0.833 | 0.833 | 0.833 | 10/2/2 | – | – |
| ALERTWildfire | new view | 4 | 42 | 40 | 0.656 | 0.525 | 0.583 | 21/11/19 | -0.250 | – |
| ALERTWildfire | direction unknown | 2 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0/2/0 | -0.833 | – |
| ALERTWildfire | new location | 8 | 31 | 25 | 0.667 | 0.800 | 0.727 [0.50, 0.94] | 20/10/5 | -0.106 | 14 (12.4–201)* |
| Pyronear | same view | 3 | 15 | 12 | 0.458 | 0.917 | 0.611 | 11/13/1 | – | – |
| Pyronear | new view | 3 | 16 | 13 | 0.667 | 0.769 | 0.714 | 10/5/3 | +0.103 | – |
| Pyronear | direction unknown | 1 | 118 | 97 | 0.714 | 0.773 | 0.743 | 75/30/22 | +0.131 | – |
| Chile | same view | 1 | 37 | 37 | 0.714 | 0.676 | 0.694 | 25/10/12 | – | – |
| Chile | new view | 1 | 20 | 18 | 1.000 | 1.000 | 1.000 | 18/0/0 | +0.306 | – |
| ADF | new location | 1 | 7 | 7 | 1.000 | 0.571 | 0.727 | 4/0/3 | – | n/a |
| All networks | same view | 21 | 292 | 280 | 0.735 | 0.714 | 0.725 [0.66, 0.78] | 200/72/80 | – | – |
| All networks | new view | 9 | 86 | 78 | 0.716 | 0.679 | 0.697 [0.44, 0.89] | 53/21/25 | -0.027 [-0.29, +0.18] | – |
| All networks | direction unknown | 3 | 120 | 97 | 0.701 | 0.773 | 0.735 | 75/32/22 | +0.011 | – |
| All networks | new location | 9 | 38 | 32 | 0.706 | 0.750 | 0.727 [0.53, 0.91] | 24/10/8 | +0.003 [-0.20, +0.19] | 14 (12.4–201)* |

## Test without the 7 re-encoded copies of training images

| network | level | loc | n | boxes | P | R | F1 [95% CI] | TP/FP/FN | dF1 vs same view [95% CI] | km |
|---|---|---|---|---|---|---|---|---|---|---|
| HPWREN | same view | 14 | 219 | 213 | 0.767 | 0.695 | 0.729 [0.64, 0.79] | 148/45/65 | – | – |
| HPWREN | new view | 1 | 8 | 7 | 0.444 | 0.571 | 0.500 | 4/5/3 | -0.229 | – |
| ALERTWildfire | same view | 3 | 14 | 12 | 0.833 | 0.833 | 0.833 | 10/2/2 | – | – |
| ALERTWildfire | new view | 4 | 42 | 40 | 0.656 | 0.525 | 0.583 | 21/11/19 | -0.250 | – |
| ALERTWildfire | direction unknown | 2 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0/2/0 | -0.833 | – |
| ALERTWildfire | new location | 8 | 31 | 25 | 0.667 | 0.800 | 0.727 [0.46, 0.94] | 20/10/5 | -0.106 | 14 (12.4–201)* |
| Pyronear | same view | 3 | 15 | 12 | 0.458 | 0.917 | 0.611 | 11/13/1 | – | – |
| Pyronear | new view | 3 | 16 | 13 | 0.667 | 0.769 | 0.714 | 10/5/3 | +0.103 | – |
| Pyronear | direction unknown | 1 | 118 | 97 | 0.714 | 0.773 | 0.743 | 75/30/22 | +0.131 | – |
| Chile | same view | 1 | 37 | 37 | 0.714 | 0.676 | 0.694 | 25/10/12 | – | – |
| Chile | new view | 1 | 20 | 18 | 1.000 | 1.000 | 1.000 | 18/0/0 | +0.306 | – |
| ADF | new location | 1 | 7 | 7 | 1.000 | 0.571 | 0.727 | 4/0/3 | – | n/a |
| All networks | same view | 21 | 285 | 274 | 0.735 | 0.708 | 0.721 [0.66, 0.78] | 194/70/80 | – | – |
| All networks | new view | 9 | 86 | 78 | 0.716 | 0.679 | 0.697 [0.44, 0.89] | 53/21/25 | -0.024 [-0.28, +0.18] | – |
| All networks | direction unknown | 3 | 120 | 97 | 0.701 | 0.773 | 0.735 | 75/32/22 | +0.014 | – |
| All networks | new location | 9 | 38 | 32 | 0.706 | 0.750 | 0.727 [0.54, 0.90] | 24/10/8 | +0.006 [-0.19, +0.19] | 14 (12.4–201)* |

## Val + test (τ was tuned on val: the val images favour the model, equally for every level)

| network | level | loc | n | boxes | P | R | F1 [95% CI] | TP/FP/FN | dF1 vs same view [95% CI] | km |
|---|---|---|---|---|---|---|---|---|---|---|
| HPWREN | same view | 19 | 431 | 399 | 0.795 | 0.719 | 0.755 [0.68, 0.82] | 287/74/112 | – | – |
| HPWREN | new view | 2 | 24 | 21 | 0.667 | 0.667 | 0.667 | 14/7/7 | -0.089 | – |
| ALERTWildfire | same view | 4 | 15 | 12 | 0.769 | 0.833 | 0.800 | 10/3/2 | – | – |
| ALERTWildfire | new view | 5 | 50 | 47 | 0.629 | 0.468 | 0.537 [0.25, 0.81] | 22/13/25 | -0.263 | – |
| ALERTWildfire | direction unknown | 7 | 7 | 0 | 0.000 | 0.000 | 0.000 [0.00, 0.00] | 0/4/0 | -0.800 | – |
| ALERTWildfire | new location | 18 | 60 | 45 | 0.642 | 0.756 | 0.694 [0.51, 0.84] | 34/19/11 | -0.106 | 14 (5.6–201)* |
| Pyronear | same view | 3 | 15 | 12 | 0.458 | 0.917 | 0.611 | 11/13/1 | – | – |
| Pyronear | new view | 5 | 27 | 20 | 0.667 | 0.700 | 0.683 [0.53, 0.92] | 14/7/6 | +0.072 | – |
| Pyronear | direction unknown | 2 | 226 | 188 | 0.711 | 0.761 | 0.735 | 143/58/45 | +0.124 | – |
| Chile | same view | 1 | 72 | 66 | 0.803 | 0.742 | 0.772 | 49/12/17 | – | – |
| Chile | new view | 1 | 20 | 18 | 1.000 | 1.000 | 1.000 | 18/0/0 | +0.228 | – |
| ADF | new location | 1 | 7 | 7 | 1.000 | 0.571 | 0.727 | 4/0/3 | – | n/a |
| All networks | same view | 27 | 533 | 489 | 0.778 | 0.730 | 0.753 [0.69, 0.80] | 357/102/132 | – | – |
| All networks | new view | 13 | 121 | 106 | 0.716 | 0.642 | 0.677 [0.48, 0.83] | 68/27/38 | -0.077 [-0.28, +0.09] | – |
| All networks | direction unknown | 9 | 233 | 188 | 0.698 | 0.761 | 0.728 [0.00, 0.74] | 143/62/45 | -0.025 [-0.78, +0.03] | – |
| All networks | new location | 19 | 67 | 52 | 0.667 | 0.731 | 0.697 [0.54, 0.83] | 38/19/14 | -0.056 [-0.23, +0.08] | 14 (5.6–201)* |

## Test, direction tolerance ±15° (no CIs)

| network | level | loc | n | boxes | P | R | F1 [95% CI] | TP/FP/FN | dF1 vs same view [95% CI] | km |
|---|---|---|---|---|---|---|---|---|---|---|
| HPWREN | same view | 14 | 226 | 219 | 0.766 | 0.703 | 0.733 | 154/47/65 | – | – |
| HPWREN | new view | 1 | 8 | 7 | 0.444 | 0.571 | 0.500 | 4/5/3 | -0.233 | – |
| ALERTWildfire | same view | 2 | 13 | 12 | 0.909 | 0.833 | 0.870 | 10/1/2 | – | – |
| ALERTWildfire | new view | 5 | 43 | 40 | 0.636 | 0.525 | 0.575 | 21/12/19 | -0.294 | – |
| ALERTWildfire | direction unknown | 2 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0/2/0 | -0.870 | – |
| ALERTWildfire | new location | 8 | 31 | 25 | 0.667 | 0.800 | 0.727 | 20/10/5 | -0.142 | 14 (12.4–201)* |
| Pyronear | same view | 3 | 15 | 12 | 0.458 | 0.917 | 0.611 | 11/13/1 | – | – |
| Pyronear | new view | 3 | 16 | 13 | 0.667 | 0.769 | 0.714 | 10/5/3 | +0.103 | – |
| Pyronear | direction unknown | 1 | 118 | 97 | 0.714 | 0.773 | 0.743 | 75/30/22 | +0.131 | – |
| Chile | same view | 1 | 37 | 37 | 0.714 | 0.676 | 0.694 | 25/10/12 | – | – |
| Chile | new view | 1 | 20 | 18 | 1.000 | 1.000 | 1.000 | 18/0/0 | +0.306 | – |
| ADF | new location | 1 | 7 | 7 | 1.000 | 0.571 | 0.727 | 4/0/3 | – | n/a |
| All networks | same view | 20 | 291 | 280 | 0.738 | 0.714 | 0.726 | 200/71/80 | – | – |
| All networks | new view | 10 | 87 | 78 | 0.707 | 0.679 | 0.693 | 53/22/25 | -0.033 | – |
| All networks | direction unknown | 3 | 120 | 97 | 0.701 | 0.773 | 0.735 | 75/32/22 | +0.009 | – |
| All networks | new location | 9 | 38 | 32 | 0.706 | 0.750 | 0.727 | 24/10/8 | +0.001 | 14 (12.4–201)* |

## Test, direction tolerance ±45° (no CIs)

| network | level | loc | n | boxes | P | R | F1 [95% CI] | TP/FP/FN | dF1 vs same view [95% CI] | km |
|---|---|---|---|---|---|---|---|---|---|---|
| HPWREN | same view | 14 | 226 | 219 | 0.766 | 0.703 | 0.733 | 154/47/65 | – | – |
| HPWREN | new view | 1 | 8 | 7 | 0.444 | 0.571 | 0.500 | 4/5/3 | -0.233 | – |
| ALERTWildfire | same view | 5 | 29 | 26 | 0.870 | 0.769 | 0.816 | 20/3/6 | – | – |
| ALERTWildfire | new view | 3 | 27 | 26 | 0.524 | 0.423 | 0.468 | 11/10/15 | -0.348 | – |
| ALERTWildfire | direction unknown | 2 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0/2/0 | -0.816 | – |
| ALERTWildfire | new location | 8 | 31 | 25 | 0.667 | 0.800 | 0.727 | 20/10/5 | -0.089 | 14 (12.4–201)* |
| Pyronear | same view | 3 | 15 | 12 | 0.458 | 0.917 | 0.611 | 11/13/1 | – | – |
| Pyronear | new view | 3 | 16 | 13 | 0.667 | 0.769 | 0.714 | 10/5/3 | +0.103 | – |
| Pyronear | direction unknown | 1 | 118 | 97 | 0.714 | 0.773 | 0.743 | 75/30/22 | +0.131 | – |
| Chile | same view | 1 | 37 | 37 | 0.714 | 0.676 | 0.694 | 25/10/12 | – | – |
| Chile | new view | 1 | 20 | 18 | 1.000 | 1.000 | 1.000 | 18/0/0 | +0.306 | – |
| ADF | new location | 1 | 7 | 7 | 1.000 | 0.571 | 0.727 | 4/0/3 | – | n/a |
| All networks | same view | 23 | 307 | 294 | 0.742 | 0.714 | 0.728 | 210/73/84 | – | – |
| All networks | new view | 8 | 71 | 64 | 0.683 | 0.672 | 0.677 | 43/20/21 | -0.051 | – |
| All networks | direction unknown | 3 | 120 | 97 | 0.701 | 0.773 | 0.735 | 75/32/22 | +0.007 | – |
| All networks | new location | 9 | 38 | 32 | 0.706 | 0.750 | 0.727 | 24/10/8 | -0.001 | 14 (12.4–201)* |

## Test locations by level

| network | level | location: images |
|---|---|---|
| HPWREN | same view | bh: 8, bl2: 15, bm: 15, lp: 56, mg: 16, ml: 8, mlo: 15, mw: 7, om: 20, pi: 8, sm: 16, smertcs10: 8, smertcs8: 7, so: 8, syp: 8, tp: 4, wc: 7 |
| HPWREN | new view | so: 8 |
| ALERTWildfire | same view | bighill: 1, heavenly: 6, mcclelland: 7 |
| ALERTWildfire | new view | baldca: 13, noaa: 8, peavine: 6, virginia: 15 |
| ALERTWildfire | direction unknown | cave: 1, lamoille2: 1 |
| ALERTWildfire | new location | alta: 1, delano: 1, geyserpeak: 7, jackspeakut: 1, lincoln: 8, loop1: 6, wallsburg: 1, winters1: 6 |
| Pyronear | same view | brison: 8, marguerite: 1, st-peray: 6 |
| Pyronear | new view | cabanelle: 7, ferion: 8, salaunes-1: 1 |
| Pyronear | direction unknown | cabanelle: 118 |
| Chile | same view | gupo: 37 |
| Chile | new view | mostazal: 20 |
| ADF | new location | adf-1320: 7 |
