# Location-blocked CV (HPWREN, 5 folds of whole camera towers)

Metric: benchmark rule (IoU > 0.1, pooled P/R/F1). Official-split model: `y8s_640_e50_b32` (tau 0.06). Folds done: [0, 1, 2, 3, 4] of [0, 1, 2, 3, 4]; date-blocked CV folds done: [0, 1, 2, 3, 4] (fold taus {0: 0.18, 1: 0.16, 2: 0.16, 3: 0.17, 4: 0.15}).

## Per fold (held-out = all HPWREN images of the fold's tower locations)

| fold | locations | n held-out | tau (fold val) | val F1 | held-out P | R | F1 | TP/FP/FN | F1 at tau 0.06 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | ml+mlo, om, sjh, smertcs3, tp | 462 | 0.13 | 0.769 | 0.874 | 0.539 | **0.667** | 229/33/196 | 0.661 |
| 1 | bh, bm, dwpgm, lp, marconi | 459 | 0.18 | 0.800 | 0.791 | 0.562 | **0.657** | 239/63/186 | 0.632 |
| 2 | rm, sdsc, sm, so, sp, wilson | 457 | 0.10 | 0.788 | 0.826 | 0.541 | **0.654** | 218/46/185 | 0.644 |
| 3 | bl2, hp, mg, pi, vo | 456 | 0.15 | 0.813 | 0.772 | 0.532 | **0.630** | 210/62/185 | 0.635 |
| 4 | 69bravo, cp, lo, mw+wc, sclm, smertcs10+smertcs8+smertcs9, syp | 462 | 0.08 | 0.774 | 0.902 | 0.729 | **0.806** | 293/32/109 | 0.798 |

**Pooled location-OOF (2296 HPWREN images):** at the fold taus P | R | F1 | TP/FP/FN = 0.834 | 0.580 | **0.684** | 1189/236/861; at tau 0.06: 0.718 | 0.633 | **0.673** | 1298/509/752


## Same images, two training designs

(A) reference = official-split model (tau 0.06); (B) reference = date-blocked CV (never saw the image's date block; at its own fold tau in (a), at the official tau in (b)). Location-OOF never saw the image's tower: (a) at its fold tau, (b) at the official tau. dF1 = location-OOF - reference; 95% CI by cluster bootstrap over tower locations.

| comparison | images | n (locations) | reference F1 (a) | location-OOF F1 (a) | dF1 (a) [95% CI] | reference F1 (b) | location-OOF F1 (b) | dF1 (b) [95% CI] |
|---|---|---|---|---|---|---|---|---|
| (A) vs official | official val+test | 455 (18) | 0.751 | 0.719 | -0.031 [-0.069, +0.009] | 0.751 | 0.706 | -0.045 [-0.078, -0.005] |
| (A) vs official | official test | 234 (14) | 0.725 | 0.689 | -0.036 [-0.074, +0.021] | 0.725 | 0.664 | -0.061 [-0.104, -0.003] |
| (B) vs date-blocked CV | all HPWREN images | 2296 (28) | 0.687 | 0.684 | -0.003 [-0.019, +0.017] | 0.702 | 0.673 | -0.029 [-0.045, -0.004] |
| (B) vs date-blocked CV | official train images | 1841 (28) | 0.679 | 0.675 | -0.004 [-0.022, +0.016] | 0.691 | 0.664 | -0.026 [-0.043, -0.003] |

## Per location (tau 0.06 for both designs; all HPWREN images)

| location | fold | images | smoke boxes | date-OOF F1 | location-OOF F1 | dF1 |
|---|---|---|---|---|---|---|
| om | 0 | 291 | 276 | 0.643 | 0.613 | -0.030 |
| lp | 1 | 270 | 259 | 0.655 | 0.593 | -0.063 |
| rm | 2 | 203 | 177 | 0.700 | 0.702 | +0.003 |
| pi | 3 | 169 | 146 | 0.697 | 0.613 | -0.084 |
| smertcs10+smertcs8+smertcs9 | 4 | 166 | 145 | 0.832 | 0.782 | -0.050 |
| mw+wc | 4 | 152 | 131 | 0.825 | 0.759 | -0.067 |
| hp | 3 | 129 | 112 | 0.651 | 0.628 | -0.023 |
| sm | 2 | 115 | 105 | 0.721 | 0.656 | -0.065 |
| ml+mlo | 0 | 113 | 98 | 0.811 | 0.788 | -0.023 |
| bh | 1 | 113 | 100 | 0.680 | 0.622 | -0.058 |
| bl2 | 3 | 77 | 67 | 0.803 | 0.803 | +0.000 |
| sp | 2 | 76 | 66 | 0.475 | 0.460 | -0.015 |
| mg | 3 | 66 | 57 | 0.491 | 0.462 | -0.030 |
| lo | 4 | 66 | 58 | 0.817 | 0.889 | +0.071 |
| bm | 1 | 61 | 53 | 0.727 | 0.804 | +0.077 |
| syp | 4 | 40 | 35 | 0.771 | 0.762 | -0.010 |
| so | 2 | 39 | 34 | 0.714 | 0.618 | -0.096 |
| tp | 0 | 36 | 32 | 0.561 | 0.640 | +0.079 |
| smertcs3 | 0 | 16 | 14 | 0.400 | 0.545 | +0.145 |
| sdsc | 2 | 16 | 14 | 0.400 | 0.421 | +0.021 |
| 69bravo | 4 | 16 | 14 | 0.824 | 0.828 | +0.004 |
| vo | 3 | 15 | 13 | 0.846 | 0.774 | -0.072 |
| cp | 4 | 15 | 13 | 0.870 | 0.923 | +0.054 |
| dwpgm | 1 | 8 | 7 | 0.875 | 1.000 | +0.125 |
| wilson | 2 | 8 | 7 | 0.824 | 0.857 | +0.034 |
| marconi | 1 | 7 | 6 | 0.800 | 0.800 | +0.000 |
| sclm | 4 | 7 | 6 | 0.800 | 0.857 | +0.057 |
| sjh | 0 | 6 | 5 | 0.667 | 1.000 | +0.333 |

Locations where location-OOF F1 < date-OOF F1: 14 of 28.

OOF prediction files merged: 2083 -> experiments\location_cv\oof\labels (all boxes) and experiments\location_cv\oof_tau\labels (>= fold tau; taus {0: 0.13, 1: 0.18, 2: 0.1, 3: 0.15, 4: 0.08})
