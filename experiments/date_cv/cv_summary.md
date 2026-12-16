# Date-blocked CV (HPWREN, 5 folds) vs the official split

Metric: paper rule (IoU > 0.1, pooled P/R/F1). Official-split model: `y8s_640_e50_b32` (tau 0.06, tuned on its val).

## Per fold (held-out = HPWREN images of that fold's date blocks)

| fold | n held-out | tau (fold val) | val F1 | held-out P | R | F1 | TP/FP/FN | F1 at tau 0.06 |
|---|---|---|---|---|---|---|---|---|
| 0 | 461 | 0.18 | 0.806 | 0.878 | 0.572 | **0.693** | 230/32/172 | 0.710 |
| 1 | 458 | 0.16 | 0.791 | 0.860 | 0.572 | **0.687** | 233/38/174 | 0.706 |
| 2 | 457 | 0.16 | 0.814 | 0.875 | 0.537 | **0.666** | 217/31/187 | 0.683 |
| 3 | 460 | 0.17 | 0.815 | 0.834 | 0.567 | **0.675** | 236/47/180 | 0.693 |
| 4 | 460 | 0.15 | 0.805 | 0.884 | 0.596 | **0.712** | 251/33/170 | 0.718 |

**Pooled out-of-fold (2296 HPWREN images):** at the fold taus P | R | F1 | TP/FP/FN = 0.866 | 0.569 | **0.687** | 1167/181/883; at tau 0.06: 0.752 | 0.659 | **0.702** | 1350/445/700

## Same images, two training designs

official = trained on the official split (same fire from other cameras can be in train), tau 0.06 tuned on its val (which includes the HPWREN val images: the 'val' rows favour it). OOF = date-blocked fold model that never saw that date block, (a) at its fold tau (tuned on non-HPWREN val) and (b) at the official tau 0.06 (same threshold: isolates the training-data effect). dF1 = OOF - official, 95% CI by cluster bootstrap over date blocks.

| images | n | official P | R | F1 | TP/FP/FN | OOF (a) P | R | F1 | TP/FP/FN | dF1 (a) [95% CI] | OOF (b) P | R | F1 | TP/FP/FN | dF1 (b) [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 234 (28 blocks) | 0.752 | 0.699 | **0.725** | 158/52/68 | 0.881 | 0.588 | **0.706** | 133/18/93 | -0.019 [-0.083, +0.043] | 0.798 | 0.681 | **0.735** | 154/39/72 | +0.010 [-0.050, +0.068] |
| val | 221 (26 blocks) | 0.831 | 0.737 | **0.781** | 143/29/51 | 0.895 | 0.613 | **0.728** | 119/14/75 | -0.054 [-0.112, -0.000] | 0.785 | 0.732 | **0.757** | 142/39/52 | -0.024 [-0.086, +0.033] |
| val+test | 455 (47 blocks) | 0.788 | 0.717 | **0.751** | 301/81/119 | 0.887 | 0.600 | **0.716** | 252/32/168 | -0.035 [-0.076, +0.006] | 0.791 | 0.705 | **0.746** | 296/78/124 | -0.005 [-0.043, +0.035] |
| val+test, date block seen in train | 409 (40 blocks) | 0.827 | 0.755 | **0.789** | 286/60/93 | 0.913 | 0.636 | **0.750** | 241/23/138 | -0.039 [-0.082, +0.005] | 0.834 | 0.744 | **0.787** | 282/56/97 | -0.002 [-0.042, +0.038] |
| val+test, date block unseen in train | 46 (7 blocks) | 0.417 | 0.366 | **0.390** | 15/21/26 | 0.550 | 0.268 | **0.361** | 11/9/30 | -0.029 [-0.140, +0.059] | 0.389 | 0.341 | **0.364** | 14/22/27 | -0.026 [-0.166, +0.091] |
| test, date block seen in train | 206 (24 blocks) | 0.785 | 0.746 | **0.765** | 150/41/51 | 0.914 | 0.637 | **0.751** | 128/12/73 | -0.015 [-0.083, +0.050] | 0.855 | 0.736 | **0.791** | 148/25/53 | +0.026 [-0.032, +0.083] |
| test, date block unseen in train | 28 (4 blocks) | 0.421 | 0.320 | **0.364** | 8/11/17 | 0.455 | 0.200 | **0.278** | 5/6/20 | -0.086 [-0.300, +0.036] | 0.300 | 0.240 | **0.267** | 6/14/19 | -0.097 [-0.292, +0.036] |

Check (OK): official model on all HPWREN test images here TP/FP/FN 158/52/68 vs its run's results_test_hpwren.csv 158/52/68.

Official HPWREN TEST images that also exist in the official TRAIN folder under the same name (re-encoded copies of the same frame, identical labels): 7 (hpwren_figlib_bhwmobocX01000_2019_06_10T22_19_16.jpg ... hpwren_figlib_bhwmobocX01000_2019_06_10T22_51_16.jpg).

HPWREN official val+test images whose date block also has HPWREN images in the official TRAIN split: 409/455 (90%).

OOF prediction files merged: 2064 -> experiments\date_cv\oof\labels (all boxes) and experiments\date_cv\oof_tau\labels (boxes >= fold tau; taus {0: 0.18, 1: 0.16, 2: 0.16, 3: 0.17, 4: 0.15})
