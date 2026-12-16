**Table 4. Detection on held-out dates and held-out towers: the same HPWREN images under different training designs**

| Held out | Reference | HPWREN images | n (clusters) | Reference F1 (τ 0.06) | Held-out F1 (τ 0.06) | ΔF1 [95% CI] | Reference F1 (own τ) | Held-out F1 (fold τ) | ΔF1 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A. date block | official split | official test | 234 (28 blocks) | 0.725 | 0.735 | +0.010 [-0.050, +0.068] | 0.725 | 0.706 | -0.019 [-0.083, +0.043] |
| A. date block | official split | official val + test | 455 (47 blocks) | 0.751 | 0.746 | -0.005 [-0.043, +0.035] | 0.751 | 0.716 | -0.035 [-0.076, +0.006] |
| A. date block | official split |   date block also in official training | 409 (40 blocks) | 0.789 | 0.787 | -0.002 [-0.042, +0.038] | 0.789 | 0.750 | -0.039 [-0.082, +0.005] |
| A. date block | official split |   date block not in official training | 46 (7 blocks) | 0.390 | 0.364 | -0.026 [-0.166, +0.091] | 0.390 | 0.361 | -0.029 [-0.140, +0.059] |
| B. tower location | official split | official test | 234 (14 locations) | 0.725 | 0.664 | -0.061 [-0.104, -0.003] | 0.725 | 0.689 | -0.036 [-0.074, +0.021] |
| B. tower location | official split | official val + test | 455 (18 locations) | 0.751 | 0.706 | -0.045 [-0.078, -0.005] | 0.751 | 0.719 | -0.031 [-0.069, +0.009] |
| B. tower location | date-blocked CV | all HPWREN images | 2296 (28 locations) | 0.702 | 0.673 | -0.029 [-0.045, -0.004] | 0.687 | 0.684 | -0.003 [-0.019, +0.017] |

A. Pooled date-blocked out-of-fold over all 2,296 HPWREN images: F1 0.687 (P 0.866, R 0.569) at the fold τ (0.15-0.18); F1 0.702 (P 0.752, R 0.659) at τ 0.06.
B. Pooled location-blocked out-of-fold over all 2,296 HPWREN images: F1 0.684 (P 0.834, R 0.580) at the fold τ (0.08-0.18); F1 0.673 (P 0.718, R 0.633) at τ 0.06.
Official split = the benchmark's event-level split (the same fire, seen from other cameras, can be in training; 93% of test images come from towers also in training). A: 5 folds of Pacific-date blocks (dates <= 1 day apart merged); each image is scored by the model that never saw its date block. B: 5 folds of whole tower locations (28 locations; cameras <= 1 km apart merged); each image is scored by the model that never saw its tower. Fold τ is tuned on non-HPWREN validation images; the official model's own τ is 0.06. ΔF1 = held out - reference; 95% CI by cluster bootstrap over the clusters (date blocks in A, tower locations in B).
