# Grid summary: y8s_640

Selection = best **validation** F1 (paper protocol). Metric = paper's (IoU > 0.1, pooled P/R/F1) at the val-tuned threshold tau.

| run | epochs | batch | tau | val_F1 | test_P | test_R | test_F1 | TP | FP | FN | selected_on_val |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y8s_640_e50_b32 | 50 | 32 | 0.060 | 0.785 | 0.723 | 0.723 | 0.723 | 352 | 135 | 135 | <-- best val F1 |
| y8s_640_e100_b32 | 100 | 32 | 0.130 | 0.777 | 0.733 | 0.632 | 0.679 | 308 | 112 | 179 |  |

Test F1 per camera network:

| run | F1_hpwren | F1_awf | F1_pyronear | F1_chile | F1_adf |
|---|---|---|---|---|---|
| y8s_640_e50_b32 | 0.725 | 0.667 | 0.722 | 0.796 | 0.727 |
| y8s_640_e100_b32 | 0.671 | 0.626 | 0.718 | 0.674 | 0.727 |

Paper (YOLOv8s trained on PyroNear2025-I only, its test split): P 0.736 / R 0.637 / F1 0.683 at tau 0.11
Caveat: our Drive copy has val/test swapped vs the paper's Table 1 and 471 extra background images, so the test sets are not identical.
