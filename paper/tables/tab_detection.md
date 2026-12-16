**Table 2. Single-frame smoke detection on the test split (536 images; metric of the benchmark: IoU > 0.1, pooled)**

| Model | τ (tuned on val) | Val F1 | Test P | Test R | Test F1 | TP / FP / FN | F1 HPWREN (n = 234) | F1 AWF (n = 89) | F1 Pyronear (n = 149) | F1 Chile (n = 57) | F1 ADF (n = 7) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s, 50 epochs (selected) | 0.06 | 0.785 | 0.723 | 0.723 | 0.723 | 352 / 135 / 135 | 0.725 | 0.667 | 0.722 | 0.796 | 0.727 |
| YOLOv8s, 100 epochs | 0.13 | 0.777 | 0.733 | 0.632 | 0.679 | 308 / 112 / 179 | 0.671 | 0.626 | 0.718 | 0.674 | 0.727 |
| PyroNear2025 paper, YOLOv8s | 0.11 | - | 0.736 | 0.637 | 0.683 | - | - | - | - | - | - |

Training: COCO-initialised YOLOv8s, 640 px, batch 32, seed 0; the run is selected and τ is tuned on validation F1, as in the benchmark paper. Our copy of the benchmark has validation and test swapped relative to the paper's Table 1 and 471 extra unlabelled background images, so the paper row is not on identical test images. n = test images per camera network.
