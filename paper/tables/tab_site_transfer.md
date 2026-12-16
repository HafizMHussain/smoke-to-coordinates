**Table S1. Detection on test images by how new the camera is to the detector (model y8s_640_e50_b32, τ 0.06; benchmark metric)**

| Network | Camera relative to training | Locations | Test images | Smoke boxes | P | R | F1 [95% CI] | TP / FP / FN | ΔF1 vs same view [95% CI] | Nearest training camera, km: median over images (range) |
|---|---|---|---|---|---|---|---|---|---|---|
| HPWREN | same view | 14 | 226 | 219 | 0.766 | 0.703 | 0.733 [0.65, 0.80] | 154 / 47 / 65 | – | – |
| HPWREN | new view | 1 | 8 | 7 | 0.444 | 0.571 | 0.500 | 4 / 5 / 3 | -0.233 | – |
| ALERTWildfire | same view | 3 | 14 | 12 | 0.833 | 0.833 | 0.833 | 10 / 2 / 2 | – | – |
| ALERTWildfire | new view | 4 | 42 | 40 | 0.656 | 0.525 | 0.583 | 21 / 11 / 19 | -0.250 | – |
| ALERTWildfire | direction unknown | 2 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0 / 2 / 0 | -0.833 | – |
| ALERTWildfire | new location | 8 | 31 | 25 | 0.667 | 0.800 | 0.727 [0.50, 0.94] | 20 / 10 / 5 | -0.106 | 14 (12.4–201)* |
| Pyronear | same view | 3 | 15 | 12 | 0.458 | 0.917 | 0.611 | 11 / 13 / 1 | – | – |
| Pyronear | new view | 3 | 16 | 13 | 0.667 | 0.769 | 0.714 | 10 / 5 / 3 | +0.103 | – |
| Pyronear | direction unknown | 1 | 118 | 97 | 0.714 | 0.773 | 0.743 | 75 / 30 / 22 | +0.131 | – |
| Chile | same view | 1 | 37 | 37 | 0.714 | 0.676 | 0.694 | 25 / 10 / 12 | – | – |
| Chile | new view | 1 | 20 | 18 | 1.000 | 1.000 | 1.000 | 18 / 0 / 0 | +0.306 | – |
| ADF | new location | 1 | 7 | 7 | 1.000 | 0.571 | 0.727 | 4 / 0 / 3 | – | n/a |
| All networks | same view | 21 | 292 | 280 | 0.735 | 0.714 | 0.725 [0.66, 0.78] | 200 / 72 / 80 | – | – |
| All networks | new view | 9 | 86 | 78 | 0.716 | 0.679 | 0.697 [0.44, 0.89] | 53 / 21 / 25 | -0.027 [-0.29, +0.18] | – |
| All networks | direction unknown | 3 | 120 | 97 | 0.701 | 0.773 | 0.735 | 75 / 32 / 22 | +0.011 | – |
| All networks | new location | 9 | 38 | 32 | 0.706 | 0.750 | 0.727 [0.53, 0.91] | 24 / 10 / 8 | +0.003 [-0.20, +0.19] | 14 (12.4–201)* |

Same view: a training image from the same location (cameras ≤ 1 km apart where coordinates are known, otherwise the station name) with a viewing direction within ±30° (azimuth in the file name) or, without an azimuth, the same camera id. New view: the location is in training but no training image looks that way. Direction unknown: the location is in training but its training images carry no comparable direction (Pyronear 2024 names give a pan angle, 2023 names only a camera number). New location: no training camera of that network there.
95% CIs by a cluster bootstrap over locations (2,000 resamples), shown only where every group involved has at least 5 locations; ΔF1 compares with the same network's same-view images, resampling the two groups independently. Nearest training camera: distance to the closest training location of the same network; n/a = no coordinates; * = coordinates for only part of the images.
Seven HPWREN test images are re-encoded copies of training images (same view); without them, see experiments/site_transfer/site_transfer_summary.md.
