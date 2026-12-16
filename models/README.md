# Trained models

The weights are not stored in git. They are attached to release **v1.0.0** of this repository (Releases page), together with [`SHA256SUMS.txt`](SHA256SUMS.txt). Check a download with `sha256sum -c SHA256SUMS.txt` (Linux, macOS, Git Bash) or `Get-FileHash <file> -Algorithm SHA256` (PowerShell).

## Smoke detectors

All detectors are YOLOv8s (Ultralytics 8.4.231) initialised from the COCO weights `yolov8s.pt` and trained on the PyroNear2025 image benchmark (Pyro25 subset; Lostanlen et al., 2025) with the benchmark recipe: one class (`smoke`), image size 640, batch 32, optimizer `auto` (AdamW), seed 0, no early stopping. Each file is the `best.pt` of its run (best validation fitness). τ is the confidence threshold tuned on the validation images for F1 under the benchmark rule (a prediction is a true positive if IoU > 0.1 with an unmatched labelled box).

| File | Run | Training images | Validation images | τ | Used in the paper |
|---|---|---|---|---|---|
| `detector_y8s_640_e50_b32.pt` | **selected detector**, 50 epochs | official train split (3,675) | official val split (488) | 0.06 | Tables 2, 3, S2; Figs. 1, 5; official-split rows of Table 4 |
| `detector_y8s_640_e100_b32.pt` | 100 epochs (other grid point) | official train split | official val split | 0.13 | Table 2 |
| `detector_date_cv_fold{0..4}.pt` | date-blocked CV, 50 epochs | official train + HPWREN val/test images, minus the fold's date blocks and the ALERTWildfire images within ±1 day of them | the 267 non-HPWREN val images | 0.18, 0.16, 0.16, 0.17, 0.15 | Tables 4 (A), 5, S1, S4; Fig. 8 |
| `detector_location_cv_fold{0..4}.pt` | tower-blocked CV, 50 epochs | official train + HPWREN val/test images, minus the fold's towers and any other camera within 1 km of them | the 267 non-HPWREN val images | 0.13, 0.18, 0.10, 0.15, 0.08 | Tables 4 (B), 5, S1, S4 |

Held-out sets: the date blocks of each fold are listed in [`experiments/date_cv/folds.csv`](../experiments/date_cv/folds.csv); the towers of each fold in [`experiments/location_cv/folds.csv`](../experiments/location_cv/folds.csv):

| Fold | Held-out HPWREN towers |
|---|---|
| 0 | ml+mlo, om, sjh, smertcs3, tp |
| 1 | bh, bm, dwpgm, lp, marconi |
| 2 | rm, sdsc, sm, so, sp, wilson |
| 3 | bl2, hp, mg, pi, vo |
| 4 | 69bravo, cp, lo, mw+wc, sclm, smertcs8+9+10, syp |

Use (the benchmark predicts at confidence 0.01 with NMS IoU 0.01 and keeps boxes with confidence ≥ τ):

```python
from ultralytics import YOLO

model = YOLO("detector_y8s_640_e50_b32.pt")
result = model.predict("image.jpg", imgsz=640, conf=0.06, iou=0.01)[0]
print(result.boxes.xywhn, result.boxes.conf)
```

## Temporal filter

`video_lstm_e50.pt` is the head of the video model (`TemporalHead` in [`experiments/video/train_lstm.py`](../experiments/video/train_lstm.py)): for each box of the selected detector (confidence ≥ 0.01), crops around the box in the current and the three previous frames of the clip are encoded by a frozen ImageNet ResNet50 (2,048 features per frame); a one-layer LSTM (hidden size 256), dropout 0.2 and a linear layer give the smoke score. It was trained on the PyroNear2025 video training split (Adam, learning rate 1e-4, weight decay 1e-4, cosine schedule, batch 64); the file holds the epoch with the lowest validation loss (epoch 2; validation AP 0.815, ROC AUC 0.867). It is used in Table 3 and Fig. 5.

```python
import torch

ckpt = torch.load("video_lstm_e50.pt", map_location="cpu", weights_only=True)
# dict with "state_dict", "epoch" and "args"; load ckpt["state_dict"] into TemporalHead
```

## Licence

The detectors are fine-tuned from Ultralytics YOLOv8s, which is distributed under AGPL-3.0; the weights are released under the same licence (see [`LICENSE`](../LICENSE)).
