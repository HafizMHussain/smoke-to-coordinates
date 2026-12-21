# Models

The weights are attached to [release v1.0.0](https://github.com/HafizMHussain/smoke-to-coordinates/releases/tag/v1.0.0). Checksums are in [`SHA256SUMS.txt`](SHA256SUMS.txt).

| File | Model | Threshold τ |
|---|---|---|
| `detector_y8s_640_e50_b32.pt` | selected detector (50 epochs) | 0.06 |
| `detector_y8s_640_e100_b32.pt` | 100-epoch run | 0.13 |
| `detector_date_cv_fold{0..4}.pt` | date-blocked cross-validation | 0.18, 0.16, 0.16, 0.17, 0.15 |
| `detector_location_cv_fold{0..4}.pt` | tower-blocked cross-validation | 0.13, 0.18, 0.10, 0.15, 0.08 |
| `video_lstm_e50.pt` | temporal filter (`TemporalHead` in `experiments/video/train_lstm.py`) | – |

The detectors are YOLOv8s trained from COCO weights on the PyroNear2025 images (640 px, batch 32). The folds are listed in `experiments/date_cv/folds.csv` and `experiments/location_cv/folds.csv`.

```python
from ultralytics import YOLO

model = YOLO("detector_y8s_640_e50_b32.pt")
result = model.predict("image.jpg", imgsz=640, conf=0.06, iou=0.01)[0]
```

Licence: AGPL-3.0, as Ultralytics YOLOv8.
