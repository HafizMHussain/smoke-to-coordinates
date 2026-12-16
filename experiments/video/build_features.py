"""Step 4d: crop every detector box over its temporal context and cache frozen ResNet50 features.

Recipe of the PyroNear2025 paper (YOLO + CNN-LSTM): the single-frame detector frozen at tau_d = 0.01 proposes boxes;
around each box the current frame and the previous frames (context = 4 frames in total) are cropped and encoded by an
ImageNet ResNet50; an LSTM (1 layer, 256 hidden) classifies smoke / no smoke.
- crop window: the repo's eval expansion (vidlib.expand_box) of the box in the current frame, applied to all 4 frames
- context frames: the 3 previous frames of the same clip; at a clip start the earliest available frame is repeated
  (the repo cannot score a box without full context; padding lets the model score early frames too)
- crops resized to 224 x 224, ImageNet normalisation, ResNet50 (torchvision IMAGENET1K_V1, the repo's eval weights)
  up to global average pooling -> 2048 features; the backbone stays in eval mode (frozen, BatchNorm statistics fixed;
  the repo's train.py let them drift)
- label of a box: 1 if it overlaps a labelled smoke box of its frame (IoU > 0.1, the benchmark rule), else 0
Outputs per split: <out>/feat_<split>.npy (float16, N x 4 x 2048) and <out>/samples_<split>.csv.
Usage: python -I experiments/video/build_features.py --frames experiments/video/frames.csv --dets experiments/video/dets_e50.csv
         --data Datasets/pyronear2025/data --out experiments/video/features
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vidlib import expand_box, gt_boxes, load_clips, load_dets, on_smoke, read_rgb  # noqa: E402

CTX = 4
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop224(img, win):
    x1, y1, x2, y2 = win
    h, w = img.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    c = img[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if c.shape[0] > 224 or c.shape[1] > 224 else cv2.INTER_LINEAR
    c = cv2.resize(c, (224, 224), interpolation=interp).astype(np.float32) / 255.0
    return ((c - MEAN) / STD).transpose(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch", type=int, default=64, help="samples per ResNet batch (x 4 crops)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.to(dev).eval()
    dets = load_dets(a.dets)
    for split in a.splits.split(","):
        clips = load_clips(a.frames, splits=(split,))
        n_total = sum(len(dets.get(p, ())) for c in clips.values() for _, p, _ in c["frames"])
        feat = np.lib.format.open_memmap(out / f"feat_{split}.npy", mode="w+", dtype=np.float16,
                                         shape=(n_total, CTX, 2048))
        rows, buf, n, t0 = [], [], 0, time.time()

        def flush():
            nonlocal n, buf
            if not buf:
                return
            x = torch.from_numpy(np.stack([c for s in buf for c in s])).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                f = net(x).float().cpu().numpy().reshape(len(buf), CTX, 2048)
            feat[n:n + len(buf)] = f.astype(np.float16)
            n += len(buf)
            buf = []

        for ci, (cid, c) in enumerate(sorted(clips.items())):
            fr = c["frames"]
            cache = {}
            for i, (t, rel, _) in enumerate(fr):
                boxes = dets.get(rel, [])
                if not boxes:
                    continue
                idx = [max(0, j) for j in range(i - CTX + 1, i + 1)]
                for j in set(idx):
                    if j not in cache:
                        cache[j] = read_rgb(data / fr[j][1])
                for k in [k for k in cache if k < i - CTX + 1]:
                    del cache[k]
                img = cache[i]
                h, w = img.shape[:2]
                gts = gt_boxes(data, rel)
                for (xc, yc, bw, bh, conf) in boxes:
                    win = expand_box(int((xc - bw / 2) * w), int((yc - bh / 2) * h), int((xc + bw / 2) * w),
                                     int((yc + bh / 2) * h), w, h)
                    buf.append([crop224(cache[j], win) for j in idx])
                    rows.append([len(rows), cid, rel, t.isoformat(), f"{xc:.6f}", f"{yc:.6f}", f"{bw:.6f}", f"{bh:.6f}",
                                 f"{conf:.5f}", int(on_smoke((xc, yc, bw, bh), gts)),
                                 int(c["ignition"] is not None and t >= c["ignition"]), min(i, CTX - 1), c["source"]])
                    if len(buf) >= a.batch:
                        flush()
            if ci % 50 == 0:
                print(f"{split}: clip {ci}/{len(clips)}, {len(rows)}/{n_total} samples, {time.time() - t0:.0f} s",
                      flush=True)
        flush()
        assert n == len(rows) == n_total, (n, len(rows), n_total)
        feat.flush()
        with open(out / f"samples_{split}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["i", "clip", "path", "t", "xc", "yc", "w", "h", "conf", "y", "post", "ctx", "source"])
            wr.writerows(rows)
        pos = sum(r[9] for r in rows)
        print(f"{split}: {len(rows)} samples ({pos} on smoke) from {len(clips)} clips in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
