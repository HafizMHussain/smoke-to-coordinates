"""Step 4c: run the frozen single-frame detector on every video frame (the first stage of YOLO + CNN-LSTM).

Settings = the benchmark's prediction settings used for the image runs (conf 0.01, NMS IoU 0.01, image size stored in
the checkpoint); the paper freezes YOLO at tau_d = 0.01 for the video model. Frames are decoded here (the Windows
long-path prefix is needed for some Chile frames) and passed to Ultralytics as arrays, in batches.
Output CSV: one row per box: path (relative to --data), xc, yc, w, h (normalised), conf. A frame with no box has no row;
<out>.done lists the number of frames processed.
Usage: python -I experiments/video/detect_frames.py --frames experiments/video/frames.csv --data Datasets/pyronear2025/data
         --weights experiments/y8s_640_e50_b32/train/y8s_640_e50_b32/weights/best.pt --out experiments/video/dets_e50.csv
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def longp(p):
    s = str(Path(p).resolve())
    return "\\\\?\\" + s if os.name == "nt" else s


def read(p):
    with open(longp(p), "rb") as fh:
        return cv2.imdecode(np.frombuffer(fh.read(), np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--iou", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    data = Path(a.data)
    with open(a.frames, encoding="utf-8") as fh:
        paths = [r["path"] for r in csv.DictReader(fh)]
    model = YOLO(a.weights)
    t0, n_box = time.time(), 0
    with open(a.out, "w", newline="", encoding="utf-8") as fo, ThreadPoolExecutor(8) as pool:
        w = csv.writer(fo)
        w.writerow(["path", "xc", "yc", "w", "h", "conf"])
        nxt = pool.map(read, [data / p for p in paths[:a.batch]])
        for i in range(0, len(paths), a.batch):
            imgs = list(nxt)
            if i + a.batch < len(paths):
                nxt = pool.map(read, [data / p for p in paths[i + a.batch:i + 2 * a.batch]])
            res = model.predict(imgs, conf=a.conf, iou=a.iou, verbose=False)  # fp32, as the image runs
            for p, r in zip(paths[i:i + a.batch], res):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for (xc, yc, bw, bh), c in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                    w.writerow([p, f"{xc:.6f}", f"{yc:.6f}", f"{bw:.6f}", f"{bh:.6f}", f"{c:.5f}"])
                    n_box += 1
            if (i // a.batch) % 100 == 0:
                done = i + len(imgs)
                print(f"{done}/{len(paths)} frames, {n_box} boxes, {done / (time.time() - t0):.0f} frames/s", flush=True)
    Path(str(a.out) + ".done").write_text(f"{len(paths)} frames, {n_box} boxes, {time.time() - t0:.0f} s\n")
    print(f"done: {len(paths)} frames, {n_box} boxes in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
