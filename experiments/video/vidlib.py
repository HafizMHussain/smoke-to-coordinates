"""Shared helpers for the video model (Step 4): clips, ground truth, the crop window, image reading.

Clip = the frames of one leaf folder (a sequence folder, or a nested event folder of the Chile cameras) sorted by time
and cut wherever two frames are more than MAX_GAP_S apart (ALERTWildfire "sequences" are single images hours apart;
the Pyronear 2024 folders mix many days). Frames without a timestamp (web and synthetic images) belong to no clip.
Ignition of a clip = its first frame with a labelled smoke box (equal to the repo's hand-marked fire_truth.json time
for 44 of the 45 test videos it covers); a clip with no labelled smoke has no ignition (a no-fire clip).
"""
import csv
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

MAX_GAP_S = 600


def longp(p):
    s = str(Path(p).resolve())
    return "\\\\?\\" + s if os.name == "nt" else s


def read_rgb(p):
    with open(longp(p), "rb") as fh:
        img = cv2.imdecode(np.frombuffer(fh.read(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def gt_boxes(data, rel):
    """Labelled smoke boxes (xc, yc, w, h normalised) of one frame; [] if no label file."""
    p = Path(data) / rel
    lab = p.parent / "labels" / f"{p.stem}.txt"
    if not os.path.isfile(longp(lab)):
        return []
    with open(longp(lab), encoding="utf-8", errors="replace") as fh:
        out = []
        for ln in fh:
            v = ln.split()
            if len(v) >= 5:
                out.append(tuple(map(float, v[1:5])))
        return out


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def on_smoke(box, gts, thr=0.1):
    return any(iou(box, g) > thr for g in gts)


def expand_box(x1, y1, x2, y2, img_w, img_h, percentage=0.1):
    """Crop window around a detection, exactly as the repo's eval (src/videos/eval/utils/file_processor.py)."""
    area = img_w * img_h * percentage
    wx = (area / ((y2 - y1) + 1)) ** 0.5
    hy = (area / ((x2 - x1) + 1)) ** 0.5
    return (int(max(0, x1 - wx / 2)), int(max(0, y1 - hy / 2)), int(min(img_w, x2 + wx / 2)),
            int(min(img_h, y2 + hy / 2)))


def load_clips(frames_csv, splits=("train", "val", "test")):
    """-> {clip_id: dict(split, source, leaf, frames=[(t, rel_path, n_boxes)])}, sorted by time."""
    leaves = defaultdict(list)
    meta = {}
    with open(frames_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] not in splits or not r["t"]:
                continue
            leaf = r["path"].rsplit("/", 1)[0]
            leaves[leaf].append((datetime.fromisoformat(r["t"]), r["path"], int(r["n_boxes"])))
            meta[leaf] = (r["split"], r["source"], r["seq"])
    clips = {}
    for leaf, fr in sorted(leaves.items()):
        fr.sort()
        k, cur = 0, [fr[0]]
        for prev, f in zip(fr, fr[1:]):
            if (f[0] - prev[0]).total_seconds() > MAX_GAP_S:
                clips[f"{leaf}#{k}"] = cur
                k, cur = k + 1, []
            cur.append(f)
        clips[f"{leaf}#{k}"] = cur
    out = {}
    for cid, fr in clips.items():
        split, source, seq = meta[cid.rsplit("#", 1)[0]]
        ign = next((t for t, _, nb in fr if nb > 0), None)
        out[cid] = dict(split=split, source=source, seq=seq, frames=fr, ignition=ign)
    return out


def load_dets(dets_csv):
    """-> {rel_path: [(xc, yc, w, h, conf)]}"""
    d = defaultdict(list)
    with open(dets_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d[r["path"]].append((float(r["xc"]), float(r["yc"]), float(r["w"]), float(r["h"]), float(r["conf"])))
    return d
