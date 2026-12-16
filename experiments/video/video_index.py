"""Step 4b: index the PyroNear2025-V frames (Datasets/pyronear2025/data/{train,val,test}/<sequence>/...).

One row per frame: split, sequence (the folder directly under the split), path, timestamp parsed from the file name
(last YYYY?MM?DDTHH?MM?SS in it, '_' or '-' separators), label file (<frame dir>/labels/<stem>.txt), number of smoke
boxes, source network, and whether the same file name is in the image benchmark (Pyro25) and in which split: the
single-frame detector is trained on those images, so a video test frame that is an image train frame is a leak.
One row per sequence: frame counts, time step, first labelled-smoke time, the hand-marked ignition time from the
repo's fire_truth.json (if any).

Usage: python -I experiments/video/video_index.py --data Datasets/pyronear2025/data --image_index experiments/geo/image_index.csv
         --fire_truth wildfires2025/src/videos/eval/data/fire_truth.json --out experiments/video
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

TS = re.compile(r"(\d{4})[_-](\d{2})[_-](\d{2})[Tt](\d{2})[_-](\d{2})[_-](\d{2})")


def stamp(stem):
    m = TS.findall(stem)
    if not m:
        return None
    y, mo, d, h, mi, s = map(int, m[-1])
    return datetime(y, mo, d, h, mi, s)


def source_of(stem, seq):
    s, q = stem.lower(), seq.lower()
    if q in ("random",):
        return "web"
    if q in ("synthetic", "sythetic"):
        return "synthetic"
    if s.startswith("hpwren") or "mobo" in q or "iqeye" in q:
        return "hpwren"
    if s.startswith("awf") or "axis" in q:
        return "awf"
    # Pyronear 2023 (pyronear_<station>_<cam>) and 2024 (<sdis-07|force-06|sdis-77>_<station>-<azimuth>, folder <station>-<az>)
    if s.startswith(("pyronear", "sdis-", "force-")) or q.startswith("pyronear"):
        return "pyronear"
    if "gupo" in q or "chile" in q or s.startswith("chile") or q.startswith("ptz_"):
        return "chile"
    if s.startswith("adf") or q.startswith("adf"):
        return "adf"
    return "other"


def n_boxes(p):
    if not p.is_file():
        return None
    return sum(1 for ln in p.read_text(errors="replace").splitlines() if len(ln.split()) >= 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--image_index", required=True)
    ap.add_argument("--fire_truth", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(a.image_index, encoding="utf-8") as fh:
        img_split = defaultdict(set)
        for r in csv.DictReader(fh):
            img_split[Path(r["file"]).stem].add(r["split"])
    truth = {e["folder"]: e["ignition_time"] for e in json.load(open(a.fire_truth, encoding="utf-8"))}

    frames, bad_ts = [], []
    for split in ("train", "val", "test"):
        for seq_dir in sorted(p for p in (data / split).iterdir() if p.is_dir()):
            for f in sorted(seq_dir.rglob("*.jpg")):
                if "labels" in f.parent.parts[len(seq_dir.parts):]:
                    continue
                t = stamp(f.stem)
                if t is None:
                    bad_ts.append(str(f))
                lab = f.parent / "labels" / f"{f.stem}.txt"
                nb = n_boxes(lab)
                frames.append(dict(split=split, seq=seq_dir.name, path=str(f.relative_to(data)).replace("\\", "/"),
                                   t="" if t is None else t.isoformat(), nested=int(f.parent != seq_dir),
                                   label_file=int(nb is not None), n_boxes=0 if nb is None else nb,
                                   source=source_of(f.stem, seq_dir.name),
                                   in_image_set="+".join(sorted(img_split.get(f.stem, ())))))
    with open(out / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frames[0]))
        w.writeheader()
        w.writerows(frames)

    by_seq = defaultdict(list)
    for r in frames:
        by_seq[(r["split"], r["seq"])].append(r)
    seqs = []
    for (split, seq), rs in sorted(by_seq.items()):
        ts = sorted(datetime.fromisoformat(r["t"]) for r in rs if r["t"])
        dts = [(b - a).total_seconds() for a, b in zip(ts, ts[1:])]
        smoke = sorted(datetime.fromisoformat(r["t"]) for r in rs if r["t"] and r["n_boxes"] > 0)
        seqs.append(dict(split=split, seq=seq, source=Counter(r["source"] for r in rs).most_common(1)[0][0],
                         n_frames=len(rs), n_label_files=sum(r["label_file"] for r in rs),
                         n_smoke_frames=sum(r["n_boxes"] > 0 for r in rs), n_boxes=sum(r["n_boxes"] for r in rs),
                         nested=int(any(r["nested"] for r in rs)), t_first=ts[0].isoformat() if ts else "",
                         t_last=ts[-1].isoformat() if ts else "", median_step_s=median(dts) if dts else "",
                         t_first_smoke=smoke[0].isoformat() if smoke else "",
                         ignition_fire_truth=truth.get(seq, ""),
                         frames_in_image_train=sum("train" in r["in_image_set"] for r in rs),
                         frames_in_image_any=sum(bool(r["in_image_set"]) for r in rs)))
    with open(out / "sequences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seqs[0]))
        w.writeheader()
        w.writerows(seqs)

    print(f"{len(frames)} frames, {len(seqs)} sequences; {len(bad_ts)} frames without a timestamp {bad_ts[:3]}")
    for split in ("train", "val", "test"):
        ss = [s for s in seqs if s["split"] == split]
        fr = [r for r in frames if r["split"] == split]
        print(f"{split}: {len(ss)} seqs, {len(fr)} frames, {sum(r['label_file'] for r in fr)} label files, "
              f"{sum(r['n_boxes'] for r in fr)} boxes, smoke frames {sum(r['n_boxes'] > 0 for r in fr)}; "
              f"sources {dict(Counter(s['source'] for s in ss))}; with fire_truth {sum(bool(s['ignition_fire_truth']) for s in ss)}; "
              f"frames also in image train {sum('train' in r['in_image_set'] for r in fr)}, in any image split "
              f"{sum(bool(r['in_image_set']) for r in fr)}; seqs with no smoke frame {sum(s['n_smoke_frames'] == 0 for s in ss)}")
    print(f"fire_truth entries not matching a sequence: {sorted(set(truth) - {s['seq'] for s in seqs})[:10]} "
          f"({len(set(truth) - {s['seq'] for s in seqs})})")


if __name__ == "__main__":
    main()
