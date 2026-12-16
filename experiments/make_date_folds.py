"""Date-blocked K-fold split of the HPWREN images of Pyro25 (Step 5e: out-of-fold detector predictions).

Why: the official split is disjoint by fire *event per camera*, but the same fire filmed by other HPWREN cameras sits in
train (Step 5b). Here every HPWREN image (all official splits) gets a block = its Pacific local date, with dates at most
--merge_gap_days apart merged (fires that burn across midnight), and blocks are spread over K folds (greedy, balanced by
image count, deterministic). For fold k:
  heldout_k = HPWREN images of fold k                                   -> predicted by model k (out-of-fold)
  train_k   = official TRAIN images + HPWREN official val/test images, minus heldout_k, minus AWF images dated within
              +-1 day of a fold-k block (an AWF camera may film the same Californian fire; AWF time zone unknown)
  val_k     = official VAL images that are not HPWREN (for best.pt selection and threshold tuning)
Non-HPWREN test images are never used.

Outputs (in --out): folds.csv (every HPWREN image -> block, fold), fold<k>/{train,val,heldout}.txt, fold<k>/data.yaml,
fold<k>/gt/ (label files of the held-out images, for scoring), gt_val/ (labels of val_k), summary printed.
Usage: python -I make_date_folds.py --geo_dir experiments/geo --pyro Datasets/datasets-pyro/Pyro25 --out experiments/date_cv
"""
import argparse
import csv
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

PARIS, PACIFIC = ZoneInfo("Europe/Paris"), ZoneInfo("America/Los_Angeles")  # HPWREN name times are Paris time (Step 5b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True, help="folder with image_index.csv (and tri_gt_rect_fires.csv)")
    ap.add_argument("--pyro", required=True, help="Pyro25 folder with images/{split} and labels/{split}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--merge_gap_days", type=int, default=1)
    ap.add_argument("--awf_buffer_days", type=int, default=1)
    a = ap.parse_args()
    geo, pyro, out = Path(a.geo_dir), Path(a.pyro).resolve(), Path(a.out)
    with open(geo / "image_index.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    hp = [r for r in rows if r["source"] == "hpwren"]
    for r in hp:
        r["date"] = datetime.fromisoformat(r["timestamp"]).replace(tzinfo=PARIS).astimezone(PACIFIC).date()
    dates = sorted({r["date"] for r in hp})
    blocks = [[dates[0]]]
    for d in dates[1:]:
        if (d - blocks[-1][-1]).days <= a.merge_gap_days:
            blocks[-1].append(d)
        else:
            blocks.append([d])
    block_of = {d: bi for bi, b in enumerate(blocks) for d in b}
    n_img = Counter(block_of[r["date"]] for r in hp)

    # greedy balance: biggest block first into the fold with the fewest images (ties -> lowest fold id)
    fold_of_block, load = {}, [0] * a.k
    for bi in sorted(range(len(blocks)), key=lambda b: (-n_img[b], blocks[b][0])):
        f = min(range(a.k), key=lambda i: (load[i], i))
        fold_of_block[bi] = f
        load[f] += n_img[bi]
    for r in hp:
        r["block"] = block_of[r["date"]]
        r["fold"] = fold_of_block[r["block"]]

    def img(r):
        return (pyro / "images" / r["split"] / r["file"]).as_posix()

    def lab(r):
        return pyro / "labels" / r["split"] / (Path(r["file"]).stem + ".txt")

    # 7 HPWREN frames exist under the SAME file name in train and test (re-encoded copies, identical labels).
    # In a held-out list both copies are predicted; Ultralytics names the label file of the first one (list order =
    # sorted path, so test before train) <stem>.txt and of the next one <stem>-2.txt (predictor.py, same-stem rule).
    # pred_name records that name so every image keeps its own prediction.
    for k in range(a.k):
        seen = set()
        for r in sorted((r for r in hp if r["fold"] == k), key=img):
            base, n = Path(r["file"]).stem, 1
            while base in seen:
                n += 1
                base = f"{Path(r['file']).stem}-{n}"
            seen.add(base)
            r["pred_name"] = base
    n_dup = sum(1 for r in hp if r["pred_name"] != Path(r["file"]).stem)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "folds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "split", "site", "camera", "timestamp", "pacific_date", "block",
                                           "block_start", "block_end", "fold", "has_label", "n_boxes", "pred_name"])
        w.writeheader()
        for r in sorted(hp, key=lambda r: (r["fold"], r["timestamp"], r["split"])):
            b = blocks[r["block"]]
            w.writerow(dict(file=r["file"], split=r["split"], site=r["site"], camera=r["camera"], timestamp=r["timestamp"],
                            pacific_date=r["date"], block=r["block"], block_start=b[0], block_end=b[-1], fold=r["fold"],
                            has_label=r["has_label"], n_boxes=r["n_boxes"], pred_name=r["pred_name"]))

    val = [r for r in rows if r["split"] == "val" and r["source"] != "hpwren"]
    gval = out / "gt_val"
    if gval.exists():
        shutil.rmtree(gval)
    gval.mkdir()
    for r in val:
        if lab(r).exists():
            shutil.copy2(lab(r), gval / lab(r).name)

    awf = [r for r in rows if r["source"] == "awf" and r["split"] == "train"]
    fires = []
    if (geo / "tri_gt_rect_fires.csv").exists():
        with open(geo / "tri_gt_rect_fires.csv", encoding="utf-8") as fh:
            fires = list(csv.DictReader(fh))
    fold_of_file = {r["file"]: r["fold"] for r in hp}

    print(f"HPWREN images {len(hp)}, Pacific dates {len(dates)} -> {len(blocks)} blocks "
          f"(longest {max(len(b) for b in blocks)} days); val_k = {len(val)} non-HPWREN val images; "
          f"held-out images whose prediction file gets a -N suffix (same name in two splits): {n_dup}")
    for k in range(a.k):
        held = [r for r in hp if r["fold"] == k]
        kdates = {d for bi, b in enumerate(blocks) if fold_of_block[bi] == k for d in b}
        near = set()
        for d in kdates:
            for s in range(-a.awf_buffer_days, a.awf_buffer_days + 1):
                near.add(d + timedelta(days=s))
        awf_out = [r for r in awf if datetime.fromisoformat(r["timestamp"]).date() in near]
        drop = {img(r) for r in held} | {img(r) for r in awf_out}
        train = [img(r) for r in rows if r["split"] == "train" or (r["source"] == "hpwren" and r["split"] in ("val", "test"))]
        train = [p for p in train if p not in drop]
        d = out / f"fold{k}"
        if (d / "gt").exists():
            shutil.rmtree(d / "gt")
        (d / "gt").mkdir(parents=True)
        for r in held:  # named like the prediction file (pred_name), so the repo's folder-based metric pairs them
            if lab(r).exists():
                shutil.copy2(lab(r), d / "gt" / f"{r['pred_name']}.txt")
        (d / "train.txt").write_text("\n".join(sorted(train)) + "\n", encoding="utf-8")
        (d / "val.txt").write_text("\n".join(sorted(img(r) for r in val)) + "\n", encoding="utf-8")
        (d / "heldout.txt").write_text("\n".join(sorted(img(r) for r in held)) + "\n", encoding="utf-8")
        (d / "data.yaml").write_text(
            f"# date-blocked fold {k} of {a.k} (make_date_folds.py)\n"
            f"train: {(d / 'train.txt').resolve().as_posix()}\nval: {(d / 'val.txt').resolve().as_posix()}\n"
            f"names:\n  0: smoke\n", encoding="utf-8")
        n_fire = sum(1 for f in fires if all(fold_of_file.get(x) == k for x in f["files"].split(";")))
        split_fire = sum(1 for f in fires if k in {fold_of_file.get(x) for x in f["files"].split(";")}
                         and len({fold_of_file.get(x) for x in f["files"].split(";")}) > 1)
        n_hp_train = sum(1 for p in train if Path(p).name.lower().startswith("hpwren"))
        print(f"fold {k}: held-out {len(held)} HPWREN images ({sum(r['has_label'] == '1' for r in held)} labelled, "
              f"{len(kdates)} dates); train {len(train)} (HPWREN {n_hp_train}, AWF dropped {len(awf_out)}); "
              f"triangulated fires inside the fold {n_fire}, cut across folds {split_fire}")


if __name__ == "__main__":
    main()
