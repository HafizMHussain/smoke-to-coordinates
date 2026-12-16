"""Location-blocked K-fold split of the HPWREN images of Pyro25: hold out whole camera towers.

Why: 93 % of the official test images come from camera locations that are also in training (Step 3c), so the benchmark
cannot say how the detector does at a tower it has never seen. Here every HPWREN image (all official splits) gets a
location = its camera site, with sites <= --loc_km apart merged (single linkage; e.g. wc and mw share a tower; the assumed
code ml has mlo's coordinates). Sites without coordinates are their own location. Locations are spread over K folds
(greedy, balanced by image count, deterministic). For fold k:
  heldout_k = HPWREN images of fold k's locations                       -> predicted by model k (out-of-fold)
  train_k   = official TRAIN images + HPWREN official val/test images, minus heldout_k, minus images of any OTHER
              network's camera within --loc_km of a fold-k location (AWF 'woodson' is on the wc/mw tower)
  val_k     = official VAL images that are not HPWREN (for best.pt selection and threshold tuning)
Non-HPWREN test images are never used. Other towers' views of the same fire stay in training: the date-blocked CV showed
that this does not measurably change detection scores (Step 5e), and removing them would confound tower and date.

Outputs (in --out), same layout as make_date_folds.py so run_date_cv.ps1 -CvName location_cv can run it:
folds.csv, fold<k>/{train,val,heldout}.txt, fold<k>/data.yaml, fold<k>/gt/, gt_val/.
Usage: python -I make_location_folds.py --geo_dir experiments/geo --pyro Datasets/datasets-pyro/Pyro25 --out experiments/location_cv
"""
import argparse
import csv
import math
import shutil
from collections import Counter
from pathlib import Path


def hav_km(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True, help="folder with image_index.csv and sites.csv")
    ap.add_argument("--pyro", required=True, help="Pyro25 folder with images/{split} and labels/{split}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--loc_km", type=float, default=1.0)
    a = ap.parse_args()
    geo, pyro, out = Path(a.geo_dir), Path(a.pyro).resolve(), Path(a.out)
    with open(geo / "image_index.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with open(geo / "sites.csv", encoding="utf-8") as fh:
        sites = {(r["source"], r["site"]): r for r in csv.DictReader(fh)}

    hp = [r for r in rows if r["source"] == "hpwren"]
    hp_sites = sorted({r["site"] for r in hp})
    pos = {s: (float(sites[("hpwren", s)]["lat"]), float(sites[("hpwren", s)]["lon"]))
           for s in hp_sites if sites.get(("hpwren", s), {}).get("lat")}
    # single-linkage clusters of sites <= loc_km apart
    parent = {s: s for s in hp_sites}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for i, s in enumerate(hp_sites):
        for t in hp_sites[i + 1:]:
            if s in pos and t in pos and hav_km(pos[s], pos[t]) <= a.loc_km:
                parent[find(t)] = find(s)
    members = {}
    for s in hp_sites:
        members.setdefault(find(s), []).append(s)
    loc_of_site = {s: "+".join(sorted(members[find(s)])) for s in hp_sites}
    n_img = Counter(loc_of_site[r["site"]] for r in hp)

    fold_of_loc, load = {}, [0] * a.k
    for loc in sorted(n_img, key=lambda L: (-n_img[L], L)):
        f = min(range(a.k), key=lambda i: (load[i], i))
        fold_of_loc[loc] = f
        load[f] += n_img[loc]
    for r in hp:
        r["location"] = loc_of_site[r["site"]]
        r["fold"] = fold_of_loc[r["location"]]

    def img(r):
        return (pyro / "images" / r["split"] / r["file"]).as_posix()

    def lab(r):
        return pyro / "labels" / r["split"] / (Path(r["file"]).stem + ".txt")

    # same-name copies in two splits (7 bh-w frames): Ultralytics names the second prediction <stem>-2 (see make_date_folds)
    for k in range(a.k):
        seen = set()
        for r in sorted((r for r in hp if r["fold"] == k), key=img):
            base, n = Path(r["file"]).stem, 1
            while base in seen:
                n += 1
                base = f"{Path(r['file']).stem}-{n}"
            seen.add(base)
            r["pred_name"] = base

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "folds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "split", "site", "camera", "timestamp", "location", "fold", "has_label",
                                           "n_boxes", "pred_name"])
        w.writeheader()
        for r in sorted(hp, key=lambda r: (r["fold"], r["location"], r["timestamp"], r["split"])):
            w.writerow({c: r[c] for c in w.fieldnames})

    val = [r for r in rows if r["split"] == "val" and r["source"] != "hpwren"]
    gval = out / "gt_val"
    if gval.exists():
        shutil.rmtree(gval)
    gval.mkdir()
    for r in val:
        if lab(r).exists():
            shutil.copy2(lab(r), gval / lab(r).name)

    # cameras of other networks with coordinates (AWF): drop their training images when they sit at a held-out location
    other_pos = {(src, s): (float(r["lat"]), float(r["lon"])) for (src, s), r in sites.items()
                 if src != "hpwren" and r.get("lat")}
    print(f"HPWREN images {len(hp)}, sites {len(hp_sites)} -> {len(n_img)} locations (<= {a.loc_km:g} km merged; "
          f"multi-site: {', '.join(L for L in n_img if '+' in L) or 'none'}); val_k = {len(val)} non-HPWREN val images")
    for k in range(a.k):
        locs = sorted(L for L in n_img if fold_of_loc[L] == k)
        held = [r for r in hp if r["fold"] == k]
        kpos = [pos[s] for L in locs for s in L.split("+") if s in pos]
        near = {key for key, p in other_pos.items() if any(hav_km(p, q) <= a.loc_km for q in kpos)}
        other_out = [r for r in rows if r["split"] == "train" and (r["source"], r["site"]) in near]
        drop = {img(r) for r in held} | {img(r) for r in other_out}
        train = [img(r) for r in rows if r["split"] == "train" or (r["source"] == "hpwren" and r["split"] in ("val", "test"))]
        train = [p for p in train if p not in drop]
        d = out / f"fold{k}"
        if (d / "gt").exists():
            shutil.rmtree(d / "gt")
        (d / "gt").mkdir(parents=True)
        for r in held:
            if lab(r).exists():
                shutil.copy2(lab(r), d / "gt" / f"{r['pred_name']}.txt")
        (d / "train.txt").write_text("\n".join(sorted(train)) + "\n", encoding="utf-8")
        (d / "val.txt").write_text("\n".join(sorted(img(r) for r in val)) + "\n", encoding="utf-8")
        (d / "heldout.txt").write_text("\n".join(sorted(img(r) for r in held)) + "\n", encoding="utf-8")
        (d / "data.yaml").write_text(
            f"# location-blocked fold {k} of {a.k} (make_location_folds.py)\n"
            f"train: {(d / 'train.txt').resolve().as_posix()}\nval: {(d / 'val.txt').resolve().as_posix()}\n"
            f"names:\n  0: smoke\n", encoding="utf-8")
        n_hp_train = sum(1 for p in train if Path(p).name.lower().startswith("hpwren"))
        print(f"fold {k}: held-out {len(held)} HPWREN images ({sum(r['has_label'] == '1' for r in held)} labelled) at "
              f"{len(locs)} locations [{', '.join(f'{L} {n_img[L]}' for L in locs)}]; train {len(train)} "
              f"(HPWREN {n_hp_train}; other-network images dropped at held-out towers: {len(other_out)} "
              f"{sorted({s for _, s in near})})")


if __name__ == "__main__":
    main()
