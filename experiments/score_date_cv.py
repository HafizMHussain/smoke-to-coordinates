"""Step 5e: score the date-blocked CV (run_date_cv.ps1) with the paper's metric and compare with the official-split model.

Metric = the repo rule (wildfires2025 compute_perf.evaluate_predictions): a prediction with conf >= tau is a TP if its
best-IoU ground-truth box has IoU > 0.1 and is not matched yet, else a FP; unmatched ground-truth boxes are FN; counts
pooled. It is re-implemented per image here (for subsets and the bootstrap) and checked against the repo function.

1. per fold: tau tuned on the fold's val images (paper grid 0.01..0.20), then the held-out HPWREN images at that tau and
   at the official model's tau; pooled out-of-fold (OOF) over all HPWREN images.
2. same images, two training designs: the official-split model (--main_run, its own val-tuned tau) vs the OOF models, on
   the HPWREN images of the official val and test splits; also split by whether the image's date block has HPWREN images
   in the official TRAIN split ("same fire seen by other cameras in training"). 95% CI of the F1 difference by a cluster
   bootstrap over date blocks.
3. merges the OOF predictions into <cv>/oof/labels (all boxes, conf >= 0.01) for the GeoAI pipeline.

Outputs: <cv>/cv_summary.md, <cv>/cv_per_image.csv, <cv>/oof/labels/
Usage: python -I score_date_cv.py --cv experiments/date_cv --pyro Datasets/datasets-pyro/Pyro25 --main_run experiments/y8s_640_e50_b32
"""
import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wildfires2025" / "src" / "images" / "eval"))
from compute_perf import evaluate_predictions  # noqa: E402

TAUS = [round(0.01 * i, 2) for i in range(1, 21)]  # the paper's grid 0.01 .. 0.20


def read_boxes(p, with_conf):
    out = []
    if p.is_file() and p.stat().st_size > 0:
        for ln in p.read_text().splitlines():
            v = ln.split()
            if len(v) >= 5:
                try:
                    out.append(tuple(map(float, v[1:6 if with_conf else 5])))
                except ValueError:
                    pass
    return out


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def count_one(pred_file, gt_file, tau):
    """[tp, fp, fn] of one image with the repo rule."""
    gt = read_boxes(Path(gt_file), False)
    matched = [False] * len(gt)
    tp = fp = 0
    for b in read_boxes(Path(pred_file), True):
        if len(b) < 5 or b[4] < tau:
            continue
        if gt:
            ious = [iou(b[:4], g) for g in gt]
            j = max(range(len(gt)), key=lambda i: ious[i])
            if ious[j] > 0.1 and not matched[j]:
                tp += 1
                matched[j] = True
                continue
        fp += 1
    return [tp, fp, len(gt) - sum(matched)]


def counts(pred_dir, gt_dir, stems, tau):
    """-> {stem: [tp, fp, fn]} for files named <stem>.txt in both folders."""
    return {s: count_one(Path(pred_dir) / f"{s}.txt", Path(gt_dir) / f"{s}.txt", tau) for s in stems}


def prf(c):
    tp, fp, fn = (sum(v[i] for v in c.values()) for i in range(3))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0, TP=tp, FP=fp, FN=fn)


def stems_in(d):
    return {p.stem for p in Path(d).glob("*.txt")}


def fmt(m):
    return f"{m['P']:.3f} | {m['R']:.3f} | **{m['F1']:.3f}** | {m['TP']}/{m['FP']}/{m['FN']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", required=True)
    ap.add_argument("--pyro", required=True)
    ap.add_argument("--main_run", required=True, help="experiment folder of the official-split model")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cv, pyro, mr = Path(a.cv), Path(a.pyro), Path(a.main_run)
    run = mr.name
    with open(mr / "best_conf.csv", encoding="utf-8") as fh:
        tau_main = float(next(csv.DictReader(fh))["conf"])
    with open(cv / "folds.csv", encoding="utf-8") as fh:
        folds = list(csv.DictReader(fh))
    # key = split/stem: 7 HPWREN frames have the same file name in train and test (re-encoded copies); their held-out
    # prediction files are told apart by pred_name (make_date_folds.py)
    info = {f"{r['split']}/{Path(r['file']).stem}": r for r in folds}
    k_all = sorted({int(r["fold"]) for r in folds})
    lines = [f"# Date-blocked CV (HPWREN, {len(k_all)} folds) vs the official split\n",
             f"Metric: paper rule (IoU > 0.1, pooled P/R/F1). Official-split model: `{run}` (tau {tau_main}, tuned on its val).\n"]

    # ---- 1. per fold
    lines += ["## Per fold (held-out = HPWREN images of that fold's date blocks)\n",
              "| fold | n held-out | tau (fold val) | val F1 | held-out P | R | F1 | TP/FP/FN | F1 at tau " + f"{tau_main} |",
              "|---|---|---|---|---|---|---|---|---|"]
    oof_k, oof_main, tau_of_fold = {}, {}, {}
    for k in k_all:
        d = cv / f"fold{k}"
        pv, ph = d / "preds" / "val" / "labels", d / "preds" / "heldout" / "labels"
        if not (d / "done.txt").exists():
            lines.append(f"| {k} | not done | | | | | | | |")
            continue
        vstems = stems_in(cv / "gt_val") | stems_in(pv)
        best = max(((t, prf(counts(pv, cv / "gt_val", vstems, t))) for t in TAUS), key=lambda x: (x[1]["F1"], -x[0]))
        # the repo's own function must give the same counts
        rv = evaluate_predictions(str(pv), str(cv / "gt_val"), best[0])
        assert (rv["tp"], rv["fp"], rv["fn"]) == (best[1]["TP"], best[1]["FP"], best[1]["FN"]), "metric mismatch (val)"
        # held-out: prediction and ground-truth files of the fold are both named pred_name
        keys = {f"{r['split']}/{Path(r['file']).stem}": r["pred_name"] for r in folds if int(r["fold"]) == k}
        ck = {key: count_one(ph / f"{pn}.txt", d / "gt" / f"{pn}.txt", best[0]) for key, pn in keys.items()}
        cm = {key: count_one(ph / f"{pn}.txt", d / "gt" / f"{pn}.txt", tau_main) for key, pn in keys.items()}
        rh = evaluate_predictions(str(ph), str(d / "gt"), best[0])
        assert (rh["tp"], rh["fp"], rh["fn"]) == tuple(prf(ck)[x] for x in ("TP", "FP", "FN")), "metric mismatch (held-out)"
        tau_of_fold[k] = best[0]
        for key in keys:
            info[key]["tau_fold"] = best[0]
        oof_k.update(ck)
        oof_main.update(cm)
        m = prf(ck)
        lines.append(f"| {k} | {len(keys)} | {best[0]:.2f} | {best[1]['F1']:.3f} | {fmt(m)} | {prf(cm)['F1']:.3f} |")
    if oof_k:
        lines += ["", f"**Pooled out-of-fold ({len(oof_k)} HPWREN images):** at the fold taus P | R | F1 | TP/FP/FN = "
                  f"{fmt(prf(oof_k))}; at tau {tau_main}: {fmt(prf(oof_main))}\n"]

    # ---- 2. same images: official-split model vs OOF models
    blocks_with_train = {r["block"] for r in folds if r["split"] == "train"}
    groups = defaultdict(list)
    for s, r in info.items():
        if r["split"] in ("val", "test") and s in oof_k:
            leak = "seen" if r["block"] in blocks_with_train else "unseen"
            for g in (f"{r['split']}", "val+test", f"val+test, date block {leak} in train", f"test, date block {leak} in train"
                      if r["split"] == "test" else None):
                if g:
                    groups[g].append(s)
    main_pred = {sp: mr / "models" / sp / "test_preds" / run / "labels" for sp in ("val", "test")}

    def per_image(keys, which, tau=None):
        out = {}
        for key in keys:
            r = info[key]
            stem = Path(r["file"]).stem
            gt = pyro / "labels" / r["split"] / f"{stem}.txt"
            if which == "main":
                out[key] = count_one(main_pred[r["split"]] / f"{stem}.txt", gt, tau_main)
            else:
                pred = cv / f"fold{r['fold']}" / "preds" / "heldout" / "labels" / f"{r['pred_name']}.txt"
                out[key] = count_one(pred, gt, r["tau_fold"] if tau is None else tau)
        return out

    def boot_ci(st, ca, cb):
        """95% CI of F1(cb) - F1(ca), cluster bootstrap over date blocks."""
        by_block = defaultdict(list)
        for s in st:
            by_block[info[s]["block"]].append(s)
        bl, diffs = list(by_block), []
        for _ in range(a.boot):
            pick = [s for b in (rng.choice(bl) for _ in bl) for s in by_block[b]]
            diffs.append(prf({i: cb[s] for i, s in enumerate(pick)})["F1"] - prf({i: ca[s] for i, s in enumerate(pick)})["F1"])
        diffs.sort()
        return len(bl), diffs[int(0.025 * a.boot)], diffs[int(0.975 * a.boot) - 1]

    lines += ["## Same images, two training designs\n",
              "official = trained on the official split (same fire from other cameras can be in train), tau "
              f"{tau_main} tuned on its val (which includes the HPWREN val images: the 'val' rows favour it). "
              "OOF = date-blocked fold model that never saw that date block, (a) at its fold tau (tuned on non-HPWREN "
              f"val) and (b) at the official tau {tau_main} (same threshold: isolates the training-data effect). "
              "dF1 = OOF - official, 95% CI by cluster bootstrap over date blocks.\n",
              "| images | n | official P | R | F1 | TP/FP/FN | OOF (a) P | R | F1 | TP/FP/FN | dF1 (a) [95% CI] "
              f"| OOF (b) P | R | F1 | TP/FP/FN | dF1 (b) [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows_out = []
    rng = random.Random(0)
    order = ["test", "val", "val+test", "val+test, date block seen in train", "val+test, date block unseen in train",
             "test, date block seen in train", "test, date block unseen in train"]
    for g in [x for x in order if x in groups]:
        st = groups[g]
        cm_, co_, cs_ = per_image(st, "main"), per_image(st, "oof"), per_image(st, "oof", tau_main)
        mm, mo, ms = prf(cm_), prf(co_), prf(cs_)
        nb, lo, hi = boot_ci(st, cm_, co_)
        _, lo2, hi2 = boot_ci(st, cm_, cs_)
        lines.append(f"| {g} | {len(st)} ({nb} blocks) | {fmt(mm)} | {fmt(mo)} | {mo['F1'] - mm['F1']:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                     f"| {fmt(ms)} | {ms['F1'] - mm['F1']:+.3f} [{lo2:+.3f}, {hi2:+.3f}] |")
        if g == "val+test":
            for s in st:
                rows_out.append(dict(key=s, split=info[s]["split"], block=info[s]["block"], fold=info[s]["fold"],
                                     block_in_train=int(info[s]["block"] in blocks_with_train),
                                     main_tp=cm_[s][0], main_fp=cm_[s][1], main_fn=cm_[s][2],
                                     oof_tp=co_[s][0], oof_fp=co_[s][1], oof_fn=co_[s][2],
                                     oof_tau_main_tp=cs_[s][0], oof_tau_main_fp=cs_[s][1], oof_tau_main_fn=cs_[s][2]))
    # check on ALL HPWREN test images (independent of which folds are done): must equal the run's results_test_hpwren.csv
    ref = mr / "results_test_hpwren.csv"
    if ref.exists():
        with open(ref, encoding="utf-8") as fh:
            r0 = next(csv.DictReader(fh))
        mine = prf(per_image([s for s, r in info.items() if r["split"] == "test"], "main"))
        ok = (str(mine["TP"]), str(mine["FP"]), str(mine["FN"])) == (r0["TP"], r0["FP"], r0["FN"])
        lines.append(f"\nCheck ({'OK' if ok else 'MISMATCH'}): official model on all HPWREN test images here TP/FP/FN "
                     f"{mine['TP']}/{mine['FP']}/{mine['FN']} vs its run's results_test_hpwren.csv {r0['TP']}/{r0['FP']}/{r0['FN']}.")
    dup = sorted({r["file"] for r in folds if r["split"] == "test"} & {r["file"] for r in folds if r["split"] == "train"})
    lines.append(f"\nOfficial HPWREN TEST images that also exist in the official TRAIN folder under the same name "
                 f"(re-encoded copies of the same frame, identical labels): {len(dup)}"
                 + (f" ({dup[0]} ... {dup[-1]})" if dup else "") + ".")
    n_vt = sum(1 for r in info.values() if r["split"] in ("val", "test"))
    n_seen = sum(1 for r in info.values() if r["split"] in ("val", "test") and r["block"] in blocks_with_train)
    lines.append(f"\nHPWREN official val+test images whose date block also has HPWREN images in the official TRAIN split: "
                 f"{n_seen}/{n_vt} ({n_seen / n_vt:.0%}).")
    if rows_out:
        with open(cv / "cv_per_image.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)

    # ---- 3. merged OOF predictions for the GeoAI pipeline: all boxes (oof) and boxes >= the fold's tau (oof_tau)
    oof, oof_tau = cv / "oof" / "labels", cv / "oof_tau" / "labels"
    for d in (oof, oof_tau):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    n = 0
    for k in k_all:
        ph = cv / f"fold{k}" / "preds" / "heldout" / "labels"
        if ph.exists() and k in tau_of_fold:
            for p in ph.glob("*.txt"):
                shutil.copy2(p, oof / p.name)
                keep = [ln for ln in p.read_text().splitlines()
                        if len(ln.split()) >= 6 and float(ln.split()[5]) >= tau_of_fold[k]]
                if keep:
                    (oof_tau / p.name).write_text("\n".join(keep) + "\n")
                n += 1
    lines.append(f"\nOOF prediction files merged: {n} -> {oof} (all boxes) and {oof_tau} (boxes >= fold tau; "
                 f"taus {tau_of_fold})")
    (cv / "cv_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
