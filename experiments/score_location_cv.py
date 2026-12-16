"""Score the location-blocked CV (make_location_folds.py + run_date_cv.ps1 -CvName location_cv): detection at camera
towers never seen in training, compared with the official-split model and with the date-blocked CV on the same images.

Metric = the benchmark's rule (IoU > 0.1, pooled P/R/F1), via score_date_cv.py (checked there and here against the repo
function compute_perf.evaluate_predictions).
1. per fold: tau tuned on the fold's val images (the paper's grid), held-out HPWREN images at that tau and at the
   official tau; pooled out-of-fold (OOF).
2. same images:
   (A) official model vs location-OOF on the HPWREN official val/test images (and test only);
   (B) date-OOF vs location-OOF on all HPWREN images of folds done in both CVs. Both never saw the image's date block /
       tower respectively, so (B) isolates "new tower" from "new day".
   Each at the fold taus and at the official tau. 95% CI of dF1 by a cluster bootstrap over LOCATIONS.
3. per location: location-OOF vs date-OOF F1 at the official tau.
4. merges the OOF predictions into <cv>/oof/labels (all boxes) and <cv>/oof_tau/labels (>= fold tau).

Outputs: <cv>/cv_summary.md, <cv>/cv_per_image.csv, <cv>/oof*/labels
Usage: python -I score_location_cv.py --cv experiments/location_cv --date_cv experiments/date_cv
       --pyro Datasets/datasets-pyro/Pyro25 --main_run experiments/y8s_640_e50_b32
"""
import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_date_cv import TAUS, count_one, counts, evaluate_predictions, fmt, prf, stems_in  # noqa: E402


def tune_tau(cv, k):
    """(tau, val metrics) of fold k: best val F1 over the paper's grid (ties -> lower tau), checked against the repo."""
    pv = cv / f"fold{k}" / "preds" / "val" / "labels"
    vstems = stems_in(cv / "gt_val") | stems_in(pv)
    tau, m = max(((t, prf(counts(pv, cv / "gt_val", vstems, t))) for t in TAUS), key=lambda x: (x[1]["F1"], -x[0]))
    rv = evaluate_predictions(str(pv), str(cv / "gt_val"), tau)
    assert (rv["tp"], rv["fp"], rv["fn"]) == (m["TP"], m["FP"], m["FN"]), f"metric mismatch (val, {cv.name} fold {k})"
    return tau, m


def load_cv(cv):
    """-> (info {split/stem: row}, {fold: tau} for done folds, {fold: val metrics})."""
    with open(cv / "folds.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    info = {f"{r['split']}/{Path(r['file']).stem}": r for r in rows}
    taus, vals = {}, {}
    for k in sorted({int(r["fold"]) for r in rows}):
        if (cv / f"fold{k}" / "done.txt").exists():
            taus[k], vals[k] = tune_tau(cv, k)
    return info, taus, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", required=True, help="location-blocked CV folder")
    ap.add_argument("--date_cv", required=True, help="date-blocked CV folder (for comparison B)")
    ap.add_argument("--pyro", required=True)
    ap.add_argument("--main_run", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cv, dcv, pyro, mr = Path(a.cv), Path(a.date_cv), Path(a.pyro), Path(a.main_run)
    run = mr.name
    with open(mr / "best_conf.csv", encoding="utf-8") as fh:
        tau_main = float(next(csv.DictReader(fh))["conf"])
    info, taus, vals = load_cv(cv)
    dinfo, dtaus, _ = load_cv(dcv)
    assert set(info) == set(dinfo), "the two CVs must cover the same HPWREN images"
    k_all = sorted({int(r["fold"]) for r in info.values()})

    def gt_of(key):
        r = info[key]
        return pyro / "labels" / r["split"] / f"{Path(r['file']).stem}.txt"

    def loc_pred(key):
        r = info[key]
        return cv / f"fold{r['fold']}" / "preds" / "heldout" / "labels" / f"{r['pred_name']}.txt"

    def date_pred(key):
        r = dinfo[key]
        return dcv / f"fold{r['fold']}" / "preds" / "heldout" / "labels" / f"{r['pred_name']}.txt"

    main_dir = {sp: mr / "models" / sp / "test_preds" / run / "labels" for sp in ("val", "test")}

    def score(keys, which, tau):
        """{key: [tp, fp, fn]}; tau None = that design's fold tau."""
        out = {}
        for s in keys:
            if which == "loc":
                out[s] = count_one(loc_pred(s), gt_of(s), taus[int(info[s]["fold"])] if tau is None else tau)
            elif which == "date":
                out[s] = count_one(date_pred(s), gt_of(s), dtaus[int(dinfo[s]["fold"])] if tau is None else tau)
            else:
                out[s] = count_one(main_dir[info[s]["split"]] / f"{Path(info[s]['file']).stem}.txt", gt_of(s), tau_main)
        return out

    rng = random.Random(0)

    def boot_ci(keys, ca, cb):
        """95% CI of F1(cb) - F1(ca), cluster bootstrap over locations."""
        by = defaultdict(list)
        for s in keys:
            by[info[s]["location"]].append(s)
        cl, diffs = list(by), []
        for _ in range(a.boot):
            pick = [s for c in (rng.choice(cl) for _ in cl) for s in by[c]]
            diffs.append(prf({i: cb[s] for i, s in enumerate(pick)})["F1"] - prf({i: ca[s] for i, s in enumerate(pick)})["F1"])
        diffs.sort()
        return len(cl), diffs[int(0.025 * a.boot)], diffs[int(0.975 * a.boot) - 1]

    lines = [f"# Location-blocked CV (HPWREN, {len(k_all)} folds of whole camera towers)\n",
             f"Metric: benchmark rule (IoU > 0.1, pooled P/R/F1). Official-split model: `{run}` (tau {tau_main}). "
             f"Folds done: {sorted(taus)} of {k_all}; date-blocked CV folds done: {sorted(dtaus)} "
             f"(fold taus {dict(sorted(dtaus.items()))}).\n"]

    # ---- 1. per fold
    lines += ["## Per fold (held-out = all HPWREN images of the fold's tower locations)\n",
              "| fold | locations | n held-out | tau (fold val) | val F1 | held-out P | R | F1 | TP/FP/FN | F1 at tau "
              f"{tau_main} |", "|---|---|---|---|---|---|---|---|---|---|"]
    oof_k, oof_m = {}, {}
    for k in k_all:
        keys = [s for s, r in info.items() if int(r["fold"]) == k]
        locs = sorted({info[s]["location"] for s in keys})
        if k not in taus:
            lines.append(f"| {k} | {', '.join(locs)} | {len(keys)} | not done | | | | | | |")
            continue
        d = cv / f"fold{k}"
        ck = score(keys, "loc", None)
        cm = score(keys, "loc", tau_main)
        rh = evaluate_predictions(str(d / "preds" / "heldout" / "labels"), str(d / "gt"), taus[k])
        assert (rh["tp"], rh["fp"], rh["fn"]) == tuple(prf(ck)[x] for x in ("TP", "FP", "FN")), f"metric mismatch (held-out {k})"
        oof_k.update(ck)
        oof_m.update(cm)
        lines.append(f"| {k} | {', '.join(locs)} | {len(keys)} | {taus[k]:.2f} | {vals[k]['F1']:.3f} | {fmt(prf(ck))} "
                     f"| {prf(cm)['F1']:.3f} |")
    if oof_k:
        lines += ["", f"**Pooled location-OOF ({len(oof_k)} HPWREN images):** at the fold taus P | R | F1 | TP/FP/FN = "
                  f"{fmt(prf(oof_k))}; at tau {tau_main}: {fmt(prf(oof_m))}\n"]

    # ---- 2. same images
    done = [s for s in info if int(info[s]["fold"]) in taus]
    both = [s for s in done if int(dinfo[s]["fold"]) in dtaus]
    groups = [("A", "official val+test", [s for s in done if info[s]["split"] in ("val", "test")], "main"),
              ("A", "official test", [s for s in done if info[s]["split"] == "test"], "main"),
              ("B", "all HPWREN images", both, "date"),
              ("B", "official train images", [s for s in both if info[s]["split"] == "train"], "date")]
    lines += ["", "## Same images, two training designs\n",
              "(A) reference = official-split model (tau " f"{tau_main}); (B) reference = date-blocked CV (never saw the "
              "image's date block; at its own fold tau in (a), at the official tau in (b)). Location-OOF never saw the "
              "image's tower: (a) at its fold tau, (b) at the official tau. dF1 = location-OOF - reference; 95% CI by "
              "cluster bootstrap over tower locations.\n",
              "| comparison | images | n (locations) | reference F1 (a) | location-OOF F1 (a) | dF1 (a) [95% CI] "
              "| reference F1 (b) | location-OOF F1 (b) | dF1 (b) [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
    per_img = {}
    for tag, name, keys, ref in groups:
        if not keys:
            continue
        la, lb = score(keys, "loc", None), score(keys, "loc", tau_main)
        if ref == "main":
            ra = rb = score(keys, "main", tau_main)
        else:
            ra, rb = score(keys, "date", None), score(keys, "date", tau_main)
        n_cl, lo_a, hi_a = boot_ci(keys, ra, la)
        _, lo_b, hi_b = boot_ci(keys, rb, lb)
        fa, fla, fb, flb = prf(ra)["F1"], prf(la)["F1"], prf(rb)["F1"], prf(lb)["F1"]
        lines.append(f"| ({tag}) vs {'official' if ref == 'main' else 'date-blocked CV'} | {name} | {len(keys)} ({n_cl}) "
                     f"| {fa:.3f} | {fla:.3f} | {fla - fa:+.3f} [{lo_a:+.3f}, {hi_a:+.3f}] | {fb:.3f} | {flb:.3f} "
                     f"| {flb - fb:+.3f} [{lo_b:+.3f}, {hi_b:+.3f}] |")
        if name == "all HPWREN images":
            for s in keys:
                per_img[s] = dict(loc_fold=la[s], loc_tau_main=lb[s], date_fold=ra[s], date_tau_main=rb[s])
    for s in per_img:
        if info[s]["split"] in ("val", "test"):
            per_img[s]["official"] = score([s], "main", tau_main)[s]

    # ---- 3. per location (tau_main for both designs)
    if per_img:
        lines += ["", f"## Per location (tau {tau_main} for both designs; all HPWREN images)\n",
                  "| location | fold | images | smoke boxes | date-OOF F1 | location-OOF F1 | dF1 |", "|---|---|---|---|---|---|---|"]
        by = defaultdict(list)
        for s in per_img:
            by[info[s]["location"]].append(s)
        for loc in sorted(by, key=lambda L: -len(by[L])):
            ks = by[loc]
            md = prf({s: per_img[s]["date_tau_main"] for s in ks})
            ml = prf({s: per_img[s]["loc_tau_main"] for s in ks})
            lines.append(f"| {loc} | {info[ks[0]]['fold']} | {len(ks)} | {md['TP'] + md['FN']} | {md['F1']:.3f} "
                         f"| {ml['F1']:.3f} | {ml['F1'] - md['F1']:+.3f} |")
        n_worse = sum(1 for L in by if prf({s: per_img[s]["loc_tau_main"] for s in by[L]})["F1"]
                      < prf({s: per_img[s]["date_tau_main"] for s in by[L]})["F1"])
        lines.append(f"\nLocations where location-OOF F1 < date-OOF F1: {n_worse} of {len(by)}.")
        with open(cv / "cv_per_image.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            cols = ["loc_fold", "loc_tau_main", "date_fold", "date_tau_main", "official"]
            w.writerow(["key", "split", "location", "loc_cv_fold", "date_cv_fold"]
                       + [f"{c}_{x}" for c in cols for x in ("tp", "fp", "fn")])
            for s in sorted(per_img):
                w.writerow([s, info[s]["split"], info[s]["location"], info[s]["fold"], dinfo[s]["fold"]]
                           + [v for c in cols for v in per_img[s].get(c, ["", "", ""])])

    # ---- 4. merged OOF predictions for the GeoAI pipeline
    oof, oof_tau = cv / "oof" / "labels", cv / "oof_tau" / "labels"
    for d in (oof, oof_tau):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    n = 0
    for k in taus:
        for p in (cv / f"fold{k}" / "preds" / "heldout" / "labels").glob("*.txt"):
            shutil.copy2(p, oof / p.name)
            keep = [ln for ln in p.read_text().splitlines() if len(ln.split()) >= 6 and float(ln.split()[5]) >= taus[k]]
            if keep:
                (oof_tau / p.name).write_text("\n".join(keep) + "\n")
            n += 1
    lines.append(f"\nOOF prediction files merged: {n} -> {oof} (all boxes) and {oof_tau} (>= fold tau; taus {taus})")
    (cv / "cv_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
