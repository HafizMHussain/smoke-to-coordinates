"""Step 3c: does the detector transfer to camera views and locations it never saw in training?

Each evaluated image gets the novelty of its camera relative to the official TRAIN split, within its own network:
  same view           a training image from the same location looking the same way
  new view            the location is in training, but no training image looks that way
  direction unknown   the location is in training, but the training images there carry no comparable direction
  new location        no training camera of that network at that location
Location: camera coordinates where known (HPWREN sites.js, ALERTWildfire camera layers); cameras <= --loc_km apart are
one location (e.g. HPWREN mw and wc share a tower). Without coordinates (Pyronear, Chile, ADF): the station name.
Direction: the azimuth in the file name (HPWREN n/e/s/w, PTZ pan angle); same view = within +-tol degrees. When the
image has no azimuth, same view = same camera id (Pyronear 2023 cam1..4, Chile presets).

Metric: the benchmark rule (IoU > 0.1, pooled P/R/F1) at the run's val-tuned tau; the per-image counts are checked
against the repo function on the whole split. 95% CIs by a cluster bootstrap over locations (each group resampled on
its own; for a difference, the two groups are resampled independently).

Outputs: <out_dir>/site_transfer_per_image.csv, <out_dir>/site_transfer_summary.md (split and tolerance sensitivity),
         <tab_out>/tab_site_transfer.{md,csv}
Usage: python -I experiments/site_transfer.py --root . --run y8s_640_e50_b32 --out_dir experiments/site_transfer --tab_out paper/tables
"""
import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_date_cv import count_one  # noqa: E402  (also puts the repo eval folder on sys.path)
from compute_perf import evaluate_predictions  # noqa: E402
from make_paper_tables import read_csv, write  # noqa: E402

NETS = [("hpwren", "HPWREN"), ("awf", "ALERTWildfire"), ("pyronear", "Pyronear"), ("chile", "Chile"), ("adf", "ADF")]
LEVELS = ["same view", "new view", "direction unknown", "new location"]


def hav(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def f1_of(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def sums(keys, cnt):
    return [sum(cnt[k][i] for k in keys) for i in range(3)]


class Locations:
    """Location id per (source, site): coordinate clusters (<= km apart) where known, else the site name."""

    def __init__(self, sites, km):
        self.coord, self.id = {}, {}
        centres = defaultdict(list)  # source -> [(id, coord)]
        for (src, site), s in sorted(sites.items()):
            c = (float(s["lat"]), float(s["lon"])) if s.get("lat") and s.get("lon") else None
            self.coord[(src, site)] = c
            if c is None:
                self.id[(src, site)] = f"{src}:{site}"
                continue
            for lid, cc in centres[src]:
                if hav(c, cc) <= km:
                    self.id[(src, site)] = lid
                    break
            else:
                lid = f"{src}:{site}"
                centres[src].append((lid, c))
                self.id[(src, site)] = lid

    def of(self, src, site):
        return self.id.get((src, site), f"{src}:{site}")


def assign(rows, train, locs, tol):
    """-> {key: (level, location id, km to the nearest training location of the network or None)}"""
    by_loc = defaultdict(list)
    for t in train:
        by_loc[locs.of(t["source"], t["site"])].append(t)
    train_locs = defaultdict(set)  # source -> training location ids with coordinates
    for t in train:
        if locs.coord.get((t["source"], t["site"])):
            train_locs[t["source"]].add((t["source"], t["site"]))
    out = {}
    for r in rows:
        src, lid = r["source"], locs.of(r["source"], r["site"])
        c = locs.coord.get((src, r["site"]))
        dist = min((hav(c, locs.coord[k]) for k in train_locs[src]), default=None) if c else None
        cand = by_loc.get(lid, [])
        az = num(r["az_name"])
        if not cand:
            level = "new location"
        elif az is None:
            if r["camera"] and r["camera"] != r["site"]:
                level = "same view" if any(t["camera"] == r["camera"] for t in cand) else "new view"
            else:
                level = "direction unknown"
        else:
            taz = [x for x in (num(t["az_name"]) for t in cand) if x is not None]
            if not taz:
                level = "direction unknown"
            else:
                level = "same view" if min(angdiff(az, x) for x in taz) <= tol else "new view"
        out[r["key"]] = (level, lid, dist)
    return out


def boot(groups, cnt, loc_of, reps, rng):
    """groups: list of key lists; -> list of reps x [F1 of each group], resampling locations within each group."""
    per = []
    for keys in groups:
        by = defaultdict(lambda: [0, 0, 0])
        for k in keys:
            for i in range(3):
                by[loc_of[k]][i] += cnt[k][i]
        per.append(list(by.values()))
    res = []
    for _ in range(reps):
        row = []
        for vals in per:
            s = [0, 0, 0]
            for _ in vals:
                v = vals[rng.randrange(len(vals))]
                s[0] += v[0]
                s[1] += v[1]
                s[2] += v[2]
            row.append(f1_of(*s)[2])
        res.append(row)
    return res


def ci(xs):
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--run", default="y8s_640_e50_b32")
    ap.add_argument("--out_dir", default="experiments/site_transfer")
    ap.add_argument("--tab_out", default="paper/tables")
    ap.add_argument("--tol", type=float, default=30.0, help="same view: azimuth within +-tol degrees")
    ap.add_argument("--loc_km", type=float, default=1.0, help="cameras closer than this are one location")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min_loc", type=int, default=5, help="CIs only for groups with at least this many locations")
    a = ap.parse_args()
    root = Path(a.root)
    exp = root / "experiments"
    run = a.run
    with open(exp / run / "best_conf.csv", encoding="utf-8") as fh:
        tau = float(next(csv.DictReader(fh))["conf"])
    pyro = root / "Datasets" / "datasets-pyro" / "Pyro25"
    idx = read_csv(exp / "geo" / "image_index.csv")
    for r in idx:
        r["key"] = f"{r['split']}/{Path(r['file']).stem}"
    sites = {(s["source"], s["site"]): s for s in read_csv(exp / "geo" / "sites.csv")}
    locs = Locations(sites, a.loc_km)
    train = [r for r in idx if r["split"] == "train"]
    train_stems = {Path(r["file"]).stem for r in train}
    ev = [r for r in idx if r["split"] in ("val", "test") and r["source"] in dict(NETS)]

    # per-image counts at the run's tau, checked against the repo function per split
    cnt = {}
    for sp in ("val", "test"):
        pdir = exp / run / "models" / sp / "test_preds" / run / "labels"
        gdir = pyro / "labels" / sp
        keys = [r for r in idx if r["split"] == sp]
        c = {r["key"]: count_one(pdir / f"{Path(r['file']).stem}.txt", gdir / f"{Path(r['file']).stem}.txt", tau)
             for r in keys}
        rep = evaluate_predictions(str(pdir), str(gdir), tau)
        assert (rep["tp"], rep["fp"], rep["fn"]) == tuple(sums(c, c)), f"metric mismatch on {sp}"
        cnt.update(c)
    t_all = sums([r["key"] for r in idx if r["split"] == "test"], cnt)
    print(f"test TP/FP/FN at tau {tau}: {t_all[0]}/{t_all[1]}/{t_all[2]} (repo function agrees)")

    rng = random.Random(0)
    lev = {tol: assign(ev, train, locs, tol) for tol in sorted({a.tol, 15.0, 45.0})}
    L = lev[a.tol]
    loc_of = {k: v[1] for k, v in L.items()}
    meta = {r["key"]: r for r in ev}

    # per-image CSV
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "site_transfer_per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "split", "source", "site", "camera", "az_name", "location", "level", "km_nearest_train",
                    "copy_of_train_image", "tp", "fp", "fn"] + [f"level_tol{int(t)}" for t in lev if t != a.tol])
        for r in ev:
            k = r["key"]
            lv, lid, d = L[k]
            w.writerow([k, r["split"], r["source"], r["site"], r["camera"], r["az_name"], lid, lv,
                        "" if d is None else f"{d:.2f}", int(Path(r["file"]).stem in train_stems and r["split"] != "train"),
                        *cnt[k]] + [lev[t][k][0] for t in lev if t != a.tol])

    def groups_for(keys, levels_map):
        g = defaultdict(list)
        for k in keys:
            g[(meta[k]["source"], levels_map[k][0])].append(k)
            g[("all", levels_map[k][0])].append(k)
        return g

    def table(keys, levels_map, with_ci=True):
        """-> rows of dicts per (network, level), with F1 CI and dF1 vs same view of the same network."""
        g = groups_for(keys, levels_map)
        lo = {k: levels_map[k][1] for k in keys}
        rows = []
        for src, lab in NETS + [("all", "All networks")]:
            present = [lv for lv in LEVELS if g.get((src, lv))]
            if not present:
                continue
            base = g.get((src, "same view"))
            for lv in present:
                ks = g[(src, lv)]
                tp, fp, fn = sums(ks, cnt)
                p, r_, f = f1_of(tp, fp, fn)
                dists = [levels_map[k][2] for k in ks if levels_map[k][2] is not None]
                row = dict(src=src, net=lab, level=lv, n_loc=len({lo[k] for k in ks}), n=len(ks), boxes=tp + fn,
                           P=p, R=r_, F1=f, tp=tp, fp=fp, fn=fn,
                           km=sorted(dists)[len(dists) // 2] if dists else None,
                           km_rng=(min(dists), max(dists)) if dists else None, full=len(dists) == len(ks))
                row["ci"], row["d"] = None, None
                if lv != "same view" and base is not None:
                    row["d"] = (f - f1_of(*sums(base, cnt))[2], None, None)
                if with_ci and row["n_loc"] >= a.min_loc:  # a cluster bootstrap over fewer locations means nothing
                    nb = len({lo[k] for k in base}) if base else 0
                    if row["d"] is not None and nb >= a.min_loc:
                        bs = boot([base, ks], cnt, lo, a.boot, rng)
                        row["ci"] = ci([b[1] for b in bs])
                        row["d"] = (row["d"][0], *ci([b[1] - b[0] for b in bs]))
                    else:
                        row["ci"] = ci([b[0] for b in boot([ks], cnt, lo, a.boot, rng)])
                rows.append(row)
        return rows

    test_keys = [k for k in L if meta[k]["split"] == "test"]
    vt_keys = list(L)
    nocopy = [k for k in test_keys if Path(meta[k]["file"]).stem not in train_stems]
    main_rows = table(test_keys, L)

    # ---- paper table
    def km_txt(rw):
        if rw["level"] != "new location":
            return "–"
        if rw["km"] is None:
            return "n/a"
        s = f"{rw['km']:.0f} ({rw['km_rng'][0]:.1f}–{rw['km_rng'][1]:.0f})"
        return s if rw["full"] else s + "*"

    def f1_txt(rw):
        return f"{rw['F1']:.3f}" + (f" [{rw['ci'][0]:.2f}, {rw['ci'][1]:.2f}]" if rw.get("ci") else "")

    def d_txt(rw):
        d = rw.get("d")
        if d is None:
            return "–"
        return f"{d[0]:+.3f}" + (f" [{d[1]:+.2f}, {d[2]:+.2f}]" if d[1] is not None else "")

    head = ["Network", "Camera relative to training", "Locations", "Test images", "Smoke boxes", "P", "R",
            "F1 [95% CI]", "TP / FP / FN", "ΔF1 vs same view [95% CI]", "Nearest training camera, km: median over images (range)"]
    prow = []
    for rw in main_rows:
        prow.append([rw["net"], rw["level"], rw["n_loc"], rw["n"], rw["boxes"], f"{rw['P']:.3f}", f"{rw['R']:.3f}",
                     f1_txt(rw), f"{rw['tp']} / {rw['fp']} / {rw['fn']}", d_txt(rw), km_txt(rw)])
    write(Path(a.tab_out), "tab_site_transfer", head, prow,
          f"Table S1. Detection on test images by how new the camera is to the detector (model {run}, τ {tau}; "
          "benchmark metric)",
          notes=[f"Same view: a training image from the same location (cameras ≤ {a.loc_km:g} km apart where coordinates "
                 f"are known, otherwise the station name) with a viewing direction within ±{a.tol:g}° (azimuth in the "
                 "file name) or, without an azimuth, the same camera id. New view: the location is in training but no "
                 "training image looks that way. Direction unknown: the location is in training but its training "
                 "images carry no comparable direction (Pyronear 2024 names give a pan angle, 2023 names only a camera "
                 "number). New location: no training camera of that network there.",
                 f"95% CIs by a cluster bootstrap over locations ({a.boot:,} resamples), shown only where every group "
                 f"involved has at least {a.min_loc} locations; ΔF1 compares with the same network's same-view images, "
                 "resampling the two groups independently. Nearest training camera: distance to the closest training "
                 "location of the same network; n/a = no coordinates; * = coordinates for only part of the images.",
                 "Seven HPWREN test images are re-encoded copies of training images (same view); without them, see "
                 "experiments/site_transfer/site_transfer_summary.md."])

    # ---- summary with sensitivity
    def md_rows(rows):
        out = ["| network | level | loc | n | boxes | P | R | F1 [95% CI] | TP/FP/FN | dF1 vs same view [95% CI] | km |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rw in rows:
            out.append(f"| {rw['net']} | {rw['level']} | {rw['n_loc']} | {rw['n']} | {rw['boxes']} | {rw['P']:.3f} | "
                       f"{rw['R']:.3f} | {f1_txt(rw)} | {rw['tp']}/{rw['fp']}/{rw['fn']} | {d_txt(rw)} | {km_txt(rw)} |")
        return out

    lines = [f"# Step 3c: transfer to new camera views and locations (`{run}`, τ {tau})\n",
             f"Definitions: see the docstring of `experiments/site_transfer.py` (tol ±{a.tol:g}°, locations ≤ "
             f"{a.loc_km:g} km; CIs only with ≥ {a.min_loc} locations per group). Test TP/FP/FN = "
             f"{t_all[0]}/{t_all[1]}/{t_all[2]} (repo function agrees).\n",
             "Camera ids are spelled differently across sources (e.g. HPWREN `mlnmoboc` vs `ml-n-mobo-c`) and some "
             "towers carry two cameras facing the same way (IQeye and Mobotix, colour and monochrome Mobotix), so "
             "views are matched by location + direction, not by camera id. HPWREN `mw` shares a tower with `wc` "
             "(0.1 km); `ml` = `mlo` is an assumption (manual_sites.csv).\n",
             "## Test (main)\n", *md_rows(main_rows), "",
             f"## Test without the {len(test_keys) - len(nocopy)} re-encoded copies of training images\n",
             *md_rows(table(nocopy, L)), "",
             "## Val + test (τ was tuned on val: the val images favour the model, equally for every level)\n",
             *md_rows(table(vt_keys, L)), ""]
    for t in lev:
        if t == a.tol:
            continue
        lines += [f"## Test, direction tolerance ±{t:g}° (no CIs)\n", *md_rows(table(test_keys, lev[t], with_ci=False)), ""]
    # which locations / cameras fall in each level (test)
    lines += ["## Test locations by level\n", "| network | level | location: images |", "|---|---|---|"]
    for src, lab in NETS:
        for lv in LEVELS:
            ks = [k for k in test_keys if meta[k]["source"] == src and L[k][0] == lv]
            if ks:
                c = defaultdict(int)
                for k in ks:
                    c[f"{meta[k]['site']}"] += 1
                lines.append(f"| {lab} | {lv} | " + ", ".join(f"{s}: {v}" for s, v in sorted(c.items())) + " |")
    (out_dir / "site_transfer_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out_dir / 'site_transfer_summary.md'}")
    for rw in main_rows:
        print(f"{rw['net']:14s} {rw['level']:18s} loc {rw['n_loc']:3d} n {rw['n']:4d} F1 {f1_txt(rw):22s} "
              f"dF1 {d_txt(rw):24s} km {km_txt(rw)}")


if __name__ == "__main__":
    main()
