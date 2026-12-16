"""Step 5e: how much of the GeoAI result survives when ground-truth boxes are replaced by a detector's boxes?

Compares two runs of run_geo_pipeline.ps1 on the SAME images:
  --gt   tag of the ground-truth run   (obs_<gt>.csv, tri_<gt>_rect_fires.csv, val_<gt>_rect_matches.csv, cal_<gt>_rect_lofo.csv)
  --pred tag of the prediction run     (same files with <pred>)

Rays:  each predicted box is a true positive if it overlaps a ground-truth box of the same image with IoU > --iou
       (the paper's rule); for those, the bearing difference to the ground-truth ray is the detector's bearing error.
Fires: a predicted fire is ON a ground-truth fire when it shares >= 1 image with it (the ground-truth fire with the most
       shared images) AND lies within --link_km of it; sharing images but lying farther = mislocated (a fragment or a
       'ghost' crossing of unrelated rays); sharing no image = unrelated. Ground-truth fires found = those with >= 1
       predicted fire on them.
Location: distance between linked fires, and each one's error against the matched WFIGS incident (uncalibrated
       triangulation, and leave-one-fire-out calibrated when cal_<tag>_rect_lofo.csv exists), on fires matched to the
       SAME incident.

compare() returns everything (used by make_detector_geoloc.py); main() prints it and writes
<geo_dir>/compare_<pred>_vs_<gt>.csv (one row per ground-truth fire).
Usage: python -I compare_fires.py --geo_dir experiments/geo --gt gt --pred oof
"""
import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_utils import angdiff, haversine_m  # noqa: E402


def read_csv(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def box(o):
    return float(o["xc"]), float(o["yc"]), float(o["bw"]), float(o["bh"])


def q(v):
    if not v:
        return "n/a"
    if len(v) < 4:
        return f"median {statistics.median(v):.2f} (n={len(v)})"
    a = statistics.quantiles(v, n=4)
    return f"median {statistics.median(v):.2f} (IQR {a[0]:.2f}-{a[2]:.2f}, n={len(v)})"


def full(o):
    return o["hfov"] != "" and o["bearing_rect"] != ""


def load(g, tag):
    g = Path(g)
    return dict(obs=read_csv(g / f"obs_{tag}.csv"), fires=read_csv(g / f"tri_{tag}_rect_fires.csv"),
                matches={m["fire_id"]: m for m in read_csv(g / f"val_{tag}_rect_matches.csv")},
                lofo={r["fire_id"]: r for r in read_csv(g / f"cal_{tag}_rect_lofo.csv")})


def compare(g, gt, pred, iou_thr=0.1, link_km=3.0):
    G, P = load(g, gt), load(g, pred)

    # --- rays: predicted boxes vs ground-truth boxes of the same image
    gt_by_file = defaultdict(list)
    for o in G["obs"]:
        gt_by_file[o["file"]].append(o)
    tp, fp, db = 0, 0, []
    for o in P["obs"]:
        if not full(o):
            continue
        best = max(((iou(box(o), box(t)), t) for t in gt_by_file.get(o["file"], [])), default=(0.0, None),
                   key=lambda x: x[0])
        if best[0] > iou_thr:
            tp += 1
            if full(best[1]):
                db.append(abs(angdiff(float(o["bearing_rect"]), float(best[1]["bearing_rect"]))))
        else:
            fp += 1

    # --- fires
    files = lambda f: set(f["files"].split(";"))  # noqa: E731
    gt_files = {f["fire_id"]: files(f) for f in G["fires"]}
    gt_by_id = {f["fire_id"]: f for f in G["fires"]}
    link, mislocated, unrelated = {}, [], []
    for f in P["fires"]:
        c = Counter({gid: len(files(f) & fs) for gid, fs in gt_files.items()})
        gid, n = c.most_common(1)[0] if c else (None, 0)
        if n == 0:
            unrelated.append(f)
            continue
        g0 = gt_by_id[gid]
        d_km = haversine_m(float(f["lat"]), float(f["lon"]), float(g0["lat"]), float(g0["lon"])) / 1000
        if d_km <= link_km:
            link[f["fire_id"]] = gid
        else:
            mislocated.append((f, gid, d_km))
    found = defaultdict(list)
    for pid, gid in link.items():
        found[gid].append(pid)

    # --- location, per ground-truth fire
    rows = []
    for f in G["fires"]:
        gid = f["fire_id"]
        gm, gl = G["matches"].get(gid, {}), G["lofo"].get(gid, {})
        row = dict(gt_fire_id=gid, t_first=f["t_first"], sites=f["sites"], splits=f["splits"], gt_n_rays=f["n_rays"],
                   found=int(gid in found), pred_fire_ids=";".join(found.get(gid, [])), pred_n_rays="", pred_sites="",
                   d_pred_gt_km="", inc_uid=gm.get("inc_uid", ""), gt_err_km=gm.get("dist_km", ""), pred_err_km="",
                   gt_err_uncal_km=gl.get("err_uncal_km", ""), gt_err_cal_km=gl.get("err_cal_km", ""),
                   pred_err_uncal_km="", pred_err_cal_km="")
        if gid in found:
            # the linked predicted fire with the most rays stands for this fire
            pf = max((x for x in P["fires"] if x["fire_id"] in found[gid]), key=lambda x: int(x["n_rays"]))
            pm, pl = P["matches"].get(pf["fire_id"], {}), P["lofo"].get(pf["fire_id"], {})
            row.update(pred_n_rays=pf["n_rays"], pred_sites=pf["sites"],
                       d_pred_gt_km=round(haversine_m(float(f["lat"]), float(f["lon"]), float(pf["lat"]), float(pf["lon"])) / 1000, 3))
            if pm.get("matched") == "1" and pm.get("inc_uid") == gm.get("inc_uid"):  # same incident only
                row.update(pred_err_km=pm["dist_km"], pred_err_uncal_km=pl.get("err_uncal_km", ""),
                           pred_err_cal_km=pl.get("err_cal_km", ""))
        rows.append(row)
    return dict(G=G, P=P, n_gt_rays=sum(full(o) for o in G["obs"]), tp=tp, fp=fp, db=db, link=link, found=found,
                mislocated=mislocated, unrelated=unrelated, rows=rows, iou_thr=iou_thr, link_km=link_km)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou", type=float, default=0.1)
    ap.add_argument("--link_km", type=float, default=3, help="max distance for a predicted fire to count as the same fire")
    a = ap.parse_args()
    g = Path(a.geo_dir)
    R = compare(g, a.gt, a.pred, a.iou, a.link_km)
    G, P, rows = R["G"], R["P"], R["rows"]

    print(f"rays: ground truth {R['n_gt_rays']}; predicted {R['tp'] + R['fp']} = {R['tp']} on a ground-truth box "
          f"(IoU > {a.iou}) + {R['fp']} elsewhere")
    print(f"  bearing difference predicted vs ground-truth ray (deg): {q(R['db'])}")
    nG, nP = len(G["fires"]), len(P["fires"])
    wf = lambda fl: sum(P["matches"].get(f["fire_id"], {}).get("matched") == "1" for f in fl)  # noqa: E731
    mis = R["mislocated"]
    print(f"fires: ground truth {nG}; predicted {nP}")
    print(f"  ground-truth fires found (a predicted fire within {a.link_km} km sharing an image): {len(R['found'])}/{nG} "
          f"({len(R['found']) / max(nG, 1):.0%}); predicted fires per found fire: "
          f"max {max((len(v) for v in R['found'].values()), default=0)}")
    print(f"  predicted fires on a ground-truth fire: {len(R['link'])}/{nP} ({len(R['link']) / max(nP, 1):.0%}); mislocated "
          f"(shares images, > {a.link_km} km away): {len(mis)} (median {statistics.median([d for _, _, d in mis]) if mis else 0:.1f} km; "
          f"WFIGS-matched {wf([f for f, _, _ in mis])}); unrelated (no shared image): {len(R['unrelated'])} "
          f"(WFIGS-matched {wf(R['unrelated'])})")
    for tag, D in (("ground truth", G), ("predicted", P)):
        m = [x for x in D["matches"].values() if x["matched"] == "1"]
        print(f"  WFIGS match ({tag}): {len(m)}/{len(D['fires'])} fires; error {q([float(x['dist_km']) for x in m])} km")

    out = g / f"compare_{a.pred}_vs_{a.gt}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  distance predicted fire <-> ground-truth fire (km): {q([r['d_pred_gt_km'] for r in rows if r['found']])}")
    both = [r for r in rows if r["pred_err_km"] != ""]
    print(f"paired on the same WFIGS incident: {len(both)} fires")
    for col, lab in (("err_km", "triangulation"), ("err_uncal_km", "robust, uncalibrated"), ("err_cal_km", "robust, LOFO-calibrated")):
        pr = [r for r in both if r["gt_" + col] != "" and r["pred_" + col] != ""]
        if pr:
            print(f"  {lab:24s} ground truth {q([float(r['gt_' + col]) for r in pr])} | "
                  f"predicted {q([float(r['pred_' + col]) for r in pr])}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
