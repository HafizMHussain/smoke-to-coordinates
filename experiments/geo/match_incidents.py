"""Step 5b-3: validate triangulated fires against reported incident locations (WFIGS, NIFC), and measure bearing error.

Match rule: incidents discovered in [t_first - before_h, t_last + after_h] (UTC) and within --max_km of the triangulated
point; the nearest one wins. Chance level: the same rule with the fire times shifted by +-7, 14, 21, 28 days (null model).
Bearing residuals: for fires matched within --conf_km, every ray's observed bearing minus the true bearing from the
camera site to the incident's reported origin, for both lens models.

Outputs: <out_prefix>_matches.csv, <out_prefix>_rays.csv, summary printed.
Usage: python -I match_incidents.py --fires tri_gt_rect_fires.csv --obs obs_gt.csv --incidents <wfigs.geojson> --out_prefix val_gt
"""
import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_utils import angdiff, bearing_deg, haversine_m  # noqa: E402


def load_incidents(path):
    inc = []
    for f in json.loads(Path(path).read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        if not p.get("FireDiscoveryDateTime"):
            continue
        if p.get("InitialLatitude") and p.get("InitialLongitude"):
            lat, lon = p["InitialLatitude"], p["InitialLongitude"]
        elif f.get("geometry"):
            lon, lat = f["geometry"]["coordinates"][:2]
        else:
            continue
        inc.append(dict(t=p["FireDiscoveryDateTime"] / 1000.0, lat=lat, lon=lon, name=p.get("IncidentName") or "",
                        size=p.get("IncidentSize") or p.get("DiscoveryAcres") or "", kind=p.get("IncidentTypeCategory") or "",
                        uid=p.get("UniqueFireIdentifier") or ""))
    inc.sort(key=lambda r: r["t"])
    return inc


def ts(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def best_match(fire, inc, shift_s, a):
    t0 = ts(fire["t_first"]) + shift_s - a.before_h * 3600
    t1 = ts(fire["t_last"]) + shift_s + a.after_h * 3600
    best = None
    for r in inc:
        if r["t"] < t0:
            continue
        if r["t"] > t1:
            break
        d = haversine_m(float(fire["lat"]), float(fire["lon"]), r["lat"], r["lon"])
        if d <= a.max_km * 1000 and (best is None or d < best[0]):
            best = (d, r)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fires", required=True)
    ap.add_argument("--obs", required=True)
    ap.add_argument("--incidents", required=True)
    ap.add_argument("--before_h", type=float, default=6)
    ap.add_argument("--after_h", type=float, default=2)
    ap.add_argument("--max_km", type=float, default=15)
    ap.add_argument("--conf_km", type=float, default=3)
    ap.add_argument("--out_prefix", required=True)
    a = ap.parse_args()

    inc = load_incidents(a.incidents)
    with open(a.fires, encoding="utf-8") as fh:
        fires = list(csv.DictReader(fh))
    with open(a.obs, encoding="utf-8") as fh:
        obs = {f"{r['file']}#{r['box']}": r for r in csv.DictReader(fh)}

    rows, dists = [], []
    for f in fires:
        m = best_match(f, inc, 0, a)
        row = dict(fire_id=f["fire_id"], t_first=f["t_first"], sites=f["sites"], splits=f["splits"], n_pairs=f["n_pairs"],
                   lat=f["lat"], lon=f["lon"], rms_miss_m=f["rms_miss_m"], matched=0, dist_km="", inc_name="", inc_size="",
                   inc_discovery_utc="", disc_minus_first_min="", inc_lat="", inc_lon="", inc_uid="")
        if m:
            d, r = m
            dists.append(d / 1000)
            row.update(matched=1, dist_km=round(d / 1000, 3), inc_name=r["name"], inc_size=r["size"],
                       inc_discovery_utc=datetime.fromtimestamp(r["t"], timezone.utc).strftime("%Y-%m-%d %H:%M"),
                       disc_minus_first_min=round((r["t"] - ts(f["t_first"])) / 60, 1), inc_lat=r["lat"], inc_lon=r["lon"],
                       inc_uid=r["uid"])
        rows.append(row)

    # null model: same fires, times shifted by whole weeks
    null = []
    for k in (-28, -21, -14, -7, 7, 14, 21, 28):
        null.append(sum(1 for f in fires if best_match(f, inc, k * 86400, a)) / max(len(fires), 1))

    # bearing residuals for confidently matched fires
    ray_rows = []
    for row, f in zip(rows, fires):
        if not row["matched"] or row["dist_km"] > a.conf_km:
            continue
        for key in f["keys"].split(";"):  # only the rays that built this fire (not other boxes in the same images)
            o = obs[key]
            if o["hfov"] and o["bearing_rect"] != "":
                true_b = bearing_deg(float(o["site_lat"]), float(o["site_lon"]), float(row["inc_lat"]), float(row["inc_lon"]))
                ray_rows.append(dict(fire_id=f["fire_id"], file=o["file"], box=o["box"], site=o["site"], camera=o["camera"],
                                     cam_az=o["cam_az"], xc=o["xc"], true_bearing=round(true_b, 3),
                                     res_rect=round(angdiff(float(o["bearing_rect"]), true_b), 3),
                                     res_equi=round(angdiff(float(o["bearing_equi"]), true_b), 3),
                                     dist_km=round(haversine_m(float(o["site_lat"]), float(o["site_lon"]),
                                                               float(row["inc_lat"]), float(row["inc_lon"])) / 1000, 2)))

    for name, rr in (("matches", rows), ("rays", ray_rows)):
        if rr:
            with open(f"{a.out_prefix}_{name}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0].keys()))
                w.writeheader()
                w.writerows(rr)

    n = len(fires)
    if n == 0:
        print("no fires")
        return
    matched = sum(r["matched"] for r in rows)
    print(f"incidents loaded: {len(inc)}; fires: {n}; matched within {a.max_km} km: {matched} ({matched / n:.0%}); "
          f"chance (time-shifted) match rate: mean {statistics.mean(null):.0%} (min {min(null):.0%}, max {max(null):.0%})")
    if dists:
        q = statistics.quantiles(dists, n=4) if len(dists) > 3 else [float("nan")] * 3
        print(f"distance to reported origin: median {statistics.median(dists):.2f} km, IQR {q[0]:.2f}-{q[2]:.2f} km, "
              f"<1 km {sum(d < 1 for d in dists)}, <2 km {sum(d < 2 for d in dists)}, <5 km {sum(d < 5 for d in dists)}")
    if ray_rows:
        for col in ("res_rect", "res_equi"):
            v = [r[col] for r in ray_rows]
            print(f"bearing residual {col}: n={len(v)}, median {statistics.median(v):+.2f} deg, "
                  f"median |res| {statistics.median(abs(x) for x in v):.2f} deg")


if __name__ == "__main__":
    main()
