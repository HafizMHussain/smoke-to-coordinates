"""Step 5c: per-camera azimuth self-calibration from reported incidents, evaluated leave-one-fire-out (LOFO).

For every fire matched to an incident (match_incidents.py), each ray's residual = observed bearing - true bearing from
the camera site to the incident origin. A camera's azimuth offset = median over fires of its per-fire median residual
(so a fire with many images does not dominate). LOFO: to locate fire f, offsets are estimated from all OTHER fires only;
cameras seen in no other fire keep offset 0. Fire f is then re-located by robust least squares over its rays
(one refit after dropping rays that miss by > --drop_deg), with and without the offsets, and compared with the incident.

Also estimates the azimuth of cameras without one (e.g. 2016-21 smer-tcs9): for each image of such a camera taken within
--max_dt_s of a matched fire, azimuth = true bearing to the incident - pixel offset of the box; median over fires.

Outputs: <out_prefix>_lofo.csv (per fire), <out_prefix>_offsets.csv (per camera, all fires), summary printed.
Usage: python -I calibrate.py --obs obs_gt.csv --fires tri_gt_rect_fires.csv --matches val_gt_rect_matches.csv --out_prefix cal_gt
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_utils import angdiff, bearing_deg, from_local, haversine_m, intersect_many, pixel_offset_deg, to_local, wrap360  # noqa: E402


def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cam_key(o):
    return f"{o['site']}|{o['cam_az']}"


def locate(rays, offsets, drop_deg):
    """Robust LS location of rays [(obs, bearing)], bearings corrected by offsets[cam]. -> (lat, lon, n_used) or None."""
    pts = [(o, wrap360(b - offsets.get(cam_key(o), 0.0))) for o, b in rays]
    for _ in range(2):
        if len({o["site"] for o, _ in pts}) < 2:
            return None
        lat0 = statistics.mean(float(o["site_lat"]) for o, _ in pts)
        lon0 = statistics.mean(float(o["site_lon"]) for o, _ in pts)
        p, _ = intersect_many([to_local(lat0, lon0, float(o["site_lat"]), float(o["site_lon"])) for o, _ in pts],
                              [b for _, b in pts])
        if p is None:
            return None
        lat, lon = from_local(lat0, lon0, *p)
        keep = [(o, b) for o, b in pts
                if abs(angdiff(b, bearing_deg(float(o["site_lat"]), float(o["site_lon"]), lat, lon))) <= drop_deg]
        if len(keep) == len(pts) or len({o["site"] for o, _ in keep}) < 2:
            return lat, lon, len(pts)
        pts = keep
    return lat, lon, len(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", required=True)
    ap.add_argument("--fires", required=True)
    ap.add_argument("--matches", required=True)
    ap.add_argument("--model", default="rectilinear", choices=["rectilinear", "equidistant"])
    ap.add_argument("--drop_deg", type=float, default=8)
    ap.add_argument("--max_dt_s", type=float, default=300)
    ap.add_argument("--mode", default="lofo", choices=["lofo", "past"],
                    help="lofo: offsets from all other fires; past: only from fires that started >= 1 day earlier")
    ap.add_argument("--out_prefix", required=True)
    a = ap.parse_args()
    col = "bearing_rect" if a.model == "rectilinear" else "bearing_equi"

    obs = {f"{o['file']}#{o['box']}": o for o in read_csv(a.obs)}
    fires = {f["fire_id"]: f for f in read_csv(a.fires)}
    matched = [m for m in read_csv(a.matches) if m["matched"] == "1"]

    # per-fire, per-camera median residual against the incident
    rays_of, resid = {}, defaultdict(dict)  # resid[cam][fire] = median residual
    for m in matched:
        f = fires[m["fire_id"]]
        il, io = float(m["inc_lat"]), float(m["inc_lon"])
        rays = [(obs[k], float(obs[k][col])) for k in f["keys"].split(";")]
        rays_of[m["fire_id"]] = (rays, il, io)
        per_cam = defaultdict(list)
        for o, b in rays:
            per_cam[cam_key(o)].append(angdiff(b, bearing_deg(float(o["site_lat"]), float(o["site_lon"]), il, io)))
        for c, v in per_cam.items():
            resid[c][m["fire_id"]] = statistics.median(v)

    t_start = {fid: fires[fid]["t_first"] for fid in rays_of}

    def usable(f2, fid):
        # lofo: every other fire; past: only fires that started at least a day before (operational setting)
        if a.mode == "past":
            return datetime.fromisoformat(t_start[f2]).timestamp() < datetime.fromisoformat(t_start[fid]).timestamp() - 86400
        return f2 != fid

    def offsets_without(fid):
        return {c: statistics.median(v for f2, v in d.items() if usable(f2, fid))
                for c, d in resid.items() if any(usable(f2, fid) for f2 in d)}

    lofo = []
    for m in matched:
        fid = m["fire_id"]
        rays, il, io = rays_of[fid]
        unc = locate(rays, {}, a.drop_deg)
        off = offsets_without(fid)
        cal = locate(rays, off, a.drop_deg)
        if not unc or not cal:
            continue
        cams = sorted({cam_key(o) for o, _ in rays})
        lofo.append(dict(fire_id=fid, t_first=m["t_first"], sites=m["sites"], splits=m["splits"], n_rays=len(rays),
                         cams=";".join(cams), n_cams_calibrated=sum(c in off for c in cams), inc_name=m["inc_name"],
                         err_uncal_km=round(haversine_m(unc[0], unc[1], il, io) / 1000, 3),
                         err_cal_km=round(haversine_m(cal[0], cal[1], il, io) / 1000, 3),
                         lat_unc=round(unc[0], 6), lon_unc=round(unc[1], 6),
                         lat_cal=round(cal[0], 6), lon_cal=round(cal[1], 6), inc_lat=il, inc_lon=io))

    # offsets from all fires (to apply later to new detections)
    off_rows = []
    for c, d in sorted(resid.items(), key=lambda kv: -len(kv[1])):
        v = list(d.values())
        off_rows.append(dict(camera=c, n_fires=len(v), offset_deg=round(statistics.median(v), 2),
                             spread_mad_deg=round(statistics.median(abs(x - statistics.median(v)) for x in v), 2),
                             per_fire=";".join(f"{x:+.1f}" for x in v)))

    # azimuth of cameras without one, from matched fires at the same time
    t_of = {fid: (datetime.fromisoformat(fires[fid]["t_first"]).timestamp(), datetime.fromisoformat(fires[fid]["t_last"]).timestamp())
            for fid in rays_of}
    est = defaultdict(lambda: defaultdict(list))
    for o in obs.values():
        if o["cam_az"] != "" or not o["hfov"] or o["tz"] != "UTC" or not o["t"]:
            continue
        t = datetime.fromisoformat(o["t"]).timestamp()
        for fid, (rays, il, io) in rays_of.items():
            if t_of[fid][0] - a.max_dt_s <= t <= t_of[fid][1] + a.max_dt_s:
                tb = bearing_deg(float(o["site_lat"]), float(o["site_lon"]), il, io)
                if haversine_m(float(o["site_lat"]), float(o["site_lon"]), il, io) < 60000:
                    u = float(o["xc"]) - 0.5
                    est[o["site"]][fid].append(wrap360(tb - pixel_offset_deg(u, float(o["hfov"]), a.model)))
    for site, d in est.items():
        per_fire = [statistics.median(v) for v in d.values()]
        print(f"azimuth estimate for {site}: fires {len(per_fire)}, per-fire {[round(x, 1) for x in per_fire]}, "
              f"median {statistics.median(per_fire):.1f} deg")

    for name, rows in (("lofo", lofo), ("offsets", off_rows)):
        with open(f"{a.out_prefix}_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def summ(v):
        q = statistics.quantiles(v, n=4)
        return (f"median {statistics.median(v):.2f} km (IQR {q[0]:.2f}-{q[2]:.2f}); <1 km {sum(x < 1 for x in v)}, "
                f"<2 km {sum(x < 2 for x in v)}, <5 km {sum(x < 5 for x in v)} of {len(v)}")
    u = [r["err_uncal_km"] for r in lofo]
    c = [r["err_cal_km"] for r in lofo]
    print(f"LOFO fires: {len(lofo)} (cameras calibrated per fire: median "
          f"{statistics.median(r['n_cams_calibrated'] for r in lofo)})")
    print("  uncalibrated:", summ(u))
    print("  calibrated  :", summ(c))
    better = sum(ci < ui for ui, ci in zip(u, c))
    print(f"  calibration improves {better}/{len(lofo)} fires", end="")
    try:
        from scipy.stats import wilcoxon
        print(f"; Wilcoxon signed-rank p = {wilcoxon(u, c).pvalue:.2g}")
    except Exception as e:  # scipy missing
        print(f" (no Wilcoxon: {e})")


if __name__ == "__main__":
    main()
