"""Step 5f: camera fires vs NASA FIRMS satellite hotspots (MODIS, VIIRS S-NPP, VIIRS NOAA-20; archive 'SP' data).

Units (fires triangulated from labelled boxes, tri_<gt>_rect_fires.csv, are grouped so that nothing counts twice):
  * WFIGS incident: all triangulated fires matched to the same incident (val_<gt>_rect_matches.csv). Anchor = the
    reported origin; camera time = earliest first image of its fires; camera fix = its fire with the most rays.
  * unmatched fire: a triangulated fire with no WFIGS incident. Anchor = the camera fix. Flagged 'MX' when it lies
    south of the US-Mexico border (WFIGS covers the US only; FIRMS covers both).
Satellite hotspots of a unit = FIRMS detections within r km of its anchor and between camera time - --before_h and
camera time + --after_h; static land sources (type 2) and offshore (type 3) dropped; all confidence levels kept
(this can only make the satellites look earlier). Satellite time = first such hotspot; lead = satellite time -
camera time (positive = camera first). Detector time = first image where the out-of-fold detector (obs_<pred>.csv,
boxes >= fold tau) has a box on one of the unit's labelled boxes (IoU > 0.1): one camera seeing smoke.
Chance (null model): the same test at each unit's anchor in the time windows of the OTHER units (> 7 days apart);
the fetched days are exactly those windows, so no extra data is needed.

Writes <geo_dir>/firms_<gt>_units.csv (main radii) and prints a summary for each radius.
Usage: python -I firms_compare.py --geo_dir experiments/geo --firms Datasets/geo_sources/firms/hpwren_fires
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_fires import box, iou, read_csv  # noqa: E402
from geo_utils import haversine_m  # noqa: E402

SENSORS = {"MODIS": "MODIS", "VIIRS_SNPP": "VIIRS S-NPP", "VIIRS_NOAA20": "VIIRS NOAA-20"}
CLASSES = ["< 10 acres", "10-99 acres", "100-999 acres", ">= 1000 acres", "size not reported"]
BORDER = ((-117.124, 32.534), (-114.719, 32.718))  # US-Mexico border, straight-line approximation in this area


def south_of_border(lat, lon):
    (x0, y0), (x1, y1) = BORDER
    return lat < y0 + (lon - x0) * (y1 - y0) / (x1 - x0)


def load_hotspots(folder):
    seen, out = set(), []
    for fn in sorted(Path(folder).glob("*_SP_*.csv")):
        sensor = fn.name.split("_SP_")[0]
        for r in read_csv(fn):
            k = (sensor, r["satellite"], r["latitude"], r["longitude"], r["acq_date"], r["acq_time"])
            if k in seen:
                continue
            seen.add(k)
            if r.get("type", "0") in ("2", "3"):
                continue
            t = datetime.strptime(r["acq_date"] + r["acq_time"].zfill(4), "%Y-%m-%d%H%M")
            out.append(dict(sensor=sensor, t=t, lat=float(r["latitude"]), lon=float(r["longitude"]),
                            conf=r["confidence"], frp=float(r["frp"] or 0), daynight=r["daynight"]))
    out.sort(key=lambda h: h["t"])
    return out


def near(hs, lat, lon, t0, t1, r_km):
    return [h for h in hs if t0 <= h["t"] <= t1 and haversine_m(lat, lon, h["lat"], h["lon"]) <= r_km * 1000]


def q(v, f="{:.1f}"):
    if not v:
        return "n/a"
    if len(v) < 4:
        return f"median {f.format(statistics.median(v))} (n={len(v)})"
    a = statistics.quantiles(v, n=4)
    return f"median {f.format(statistics.median(v))} (IQR {f.format(a[0])} to {f.format(a[2])}, n={len(v)})"


def size_class(s):
    if s in ("", None):
        return CLASSES[4]
    s = float(s)
    return CLASSES[0] if s < 10 else CLASSES[1] if s < 100 else CLASSES[2] if s < 1000 else CLASSES[3]


def build_units(fires, matches, t_det, lofo):
    """lofo: fire_id -> row of cal_<gt>_rect_lofo.csv (camera fix error after leave-one-fire-out calibration)."""
    by_inc = defaultdict(list)
    units = []
    for f in fires:
        m = matches.get(f["fire_id"], {})
        if m.get("matched") == "1":
            by_inc[m["inc_uid"]].append(f)
        else:
            lat, lon = float(f["lat"]), float(f["lon"])
            units.append(dict(unit=f"fire{f['fire_id']}", kind="unmatched", country="MX" if south_of_border(lat, lon) else "US",
                              fire_ids=f["fire_id"], anchor_lat=lat, anchor_lon=lon, fix_lat=lat, fix_lon=lon,
                              t_cam=datetime.fromisoformat(f["t_first"]), t_det=t_det.get(f["fire_id"]),
                              inc_name="", inc_size_acres="", size_class="", t_wfigs=None, cam_err_km="", cam_err_cal_km=""))
    for uid, fs in by_inc.items():
        m = matches[fs[0]["fire_id"]]
        best = max(fs, key=lambda f: int(f["n_rays"]))
        td = [t_det[f["fire_id"]] for f in fs if f["fire_id"] in t_det]
        lo = lofo.get(best["fire_id"], {})
        units.append(dict(unit=uid, kind="WFIGS", country="US", fire_ids=";".join(f["fire_id"] for f in fs),
                          anchor_lat=float(m["inc_lat"]), anchor_lon=float(m["inc_lon"]),
                          fix_lat=float(best["lat"]), fix_lon=float(best["lon"]),
                          t_cam=min(datetime.fromisoformat(f["t_first"]) for f in fs), t_det=min(td) if td else None,
                          inc_name=m["inc_name"], inc_size_acres=m["inc_size"], size_class=size_class(m["inc_size"]),
                          t_wfigs=datetime.strptime(m["inc_discovery_utc"], "%Y-%m-%d %H:%M"),
                          cam_err_km=matches[best["fire_id"]]["dist_km"], cam_err_cal_km=lo.get("err_cal_km", "")))
    units.sort(key=lambda u: u["t_cam"])
    return units


def analyse(units, hs, r_km, before_h, after_h):
    rows = []
    for u in units:
        tc = u["t_cam"]
        H = near(hs, u["anchor_lat"], u["anchor_lon"], tc - timedelta(hours=before_h), tc + timedelta(hours=after_h), r_km)
        h0 = H[0] if H else None
        hours = lambda t: round((h0["t"] - t).total_seconds() / 3600, 2) if (h0 and t) else ""  # noqa: E731
        row = {k: u[k] for k in ("unit", "kind", "country", "fire_ids", "inc_name", "inc_size_acres", "size_class",
                                 "anchor_lat", "anchor_lon", "fix_lat", "fix_lon", "cam_err_km", "cam_err_cal_km")}
        row.update(radius_km=r_km, t_cam=tc.isoformat(), t_det=u["t_det"].isoformat() if u["t_det"] else "",
                   t_wfigs=u["t_wfigs"].isoformat() if u["t_wfigs"] else "", n_hot=len(H),
                   t_sat=h0["t"].isoformat() if h0 else "", sat_sensor=h0["sensor"] if h0 else "",
                   sat_conf=h0["conf"] if h0 else "", lead_cam_h=hours(tc), lead_det_h=hours(u["t_det"]),
                   lead_wfigs_h=hours(u["t_wfigs"]))
        for s in SENSORS:
            Hs = [h for h in H if h["sensor"] == s]
            row[f"lead_cam_h_{s}"] = round((Hs[0]["t"] - tc).total_seconds() / 3600, 2) if Hs else ""
        if h0:  # first overpass with hotspots: its hotspots' mean position vs the camera fix and the WFIGS origin
            g = [h for h in H if h["t"] == h0["t"] and h["sensor"] == h0["sensor"]]
            la, lo = statistics.mean(h["lat"] for h in g), statistics.mean(h["lon"] for h in g)
            row["d_sat_fix_km"] = round(haversine_m(la, lo, u["fix_lat"], u["fix_lon"]) / 1000, 2)
            row["d_sat_origin_km"] = round(haversine_m(la, lo, u["anchor_lat"], u["anchor_lon"]) / 1000, 2) \
                if u["kind"] == "WFIGS" else ""
        else:
            row["d_sat_fix_km"] = row["d_sat_origin_km"] = ""
        rows.append(row)
    return rows


def chance(units, hs, r_km, before_h, after_h, min_days=7):
    hit = tot = 0
    for u in units:
        for v in units:
            if abs((v["t_cam"] - u["t_cam"]).days) <= min_days:
                continue
            tot += 1
            hit += bool(near(hs, u["anchor_lat"], u["anchor_lon"], v["t_cam"] - timedelta(hours=before_h),
                             v["t_cam"] + timedelta(hours=after_h), r_km))
    return (hit / tot if tot else float("nan")), tot


def summary(rows, units_sub, hs, r_km, a, label):
    p0, npairs = chance(units_sub, hs, r_km, a.before_h, a.after_h)
    seen = [r for r in rows if r["t_sat"]]
    print(f"\n=== {label}: radius {r_km:g} km, window -{a.before_h:g} h .. +{a.after_h:g} h around the first camera image")
    print(f"seen by a satellite: {len(seen)}/{len(rows)} ({len(seen) / max(len(rows), 1):.0%}); chance {p0:.0%} "
          f"({npairs} null pairs)")
    for c in CLASSES:
        rc = [r for r in rows if r["size_class"] == c]
        if rc:
            print(f"  {c:15s} {sum(bool(r['t_sat']) for r in rc):3d}/{len(rc):3d}")
    for c in ("US", "MX"):
        rc = [r for r in rows if r["country"] == c]
        if rc and label.startswith("unmatched"):
            print(f"  {c}: {sum(bool(r['t_sat']) for r in rc)}/{len(rc)}")
    tab = dict(units=label.split(" (")[0], anchor="reported origin" if label.startswith("WFIGS") else "camera fix",
               radius_km=f"{r_km:g}", n=len(rows), seen=f"{len(seen)} ({len(seen) / max(len(rows), 1):.0%})",
               chance=f"{p0:.0%}", camera_first="", lead_cam_h="", detector_first="", sat_to_origin_km="",
               sat_to_fix_km="", cam_fix_to_origin_km="", cam_fix_cal_to_origin_km="")
    if not seen:
        return tab
    lc = [float(r["lead_cam_h"]) for r in seen]
    ld = [float(r["lead_det_h"]) for r in seen if r["lead_det_h"] != ""]
    do = [float(r["d_sat_origin_km"]) for r in seen if r["d_sat_origin_km"] != ""]
    ce = [float(r["cam_err_km"]) for r in seen if r["cam_err_km"] != ""]
    cc = [float(r["cam_err_cal_km"]) for r in seen if r["cam_err_cal_km"] != ""]
    mi = lambda v: f"{statistics.median(v):.1f} ({statistics.quantiles(v, n=4)[0]:.1f} to {statistics.quantiles(v, n=4)[2]:.1f})" \
        if len(v) >= 4 else (f"{statistics.median(v):.1f}" if v else "")  # noqa: E731
    tab.update(camera_first=f"{sum(x > 0 for x in lc)}/{len(lc)}", lead_cam_h=mi(lc),
               detector_first=f"{sum(x > 0 for x in ld)}/{len(ld)}", sat_to_origin_km=mi(do),
               sat_to_fix_km=mi([float(r["d_sat_fix_km"]) for r in seen]), cam_fix_to_origin_km=mi(ce),
               cam_fix_cal_to_origin_km=mi(cc))
    print(f"  satellite - first camera image (h): {q(lc)}; camera first {sum(x > 0 for x in lc)}/{len(lc)}; "
          f"satellite first {sum(x < 0 for x in lc)} ({', '.join(f'{x:.1f}' for x in sorted(lc) if x < 0)} h)")
    ld = [float(r["lead_det_h"]) for r in seen if r["lead_det_h"] != ""]
    print(f"  satellite - detector (h): {q(ld)}; detector first {sum(x > 0 for x in ld)}/{len(ld)}")
    lw = [float(r["lead_wfigs_h"]) for r in seen if r["lead_wfigs_h"] != ""]
    if lw:
        print(f"  satellite - WFIGS discovery (h): {q(lw)}; discovery first {sum(x > 0 for x in lw)}/{len(lw)}")
    for s, name in SENSORS.items():
        v = [float(r[f"lead_cam_h_{s}"]) for r in rows if r[f"lead_cam_h_{s}"] != ""]
        print(f"    {name:14s} units {len(v):2d}; lead {q(v)}")
    print("  first sensor: " + ", ".join(f"{SENSORS[s]} {sum(r['sat_sensor'] == s for r in seen)}" for s in SENSORS))
    print(f"  first-overpass hotspots vs camera fix (km): {q([float(r['d_sat_fix_km']) for r in seen])}")
    if do:
        print(f"  first-overpass hotspots vs WFIGS origin (km): {q(do)}; camera fix vs WFIGS origin, same units: "
              f"uncalibrated {q(ce)}, LOFO-calibrated {q(cc)}")
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--firms", required=True)
    ap.add_argument("--gt", default="gt")
    ap.add_argument("--pred", default="oof")
    ap.add_argument("--radii_wfigs", default="5,3,10", help="km around the WFIGS origin; the first is the main one")
    ap.add_argument("--tab_out", default="", help="folder for tab_firms.{csv,md}")
    ap.add_argument("--radii_unmatched", default="10,5,15", help="km around the camera fix; the first is the main one")
    ap.add_argument("--before_h", type=float, default=12)
    ap.add_argument("--after_h", type=float, default=48)
    a = ap.parse_args()
    g = Path(a.geo_dir)

    fires = read_csv(g / f"tri_{a.gt}_rect_fires.csv")
    matches = {m["fire_id"]: m for m in read_csv(g / f"val_{a.gt}_rect_matches.csv")}
    hs = load_hotspots(a.firms)
    print(f"hotspots: {len(hs)} (type 0/1, deduplicated); " + ", ".join(f"{n} {sum(h['sensor'] == s for h in hs)}"
                                                                       for s, n in SENSORS.items()))

    gt_obs = {f"{o['file']}#{o['box']}": o for o in read_csv(g / f"obs_{a.gt}.csv")}
    pred_by_file = defaultdict(list)
    for o in read_csv(g / f"obs_{a.pred}.csv"):
        pred_by_file[o["file"]].append(o)
    t_det = {}
    for f in fires:
        ts = [datetime.fromisoformat(gt_obs[k]["t"]) for k in f["keys"].split(";")
              if any(iou(box(p), box(gt_obs[k])) > 0.1 for p in pred_by_file.get(gt_obs[k]["file"], []))]
        if ts:
            t_det[f["fire_id"]] = min(ts)
    dd = [(t_det[f["fire_id"]] - datetime.fromisoformat(f["t_first"])).total_seconds() / 60 for f in fires if f["fire_id"] in t_det]
    print(f"triangulated fires {len(fires)}; out-of-fold detector hits one of its labelled boxes: {len(t_det)}; "
          f"detector time - first labelled image (min): {q(dd)}, = 0 for {sum(x == 0 for x in dd)}")

    lofo = {r["fire_id"]: r for r in read_csv(g / f"cal_{a.gt}_rect_lofo.csv")}
    units = build_units(fires, matches, t_det, lofo)
    W = [u for u in units if u["kind"] == "WFIGS"]
    U = [u for u in units if u["kind"] == "unmatched"]
    print(f"units: {len(W)} WFIGS incidents (from {sum(len(u['fire_ids'].split(';')) for u in W)} fires) + "
          f"{len(U)} unmatched fires (US {sum(u['country'] == 'US' for u in U)}, MX {sum(u['country'] == 'MX' for u in U)})")
    print("  WFIGS incidents by size: " + ", ".join(f"{c} {sum(u['size_class'] == c for u in W)}" for c in CLASSES))

    out_rows, tabs = [], []
    for sub, radii, label in ((W, a.radii_wfigs, "WFIGS incidents (anchor = reported origin)"),
                              (U, a.radii_unmatched, "unmatched fires (anchor = camera fix)")):
        for i, r_km in enumerate(float(x) for x in radii.split(",")):
            rows = analyse(sub, hs, r_km, a.before_h, a.after_h)
            tabs.append(summary(rows, sub, hs, r_km, a, label))
            tabs[-1]["main"] = "yes" if i == 0 else "sensitivity"
            if i == 0:
                out_rows += rows
    out = g / f"firms_{a.gt}_units.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n-> {out}")

    if a.tab_out:
        t = Path(a.tab_out)
        t.mkdir(parents=True, exist_ok=True)
        with open(t / "tab_firms.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tabs[0].keys()))
            w.writeheader()
            w.writerows(tabs)
        head = ["fires", "search centre", "radius (km)", "n", "seen by a satellite (%)", "chance",
                "camera first", "first hotspot - first camera image, median (IQR) h", "detector first",
                "first-overpass hotspots to reported origin, km", "first-overpass hotspots to camera fix, km",
                "camera fix to reported origin, km (uncalibrated)", "camera fix to reported origin, km (LOFO-calibrated)"]
        keys = ["units", "anchor", "radius_km", "n", "seen", "chance", "camera_first", "lead_cam_h", "detector_first",
                "sat_to_origin_km", "sat_to_fix_km", "cam_fix_to_origin_km", "cam_fix_cal_to_origin_km"]
        lines = [f"**Table 6. Camera fires vs NASA FIRMS hotspots (MODIS, VIIRS S-NPP, VIIRS NOAA-20 archive; HPWREN 2016-21). "
                 f"Window: {a.before_h:g} h before to {a.after_h:g} h after the first camera image; all confidence levels; "
                 f"rows marked * are sensitivity radii.**", "",
                 "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in tabs:
            cells = [str(r[k]) if r[k] != "" else "-" for k in keys]
            if r["main"] != "yes":
                cells[2] += "*"
            lines.append("| " + " | ".join(cells) + " |")
        (t / "tab_firms.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"-> {t / 'tab_firms.md'}")


if __name__ == "__main__":
    main()
