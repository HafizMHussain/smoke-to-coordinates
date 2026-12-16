"""Step 5b-1: turn smoke boxes into geographic bearings (one row per box).

bearing = camera azimuth + horizontal angle of the box centre column (pixel_offset_deg, rectilinear and equidistant models).
Boxes come either from the ground-truth labels (--boxes gt) or from a YOLO prediction folder with confidences
(--boxes "<dir with {split}>" --conf 0.11).

Camera geometry:
  HPWREN fixed 'mobo' cameras: site lat/lon from sites.csv (HPWREN sites.js), declared azimuth (n/e/s/w or sites.js value),
    horizontal view 90 deg (HPWREN user guide). smer-tcs10 (single camera in 2016-21) assumed 135 deg = today's tcs10-1.
    smer-tcs9 (single camera in 2016-21, no direction in its name) and IQeye cameras: azimuth / view unknown -> no bearing.
  AWF nvseismolab: pan angle from the name, field of view unknown (zoom) -> centre bearing only (bearing = pan), flagged.
Timestamps: the HPWREN times in the PyroNear2025 names are Europe/Paris local time (CET/CEST), NOT UTC: against WFIGS
  discovery times of matched fires they sit +120 min (summer) / +58 min (winter) late. They are converted to UTC here
  (column t; the raw name time is kept in t_name). AWF names: time zone unknown (hours peak 11-16), left as is.

Usage: python -I bearings.py --geo_dir experiments/geo --images Datasets/.../Pyro25 --boxes gt --out experiments/geo/obs_gt.csv
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own helpers (python -I does not add the script folder)
from geo_utils import pixel_offset_deg, wrap360  # noqa: E402

HFOV_MOBO = 90.0
NAME_TZ = {"hpwren": ZoneInfo("Europe/Paris")}  # verified against WFIGS discovery times (see docstring)
UTC = ZoneInfo("UTC")


def to_utc(name_time: str, source: str):
    """-> (time string, tz label). Converts sources whose name time zone is known; leaves the others untouched."""
    if not name_time:
        return "", ""
    if source in NAME_TZ:
        t = datetime.fromisoformat(name_time).replace(tzinfo=NAME_TZ[source]).astimezone(UTC)
        return t.strftime("%Y-%m-%dT%H:%M:%S"), "UTC"
    return name_time, "unknown"


def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def camera_geometry(r):
    """-> (azimuth, az_source, hfov) for an image_index row."""
    cam = r["camera"].lower()
    if r["source"] == "hpwren":
        if "iqeye" in cam:
            return (float(r["az_name"]) if r["az_name"] else None), "name n/e/s/w (IQeye)", None
        if r["az_name"] != "":
            src = "sites.js" if "-" in cam else "name n/e/s/w"
            return float(r["az_name"]), src, HFOV_MOBO
        if r["site"] == "smertcs10":
            return 135.0, "ASSUMED = today's smer-tcs10-1 (135)", HFOV_MOBO
        return None, "unknown", HFOV_MOBO
    if r["source"] == "awf" and r["az_name"] != "":
        return float(r["az_name"]), "AWF pan angle in name", None
    return None, "unknown", None


def read_boxes(path: Path, conf_min: float):
    if not path.exists():
        return []
    out = []
    for ln in path.read_text().splitlines():
        v = ln.split()
        if len(v) < 5:
            continue
        conf = float(v[5]) if len(v) > 5 else 1.0
        if conf >= conf_min:
            out.append((float(v[1]), float(v[2]), float(v[3]), float(v[4]), conf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True, help="folder with image_index.csv and sites.csv")
    ap.add_argument("--images", required=True, help="Pyro25 folder (images/{split}, labels/{split})")
    ap.add_argument("--boxes", default="gt", help="'gt' or a prediction label folder containing '{split}'")
    ap.add_argument("--conf", type=float, default=0.0, help="min confidence for predicted boxes")
    ap.add_argument("--sources", default="hpwren,awf")
    ap.add_argument("--splits", default="train,val,test", help="image splits to use (predictions exist for val,test only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    geo, root = Path(a.geo_dir), Path(a.images)
    sites = {(s["source"], s["site"]): s for s in read_csv(geo / "sites.csv")}
    wanted = set(a.sources.split(","))
    splits = set(a.splits.split(","))

    rows, n_img = [], 0
    for r in read_csv(geo / "image_index.csv"):
        if r["source"] not in wanted or r["split"] not in splits:
            continue
        s = sites.get((r["source"], r["site"]))
        if not s or not s["lat"]:
            continue
        stem = Path(r["file"]).stem
        lab = (root / "labels" / r["split"] / f"{stem}.txt") if a.boxes == "gt" else Path(a.boxes.format(split=r["split"])) / f"{stem}.txt"
        boxes = read_boxes(lab, a.conf)
        if not boxes:
            continue
        n_img += 1
        az, az_src, hfov = camera_geometry(r)
        t, tz = to_utc(r["timestamp"], r["source"])
        with Image.open(root / "images" / r["split"] / r["file"]) as im:
            w_px, h_px = im.size
        for i, (xc, yc, bw, bh, conf) in enumerate(boxes):
            u = xc - 0.5
            row = dict(split=r["split"], file=r["file"], source=r["source"], site=r["site"], camera=r["camera"],
                       t=t, tz=tz, t_name=r["timestamp"],
                       site_lat=s["lat"], site_lon=s["lon"], site_elev_m=s["elev_m"], coord_source=s["coord_source"],
                       cam_az=az if az is not None else "", az_source=az_src, hfov=hfov or "", img_w=w_px, img_h=h_px,
                       box=i, conf=round(conf, 4), xc=round(xc, 5), yc=round(yc, 5), bw=round(bw, 5), bh=round(bh, 5),
                       bearing_rect="", bearing_equi="", half_width_deg="")
            if az is not None and hfov:
                row["bearing_rect"] = round(wrap360(az + pixel_offset_deg(u, hfov, "rectilinear")), 3)
                row["bearing_equi"] = round(wrap360(az + pixel_offset_deg(u, hfov, "equidistant")), 3)
                row["half_width_deg"] = round(abs(pixel_offset_deg(u + bw / 2, hfov) - pixel_offset_deg(u - bw / 2, hfov)) / 2, 3)
            elif az is not None:
                row["bearing_rect"] = row["bearing_equi"] = round(wrap360(az), 3)  # centre of view only
            rows.append(row)

    out = Path(a.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with_b = sum(1 for x in rows if x["bearing_rect"] != "" and x["hfov"] != "")
    print(f"{n_img} images with boxes -> {len(rows)} boxes; {with_b} with a full bearing (known azimuth + field of view) -> {out}")


if __name__ == "__main__":
    main()
