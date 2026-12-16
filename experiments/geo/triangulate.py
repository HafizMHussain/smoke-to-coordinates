"""Step 5b-2: triangulate smoke from bearings seen at >= 2 camera sites at (nearly) the same time.

Pairs: two boxes from different sites, |dt| <= --max_dt_s, rays crossing at an angle in [--min_angle, 180 - --min_angle],
the intersection in front of both cameras and within --max_range_km of each.
Fires: pairs linked when their intersections are within --link_km and --link_h (union-find); each fire is then located by
least squares over all its distinct rays (geo_utils.intersect_many), with the rms perpendicular miss distance.

Outputs: <out_prefix>_pairs.csv, <out_prefix>_fires.csv
Usage: python -I triangulate.py --obs obs_gt.csv --model rectilinear --out_prefix tri_gt
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_utils import angdiff, from_local, haversine_m, intersect_many, intersect_two, to_local  # noqa: E402


def load_obs(path, model, include_assumed):
    col = "bearing_rect" if model == "rectilinear" else "bearing_equi"
    obs = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["tz"] != "UTC" or not r["hfov"] or r[col] == "" or not r["t"]:
                continue
            if not include_assumed and (r["coord_source"].startswith("ASSUMED") or r["az_source"].startswith("ASSUMED")):
                continue
            r["b"] = float(r[col])
            r["lat"], r["lon"] = float(r["site_lat"]), float(r["site_lon"])
            r["ts"] = datetime.fromisoformat(r["t"]).timestamp()
            r["key"] = f"{r['file']}#{r['box']}"
            obs.append(r)
    obs.sort(key=lambda r: r["ts"])
    return obs


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        self.p[self.find(i)] = self.find(j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", required=True)
    ap.add_argument("--model", default="rectilinear", choices=["rectilinear", "equidistant"])
    ap.add_argument("--max_dt_s", type=float, default=300)
    ap.add_argument("--min_angle", type=float, default=10)
    ap.add_argument("--max_range_km", type=float, default=60)
    ap.add_argument("--link_km", type=float, default=3)
    ap.add_argument("--link_h", type=float, default=3)
    ap.add_argument("--include_assumed", action="store_true")
    ap.add_argument("--out_prefix", required=True)
    a = ap.parse_args()

    obs = load_obs(a.obs, a.model, a.include_assumed)
    pairs = []
    for i, o1 in enumerate(obs):
        for o2 in obs[i + 1:]:
            if o2["ts"] - o1["ts"] > a.max_dt_s:
                break
            if o1["site"] == o2["site"]:
                continue
            cross = abs(angdiff(o1["b"], o2["b"]))
            if not (a.min_angle <= cross <= 180 - a.min_angle):
                continue
            lat0, lon0 = (o1["lat"] + o2["lat"]) / 2, (o1["lon"] + o2["lon"]) / 2
            p1, p2 = to_local(lat0, lon0, o1["lat"], o1["lon"]), to_local(lat0, lon0, o2["lat"], o2["lon"])
            res = intersect_two(p1, o1["b"], p2, o2["b"])
            if res is None:
                continue
            pt, t1, t2 = res
            if not (500 < t1 < a.max_range_km * 1000 and 500 < t2 < a.max_range_km * 1000):
                continue
            lat, lon = from_local(lat0, lon0, *pt)
            pairs.append(dict(t1=o1["t"], t2=o2["t"], ts=min(o1["ts"], o2["ts"]), site1=o1["site"], site2=o2["site"],
                              split1=o1["split"], split2=o2["split"], key1=o1["key"], key2=o2["key"],
                              b1=o1["b"], b2=o2["b"], cross_deg=round(cross, 2),
                              range1_km=round(t1 / 1000, 2), range2_km=round(t2 / 1000, 2),
                              lat=round(lat, 6), lon=round(lon, 6)))

    # link pairs into fires
    dsu = DSU(len(pairs))
    order = sorted(range(len(pairs)), key=lambda k: pairs[k]["ts"])
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            if pairs[j]["ts"] - pairs[i]["ts"] > a.link_h * 3600:
                break
            if haversine_m(pairs[i]["lat"], pairs[i]["lon"], pairs[j]["lat"], pairs[j]["lon"]) <= a.link_km * 1000:
                dsu.union(i, j)
    groups = defaultdict(list)
    for k in range(len(pairs)):
        groups[dsu.find(k)].append(k)

    by_key = {o["key"]: o for o in obs}
    fires = []
    for fid, (g, ks) in enumerate(sorted(groups.items(), key=lambda kv: min(pairs[k]["ts"] for k in kv[1]))):
        keys = sorted({pairs[k]["key1"] for k in ks} | {pairs[k]["key2"] for k in ks})
        rays = [by_key[k] for k in keys]
        lat0 = statistics.median(pairs[k]["lat"] for k in ks)
        lon0 = statistics.median(pairs[k]["lon"] for k in ks)
        pt, rms = intersect_many([to_local(lat0, lon0, r["lat"], r["lon"]) for r in rays], [r["b"] for r in rays])
        lat, lon = from_local(lat0, lon0, *pt) if pt else (lat0, lon0)
        for k in ks:
            pairs[k]["fire_id"] = fid
        splits = sorted({r["split"] for r in rays})
        fires.append(dict(fire_id=fid, t_first=min(r["t"] for r in rays), t_last=max(r["t"] for r in rays),
                          n_pairs=len(ks), n_rays=len(rays), n_images=len({r["file"] for r in rays}),
                          sites=";".join(sorted({r["site"] for r in rays})), splits=";".join(splits),
                          n_test_images=len({r["file"] for r in rays if r["split"] == "test"}),
                          lat=round(lat, 6), lon=round(lon, 6), lat_median=round(lat0, 6), lon_median=round(lon0, 6),
                          rms_miss_m=round(rms, 1) if rms is not None else "",
                          files=";".join(sorted({r["file"] for r in rays})), keys=";".join(keys)))

    for name, rows in (("pairs", pairs), ("fires", fires)):
        if rows:
            with open(f"{a.out_prefix}_{name}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    multi_split = sum(1 for f in fires if "test" in f["splits"] and f["splits"] != "test")
    print(f"{len(obs)} rays -> {len(pairs)} pairs -> {len(fires)} fires "
          f"({sum(1 for f in fires if f['n_pairs'] >= 3)} with >= 3 pairs); fires with test images: "
          f"{sum(1 for f in fires if 'test' in f['splits'])}, of which also in train/val: {multi_split}")


if __name__ == "__main__":
    main()
