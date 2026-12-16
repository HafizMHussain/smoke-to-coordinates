"""Step 5g: how much of the landscape and of the past ignitions can a camera network see, and where should new cameras go?

Study area: San Diego County (Census 2023 boundary, land only). Demand: WFIGS wildfire incidents 2016-2021 whose point of
origin lies in the county (category WF; prescribed burns excluded).

Networks (towers = camera sites; sites <= 0.5 km apart are merged and their fields of view combined):
  N1  'benchmark'      HPWREN sites that appear in PyroNear2025 with verified coordinates (fields of view from HPWREN
                         sites.js, HPWREN-owned cameras, 90 deg each). The 2016-21 network the benchmark images come from.
  N2  'hpwren_2026'    every HPWREN site in sites.js with an active HPWREN camera (fetched 2026-12-10).
  N3  'all_2026'       N2 + ALERTCalifornia/ALERTWildfire cameras (sites.js 'alert' cameras and the Cal OES camera layer),
                         pan-tilt-zoom, treated as 360 deg.
Only towers within 60 km of the county land are used.

A target (ignition point, or a 500 m land grid cell) is
  'seen' by a tower if it is within the detection range R, inside a camera's field of view, and a point h metres above the
         ground there is in line of sight (viewshed.py: 64 m terrain, curvature + refraction);
  'locatable' if >= 2 towers see it with lines of sight crossing at 10-170 deg (the triangulation rule of Step 5b).
Calibration on the fires our cameras really filmed (Step 5b fires matched to WFIGS): R = 95th percentile of the
camera-origin distances (rounded up to 5 km). Line of sight to those origins is compared, for plume heights 0-800 m, with
a null model (same camera, same distance, 11 other bearings; also with a 1 km disc for location error). Result: the filmed
origins are no more often in sight than the null until the plume is 400-800 m tall, i.e. cameras film plumes that have
cleared the terrain. The planning plume height h (default 100 m, a young plume) is therefore a choice, with all heights
reported as sensitivity.

Placement (maximal covering): add k towers (360 deg cameras, 10 m mast) to N1, chosen from candidate sites = terrain
summits in the county (local maxima within 2.5 km with >= 150 m of relief within 5 km) + every N2/N3 tower not in N1.
  greedy on 'seen' ignitions, greedy on 'locatable' ignitions, exact MILP on 'seen' (HiGHS via scipy), random sets;
  temporal hold-out: choose on 2016-2018 ignitions, score on 2019-2021.

Outputs in --out_dir: validation_pairs.csv, validation_summary.csv, towers.csv, candidates.csv, incidents.csv,
coverage_networks.csv, coverage_sensitivity.csv, placement_curves.csv, placement_sites.csv, holdout_curves.csv,
grids.npz (for the figure), coverage_summary.md; and --tab_out/tab_coverage.{md,csv}.

Run: python -I coverage.py --geo_dir . --sources ../../Datasets/geo_sources --out_dir coverage --tab_out ../../paper/tables
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, identity

sys.path.insert(0, str(Path(__file__).resolve().parent))
import viewshed as vs  # noqa: E402

SD_GEOID = "06073"
DEM_BBOX = (-118.26, 31.98, -115.43, 34.06)
DEM_ZOOM = 11
HEIGHTS = [0, 10, 25, 50, 100, 200, 400, 800]  # <= 8: stored as bits of a uint8
MIN_CROSS = 10.0
MERGE_KM = 0.5
REGION_KM = 60.0
DEFAULT_AGL = 10.0
GRID_M = 500.0


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


# ------------------------------------------------------------------------------------------------ inputs
def load_sitesjs(p):
    t = Path(p).read_text(encoding="utf-8")
    return json.loads(t[t.index("{"): t.rindex("}") + 1])


def cams_of(site, owner, active_only):
    out, agl = [], []
    for c in (site.get("cams") or {}).values():
        if c.get("owner") != owner or (active_only and c.get("active") != "y"):
            continue
        if owner == "hpwren" and c.get("azimuth") is None:
            continue
        out.append((float(c.get("azimuth") or 0.0), float(c.get("horizontalView") or 90.0) if owner == "hpwren" else 360.0))
        if c.get("agl"):
            agl.append(float(c["agl"]))
    return out, agl


def tower(tid, name, lat, lon, fov, agl, elev, src):
    fov = sorted(set(fov))
    return dict(id=tid, name=name, lat=float(lat), lon=float(lon), fov=fov,
                agl=max([a for a in agl if a and a > 0] or [DEFAULT_AGL]), elev=elev, src=src, members=[tid])


def merge_towers(ts, km=MERGE_KM):
    out = []
    for t in ts:
        for o in out:
            if hav_km(o["lat"], o["lon"], t["lat"], t["lon"]) <= km:
                o["fov"] = sorted(set(o["fov"]) | set(t["fov"]))
                o["agl"] = max(o["agl"], t["agl"])
                o["elev"] = max([e for e in (o["elev"], t["elev"]) if e is not None], default=None)
                o["members"] += t["members"]
                o["src"] = o["src"] if t["src"] in o["src"] else o["src"] + "+" + t["src"]
                break
        else:
            out.append(dict(t, members=list(t["members"])))
    return out


def build_networks(geo, src):
    sj = load_sitesjs(src / "hpwren" / "sites.js.txt")
    n1, val_sites = [], {}
    for r in read_csv(geo / "sites.csv"):
        if r["source"] != "hpwren" or not r["lat"]:
            continue
        key = r["meta_id"] or r["site"]
        s = sj.get(key)
        fov, agl = cams_of(s, "hpwren", False) if s else ([], [])
        if not fov:
            fov = [(float(a), 90.0) for a in r["azimuths"].split(";") if a]
        t = tower("hpwren:" + r["site"], r["meta_name"] or r["site"], r["lat"], r["lon"], fov, agl,
                  float(r["elev_m"]) if r["elev_m"] else None, "HPWREN")
        val_sites[r["site"]] = dict(t, assumed=r["coord_source"].startswith("ASSUMED"))
        if not r["coord_source"].startswith("ASSUMED"):
            n1.append(t)
    n2 = []
    for k, s in sj.items():
        fov, agl = cams_of(s, "hpwren", True)
        if fov:
            n2.append(tower("hpwren:" + k, s.get("name", k), s["lat"], s["long"], fov, agl, s.get("elev"), "HPWREN"))
    n3 = list(n2)
    for k, s in sj.items():
        fov, agl = cams_of(s, "alert", True)
        if fov:
            n3.append(tower("alert:" + k, s.get("name", k), s["lat"], s["long"], [(0.0, 360.0)], agl, s.get("elev"),
                            "ALERTCalifornia"))
    g = json.loads((src / "caloes_webcams" / "camera_locations.geojson").read_text(encoding="utf-8"))
    for f in g["features"]:
        p = f["properties"]
        if p.get("Source") not in ("Alert California", "Alert Wildfire") or not f.get("geometry"):
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        n3.append(tower("caloes:" + str(p.get("Camera_ID") or p.get("OBJECTID")), p.get("Location") or "", lat, lon,
                        [(0.0, 360.0)], [], None, "ALERTCalifornia" if p["Source"] == "Alert California" else "ALERTWildfire"))
    return {"N1": n1, "N2": n2, "N3": n3}, val_sites


def load_incidents(src, rings):
    g = json.loads((src / "wfigs" / "incidents_socal_2016_2021.geojson").read_text(encoding="utf-8"))
    seen, rows = set(), []
    for f in g["features"]:
        p = f["properties"]
        if p.get("IncidentTypeCategory") != "WF" or not f.get("geometry"):
            continue
        uid = p.get("UniqueFireIdentifier") or p.get("IrwinID") or str(p.get("OBJECTID"))
        if uid in seen:
            continue
        seen.add(uid)
        lon, lat = f["geometry"]["coordinates"][:2]
        t = datetime.fromtimestamp(p["FireDiscoveryDateTime"] / 1000, timezone.utc)
        rows.append(dict(uid=uid, name=p.get("IncidentName") or "", lat=lat, lon=lon, year=t.year,
                         acres=p.get("FinalAcres") or p.get("DiscoveryAcres") or "", county=p.get("POOCounty") or ""))
    lat = np.array([r["lat"] for r in rows])
    lon = np.array([r["lon"] for r in rows])
    keep = vs.inside_rings(rings, lon, lat)
    return [r for r, k in zip(rows, keep) if k]


def land_grid(dem, rings, step_m=GRID_M):
    allp = np.vstack(rings)
    lat0, lat1 = allp[:, 1].min(), allp[:, 1].max()
    lon0, lon1 = allp[:, 0].min(), allp[:, 0].max()
    dlat = step_m / 111195.0
    dlon = step_m / (111195.0 * math.cos(math.radians((lat0 + lat1) / 2)))
    la, lo = np.meshgrid(np.arange(lat1, lat0, -dlat), np.arange(lon0, lon1, dlon), indexing="ij")
    raw = map_raw(dem, la, lo)
    ok = vs.inside_rings(rings, lo, la) & (raw > 0)
    return la[ok], lo[ok], dict(shape=la.shape, mask=ok, lat=la[:, 0], lon=lo[0, :])


def map_raw(dem, lat, lon):
    r, c = dem.rc(lat, lon)
    r = np.clip(np.rint(r).astype(int), 0, dem.raw.shape[0] - 1)
    c = np.clip(np.rint(c).astype(int), 0, dem.raw.shape[1] - 1)
    return dem.raw[r, c]


def summits(dem, rings, win_km=2.5, relief_win_km=5.0, min_relief=150.0):
    cell = dem.dlat * 111195.0
    w = 2 * int(round(win_km * 1000 / cell)) + 1
    wr = 2 * int(round(relief_win_km * 1000 / cell)) + 1
    z = dem.z
    pk = (z == maximum_filter(z, size=w)) & (z - minimum_filter(z, size=wr) >= min_relief) & (z > 0)
    r, c = np.nonzero(pk)
    lat, lon = dem.lat[r], dem.lon[c]
    ok = vs.inside_rings(rings, lon, lat)
    return lat[ok], lon[ok], z[r, c][ok]


# ------------------------------------------------------------------------------------------------ coverage logic
def z_obs_of(dem, t):
    """Camera height a.s.l.: highest of (DEM within +-1 cell, station elevation from sites.js) + mast height."""
    g = dem.local_max(t["lat"], t["lon"], 1)
    return max([v for v in (g, t["elev"]) if v is not None and not math.isnan(v)]) + t["agl"]


class Store:
    """Per-tower line-of-sight results on every target set: dist (km), bearing, visibility bit per smoke height."""

    def __init__(self, dem, targets, r_max_m):
        self.dem, self.targets, self.r_max_m, self.res = dem, targets, r_max_m, {}

    def add(self, key, t):
        t["z_obs"] = z_obs_of(self.dem, t)
        if key in self.res:
            return
        ob = vs.Observer(self.dem, t["lat"], t["lon"], t["z_obs"], r_max=self.r_max_m)
        out = {}
        for name, (la, lo, z) in self.targets.items():
            d, az, vis = ob.see(la, lo, z, HEIGHTS)
            bits = np.zeros(d.shape, np.uint8)
            for i in range(len(HEIGHTS)):
                bits |= (vis[i].astype(np.uint8) << i)
            out[name] = ((d / 1000.0).astype(np.float32), az.astype(np.float32), bits)
        self.res[key] = out

    def seen(self, key, fov, tset, R_km, hi):
        d, az, bits = self.res[key][tset]
        return (d <= R_km) & ((bits >> hi) & 1).astype(bool) & vs.in_fov(az, fov), az


class State:
    def __init__(self, n):
        self.cnt = np.zeros(n, np.int16)
        self.th1 = np.full(n, np.nan, np.float32)
        self.lo = np.zeros(n, np.float32)
        self.hi = np.zeros(n, np.float32)
        self.loc = np.zeros(n, bool)

    def copy(self):
        s = State(0)
        for k in ("cnt", "th1", "lo", "hi", "loc"):
            setattr(s, k, getattr(self, k).copy())
        return s

    def offset(self, az):
        return (az % 180.0 - self.th1 + 90.0) % 180.0 - 90.0

    def add(self, s, az):
        has = ~np.isnan(self.th1)
        other = s & has
        off = np.where(other, self.offset(az), 0.0)
        self.lo = np.where(other, np.minimum(self.lo, off), self.lo)
        self.hi = np.where(other, np.maximum(self.hi, off), self.hi)
        self.loc |= other & (self.hi - self.lo >= MIN_CROSS)
        first = s & ~has
        self.th1[first] = (az % 180.0)[first]
        self.cnt += s.astype(np.int16)

    def gain_loc(self, s, az):
        has = ~np.isnan(self.th1)
        off = self.offset(az)
        return (~self.loc) & s & has & (np.maximum(self.hi, off) - np.minimum(self.lo, off) >= MIN_CROSS)


def state_of(store, towers, tset, R, hi, n):
    st = State(n)
    for t in towers:
        s, az = store.seen(t["key"], t["fov"], tset, R, hi)
        st.add(s, az)
    return st


def pct(x):
    return round(100.0 * float(np.mean(x)), 1) if len(x) else float("nan")


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tab_out", required=True)
    ap.add_argument("--range_km", type=float, default=None, help="default: calibrated on the filmed fires")
    ap.add_argument("--smoke_h", type=int, default=100, help="planning plume height above the ignition point, m")
    ap.add_argument("--k_max", type=int, default=70)
    ap.add_argument("--k_exact", type=int, default=20)
    ap.add_argument("--n_random", type=int, default=500)
    ap.add_argument("--validate_only", action="store_true")
    a = ap.parse_args()
    geo, src, out = Path(a.geo_dir), Path(a.sources), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()

    dem = vs.DEM(src / "terrain_tiles", DEM_ZOOM, DEM_BBOX)
    print(f"DEM {dem.z.shape}, cell {dem.dlat * 111195:.0f} m, {dem.n_despiked} spike cells replaced, {time.time() - t0:.0f}s")
    rings = vs.county_polygons(src / "census_counties" / "extracted" / "cb_2023_us_county_500k.kml", SD_GEOID)
    nets, val_sites = build_networks(geo, src)

    # ---------------- validation: WFIGS origins of the fires our cameras filmed (Step 5b matches)
    pairs = []
    for m in read_csv(geo / "val_gt_rect_matches.csv"):
        if m["matched"] != "1":
            continue
        for s in m["sites"].split(";"):
            if s in val_sites:
                pairs.append(dict(fire_id=m["fire_id"], inc_name=m["inc_name"], site=s, lat=float(m["inc_lat"]),
                                  lon=float(m["inc_lon"]), assumed=int(val_sites[s]["assumed"])))
    # a 1 km disc around each point (centre + 8 points at 0.5 km + 16 at 1 km) for the location uncertainty;
    # null = the same distance from the camera at 11 other bearings (every 30 deg)
    disc = np.array([(0.0, 0.0)] + [(r_ * math.sin(math.radians(q)), r_ * math.cos(math.radians(q)))
                                    for r_, n_ in ((500.0, 8), (1000.0, 16)) for q in np.arange(n_) * 360.0 / n_])
    null_off = np.arange(30.0, 331.0, 30.0)
    for s in sorted({p["site"] for p in pairs}):
        t = val_sites[s]
        t["z_obs"] = z_obs_of(dem, t)
        ob = vs.Observer(dem, t["lat"], t["lon"], t["z_obs"])
        coslat = math.cos(math.radians(t["lat"]))
        for p in (p for p in pairs if p["site"] == s):
            e, n = vs.local_xy(t["lat"], t["lon"], p["lat"], p["lon"])
            d, b = float(np.hypot(e, n)), math.degrees(math.atan2(e, n))
            cb = np.radians(np.concatenate([[b], b + null_off]))
            clat = t["lat"] + np.degrees(d * np.cos(cb) / vs.R_EARTH)
            clon = t["lon"] + np.degrees(d * np.sin(cb) / (vs.R_EARTH * coslat))
            plat = clat[:, None] + np.degrees(disc[None, :, 1] / vs.R_EARTH)
            plon = clon[:, None] + np.degrees(disc[None, :, 0] / (vs.R_EARTH * np.cos(np.radians(clat))[:, None]))
            _, az, vis = ob.see(plat.ravel(), plon.ravel(), dem.sample(plat.ravel(), plon.ravel()), HEIGHTS)
            vis = vis.reshape(len(HEIGHTS), cb.size, disc.shape[0])
            p.update(dist_km=round(d / 1000.0, 2), in_fov=int(vs.in_fov(az[:1], t["fov"])[0]), z_obs=round(t["z_obs"], 1))
            for i, h_ in enumerate(HEIGHTS):
                p[f"vis_h{h_}"] = int(vis[i, 0, 0])
                p[f"null_h{h_}"] = round(float(vis[i, 1:, 0].mean()), 3)
                p[f"disc_h{h_}"] = int(vis[i, 0].any())
                p[f"nulldisc_h{h_}"] = round(float(vis[i, 1:].any(axis=1).mean()), 3)
    write_csv(out / "validation_pairs.csv", pairs)
    dist = np.array([p["dist_km"] for p in pairs])
    fires = sorted({p["fire_id"] for p in pairs})
    by_fire = {f: [p for p in pairs if p["fire_id"] == f] for f in fires}

    def rate(col, ps):
        return float(np.mean([p[col] for p in ps]))

    vsum = []
    for h_ in HEIGHTS:
        row = dict(h_m=h_, n_pairs=len(pairs), n_fires=len(fires))
        for kind, a_, b_ in (("point", "vis", "null"), ("disc1km", "disc", "nulldisc")):
            boots = []  # cluster bootstrap over fires of (filmed - null)
            for _ in range(2000):
                ps = sum((by_fire[f] for f in rng.choice(fires, len(fires))), [])
                boots.append(rate(f"{a_}_h{h_}", ps) - rate(f"{b_}_h{h_}", ps))
            row[f"filmed_{kind}"] = round(rate(f"{a_}_h{h_}", pairs), 3)
            row[f"null_{kind}"] = round(rate(f"{b_}_h{h_}", pairs), 3)
            row[f"diff_{kind}_lo"], row[f"diff_{kind}_hi"] = (round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5]))
        vsum.append(row)
    write_csv(out / "validation_summary.csv", vsum)
    R_cal = 5.0 * math.ceil(np.percentile(dist, 95) / 5.0)
    R = a.range_km or R_cal
    h = a.smoke_h
    if h not in HEIGHTS:
        raise SystemExit(f"--smoke_h must be one of {HEIGHTS}")
    hi = HEIGHTS.index(h)
    print(f"validation: {len(pairs)} camera-fire pairs, {len(fires)} fires; distance km median "
          f"{np.median(dist):.1f}, p95 {np.percentile(dist, 95):.1f}, max {dist.max():.1f}; in FOV "
          f"{np.mean([p['in_fov'] for p in pairs]):.2f}")
    for v in vsum:
        print(f"  h {v['h_m']:>4} m: point {v['filmed_point']:.2f} vs null {v['null_point']:.2f} "
              f"[diff {v['diff_point_lo']:+.2f}, {v['diff_point_hi']:+.2f}];  1 km disc {v['filmed_disc1km']:.2f} vs "
              f"{v['null_disc1km']:.2f} [{v['diff_disc1km_lo']:+.2f}, {v['diff_disc1km_hi']:+.2f}]")
    print(f"=> R = {R:g} km (calibrated {R_cal:g}), planning smoke height h = {h} m")
    if a.validate_only:
        return

    # ---------------- study area, demand, candidates
    inc = load_incidents(src, rings)
    gla, glo, ginfo = land_grid(dem, rings)
    targets = {"inc": (np.array([r["lat"] for r in inc]), np.array([r["lon"] for r in inc]), None),
               "grid": (gla, glo, None)}
    targets = {k: (la, lo, dem.sample(la, lo)) for k, (la, lo, _) in targets.items()}
    n_inc, n_grid = len(inc), gla.size
    years = np.array([r["year"] for r in inc])
    print(f"county land grid {n_grid} cells of {GRID_M:.0f} m ({n_grid * GRID_M ** 2 / 1e6:.0f} km2); "
          f"{n_inc} WFIGS wildfire ignitions 2016-21 "
          f"({', '.join(f'{y}: {int((years == y).sum())}' for y in sorted(set(years)))})")

    def near_region(t):
        if not dem.inside(t["lat"], t["lon"]):
            return False
        return float(hav_km(t["lat"], t["lon"], gla[::7], glo[::7]).min()) <= REGION_KM

    for k in nets:
        nets[k] = merge_towers([t for t in nets[k] if near_region(t)])
    # every tower is identified by its rounded position, so N1/N2/N3 share computations
    def key_of(t):
        return f"{t['lat']:.4f},{t['lon']:.4f},{t['agl']:.0f}"

    store = Store(dem, targets, 60000.0)
    n1_keys = set()
    for name, ts in nets.items():
        for t in ts:
            t["key"] = key_of(t)
            store.add(t["key"], t)
            if name == "N1":
                n1_keys.add(t["key"])
    print(f"towers in region: N1 {len(nets['N1'])}, N2 {len(nets['N2'])}, N3 {len(nets['N3'])} ({time.time() - t0:.0f}s)")
    tower_rows = []
    for name, ts in nets.items():
        for t in ts:
            tower_rows.append(dict(network=name, key=t["key"], name=t["name"], src=t["src"], lat=round(t["lat"], 5),
                                   lon=round(t["lon"], 5), z_obs=round(t["z_obs"], 1), agl=t["agl"],
                                   fov=";".join(f"{c:g}/{w:g}" for c, w in t["fov"]), members=";".join(t["members"])))
    write_csv(out / "towers.csv", tower_rows)

    # candidates: summits + real towers not in N1 (360 deg, their own mast height or 10 m)
    n1_pos = np.array([[t["lat"], t["lon"]] for t in nets["N1"]])
    cands = []
    sla, slo, sz = summits(dem, rings)
    for la, lo, z in zip(sla, slo, sz):
        if hav_km(la, lo, n1_pos[:, 0], n1_pos[:, 1]).min() > 1.0:
            cands.append(tower(f"summit:{la:.4f},{lo:.4f}", f"summit {z:.0f} m", la, lo, [(0.0, 360.0)], [], None, "summit"))
    real = {}
    for t in nets["N2"] + nets["N3"]:
        if t["key"] not in n1_keys and hav_km(t["lat"], t["lon"], n1_pos[:, 0], n1_pos[:, 1]).min() > MERGE_KM:
            real.setdefault(t["key"], t)
    for t in real.values():
        cands.append(dict(t, fov=[(0.0, 360.0)], id=t["key"], src="tower:" + t["src"]))
    for c in cands:
        c["key"] = key_of(c) + ":360"
        store.add(c["key"], c)
    print(f"candidates: {len(sla)} summits in county, {sum(c['src'] == 'summit' for c in cands)} kept (>1 km from N1), "
          f"{len(real)} real towers ({time.time() - t0:.0f}s)")
    write_csv(out / "candidates.csv", [dict(key=c["key"], src=c["src"], name=c["name"], lat=round(c["lat"], 5),
                                            lon=round(c["lon"], 5), z_obs=round(c["z_obs"], 1)) for c in cands])

    # ---------------- network coverage + sensitivity
    def net_cov(towers, R_, hi_):
        si = state_of(store, towers, "inc", R_, hi_, n_inc)
        sg = state_of(store, towers, "grid", R_, hi_, n_grid)
        return si, sg

    cov_rows, sens_rows, grids = [], [], {}
    labels = {"N1": "HPWREN in PyroNear2025 (2016-21)", "N2": "HPWREN (2026)", "N3": "HPWREN + ALERTCalifornia/Wildfire (2026)"}
    for name in ("N1", "N2", "N3"):
        si, sg = net_cov(nets[name], R, hi)
        grids[name] = (sg.cnt, sg.loc)
        cov_rows.append(dict(network=name, label=labels[name], towers=len(nets[name]),
                             added_vs_N1=sum(t["key"] not in n1_keys for t in nets[name]),
                             added_in_county=int(sum(t["key"] not in n1_keys and bool(vs.inside_rings(rings, np.array([t["lon"]]), np.array([t["lat"]]))[0]) for t in nets[name])),
                             inc_seen=pct(si.cnt >= 1), inc_locatable=pct(si.loc), inc_seen_by_3plus=pct(si.cnt >= 3),
                             area_seen=pct(sg.cnt >= 1), area_locatable=pct(sg.loc), median_towers_seeing_inc=float(np.median(si.cnt))))
        for R_ in (20.0, 30.0, 40.0, 50.0, 60.0):
            for h_ in HEIGHTS:
                si2 = state_of(store, nets[name], "inc", R_, HEIGHTS.index(h_), n_inc)
                sens_rows.append(dict(network=name, range_km=R_, smoke_h_m=h_, inc_seen=pct(si2.cnt >= 1),
                                      inc_locatable=pct(si2.loc)))
    write_csv(out / "coverage_networks.csv", cov_rows)
    write_csv(out / "coverage_sensitivity.csv", sens_rows)
    for r in cov_rows:
        print(f"  {r['network']} {r['towers']:>3} towers: ignitions seen {r['inc_seen']}%, locatable {r['inc_locatable']}%;"
              f" land seen {r['area_seen']}%, locatable {r['area_locatable']}%")

    # ---------------- placement
    cs = {c["key"]: c for c in cands}
    cand_keys = list(cs)
    S_inc = {k: store.seen(k, cs[k]["fov"], "inc", R, hi) for k in cand_keys}
    S_grid = {k: store.seen(k, cs[k]["fov"], "grid", R, hi) for k in cand_keys}
    base_i, base_g = net_cov(nets["N1"], R, hi)

    def greedy(objective, mask_inc=None, k_max=a.k_max):
        si, sg = base_i.copy(), base_g.copy()
        m = np.ones(n_inc, bool) if mask_inc is None else mask_inc
        chosen, curve = [], []
        for k in range(1, k_max + 1):
            best, bscore = None, -1.0
            for ck in cand_keys:
                if ck in chosen:
                    continue
                s, az = S_inc[ck]
                if objective == "seen":
                    g = np.count_nonzero(s & (si.cnt == 0) & m)
                    tie = np.count_nonzero(S_grid[ck][0] & (sg.cnt == 0))
                else:
                    g = np.count_nonzero(si.gain_loc(s, az) & m)
                    tie = np.count_nonzero(sg.gain_loc(*S_grid[ck]))
                score = g + tie / (n_grid + 1.0)
                if score > bscore:
                    best, bscore = ck, score
            chosen.append(best)
            si.add(*S_inc[best])
            sg.add(*S_grid[best])
            curve.append((k, si.copy(), sg.copy()))
        return chosen, curve

    def score(keys, mask=None):
        si = base_i.copy()
        for ck in keys:
            si.add(*S_inc[ck])
        m = np.ones(n_inc, bool) if mask is None else mask
        return pct((si.cnt >= 1)[m]), pct(si.loc[m])

    curves, site_rows = [], []
    k0_i, k0_g = base_i, base_g
    curves.append(dict(method="N1 (k=0)", k=0, inc_seen=pct(k0_i.cnt >= 1), inc_locatable=pct(k0_i.loc),
                       area_seen=pct(k0_g.cnt >= 1), area_locatable=pct(k0_g.loc)))
    for obj in ("seen", "locatable"):
        chosen, curve = greedy(obj)
        for (k, si, sg), ck in zip(curve, chosen):
            curves.append(dict(method=f"greedy_{obj}", k=k, inc_seen=pct(si.cnt >= 1), inc_locatable=pct(si.loc),
                               area_seen=pct(sg.cnt >= 1), area_locatable=pct(sg.loc)))
            c = cs[ck]
            site_rows.append(dict(method=f"greedy_{obj}", rank=k, key=ck, src=c["src"], name=c["name"],
                                  lat=round(c["lat"], 5), lon=round(c["lon"], 5), z_obs=round(c["z_obs"], 1)))
        if obj == "seen":
            grids["N1+greedy5"] = (curve[4][2].cnt, curve[4][2].loc)
            grids["N1+greedy10"] = (curve[9][2].cnt, curve[9][2].loc)
            greedy_seen = chosen
        else:
            grids["N1+greedyloc10"] = (curve[9][2].cnt, curve[9][2].loc)
    print(f"greedy done ({time.time() - t0:.0f}s)")

    # exact maximal covering (seen) with HiGHS
    unc = np.nonzero(base_i.cnt == 0)[0]
    A = csr_matrix(np.array([S_inc[ck][0][unc] for ck in cand_keys], dtype=float).T)  # rows: uncovered ignitions
    nc, nu = len(cand_keys), unc.size
    for k in range(1, a.k_exact + 1):
        c_obj = np.concatenate([np.zeros(nc), -np.ones(nu)])
        cons = [LinearConstraint(hstack([-A, identity(nu)]).tocsr(), -np.inf, 0.0),
                LinearConstraint(np.concatenate([np.ones(nc), np.zeros(nu)])[None, :], k, k)]
        integ = np.concatenate([np.ones(nc), np.zeros(nu)])
        r = milp(c_obj, constraints=cons, integrality=integ, bounds=Bounds(0, 1), options=dict(time_limit=120))
        x = np.nonzero(r.x[:nc] > 0.5)[0] if r.x is not None else []
        keys = [cand_keys[j] for j in x]
        s_, l_ = score(keys)
        curves.append(dict(method="milp_seen", k=k, inc_seen=s_, inc_locatable=l_, area_seen="", area_locatable="",
                           status=r.status, mip_gap=getattr(r, "mip_gap", "")))
        for j, ck in enumerate(keys):
            c = cs[ck]
            site_rows.append(dict(method=f"milp_seen_k{k}", rank=j + 1, key=ck, src=c["src"], name=c["name"],
                                  lat=round(c["lat"], 5), lon=round(c["lon"], 5), z_obs=round(c["z_obs"], 1)))
    print(f"MILP done ({time.time() - t0:.0f}s)")

    # random sets
    for k in range(1, a.k_max + 1):
        vals = np.array([score([cand_keys[j] for j in rng.choice(len(cand_keys), k, replace=False)]) for _ in range(a.n_random)])
        curves.append(dict(method="random_mean", k=k, inc_seen=round(float(vals[:, 0].mean()), 1),
                           inc_locatable=round(float(vals[:, 1].mean()), 1), area_seen="", area_locatable=""))
        curves.append(dict(method="random_p95", k=k, inc_seen=round(float(np.percentile(vals[:, 0], 95)), 1),
                           inc_locatable=round(float(np.percentile(vals[:, 1], 95)), 1), area_seen="", area_locatable=""))
    write_csv(out / "placement_curves.csv", curves,
              ["method", "k", "inc_seen", "inc_locatable", "area_seen", "area_locatable", "status", "mip_gap"])
    write_csv(out / "placement_sites.csv", site_rows)

    # temporal hold-out
    fit, test = years <= 2018, years >= 2019
    hold = []
    for obj in ("seen", "locatable"):
        ch_fit, _ = greedy(obj, fit, 10)
        ch_test, _ = greedy(obj, test, 10)
        col = "inc_seen" if obj == "seen" else "inc_locatable"
        for k in range(0, 11):
            sf = score(ch_fit[:k], test)
            st_ = score(ch_test[:k], test)
            rv = np.array([score([cand_keys[j] for j in rng.choice(len(cand_keys), k, replace=False)], test)
                           for _ in range(200)]) if k else np.array([score([], test)])
            idx = 0 if obj == "seen" else 1
            hold.append(dict(objective=obj, k=k, chosen_2016_18=sf[idx], chosen_2019_21_oracle=st_[idx],
                             random_mean=round(float(rv[:, idx].mean()), 1), metric=col))
    write_csv(out / "holdout_curves.csv", hold)
    print(f"hold-out done ({time.time() - t0:.0f}s)")

    # ---------------- incidents table + grids for the figure
    st1, _ = net_cov(nets["N1"], R, hi)
    st3, _ = net_cov(nets["N3"], R, hi)
    for j, r in enumerate(inc):
        r.update(n_towers_N1=int(st1.cnt[j]), locatable_N1=int(st1.loc[j]), n_towers_N3=int(st3.cnt[j]),
                 locatable_N3=int(st3.loc[j]))
    write_csv(out / "incidents.csv", inc)
    np.savez_compressed(out / "grids.npz", lat=ginfo["lat"], lon=ginfo["lon"], mask=ginfo["mask"],
                        **{f"cnt_{k}": v[0] for k, v in grids.items()}, **{f"loc_{k}": v[1] for k, v in grids.items()},
                        R_km=R, smoke_h=h)
    json.dump(dict(range_km=R, smoke_h_m=h, range_calibrated=R_cal,
                   n_incidents=n_inc, n_grid=n_grid, grid_m=GRID_M, dem_zoom=DEM_ZOOM,
                   min_cross_deg=MIN_CROSS, merge_km=MERGE_KM, region_km=REGION_KM, default_agl_m=DEFAULT_AGL,
                   n_candidates=len(cands), n_summits=int(sum(c["src"] == "summit" for c in cands)),
                   greedy_seen_first10=greedy_seen[:10]),
              open(out / "coverage_params.json", "w"), indent=1)

    # ---------------- summary + paper table
    def row_of(method, k):
        return next(r for r in curves if r["method"] == method and r["k"] == k)

    tab = []
    for r in cov_rows:
        tab.append({"Network": r["label"], "Towers": r["towers"], "Ignitions seen, %": r["inc_seen"],
                    "Ignitions locatable, %": r["inc_locatable"], "Land seen, %": r["area_seen"],
                    "Land locatable, %": r["area_locatable"]})
    for k in (5, 10):
        g = row_of("greedy_seen", k)
        tab.append({"Network": f"N1 + {k} towers placed by greedy covering", "Towers": len(nets["N1"]) + k,
                    "Ignitions seen, %": g["inc_seen"], "Ignitions locatable, %": g["inc_locatable"],
                    "Land seen, %": g["area_seen"], "Land locatable, %": g["area_locatable"]})
    gl = row_of("greedy_locatable", 10)
    tab.append({"Network": "N1 + 10 towers placed for triangulation", "Towers": len(nets["N1"]) + 10,
                "Ignitions seen, %": gl["inc_seen"], "Ignitions locatable, %": gl["inc_locatable"],
                "Land seen, %": gl["area_seen"], "Land locatable, %": gl["area_locatable"]})
    tab_out = Path(a.tab_out)
    write_csv(tab_out / "tab_coverage.csv", tab)
    hdr = list(tab[0].keys())
    md = [f"Table 7. Camera coverage of San Diego County ({n_grid * GRID_M ** 2 / 1e6:.0f} km² of land) and of its "
          f"{n_inc} WFIGS wildfire ignitions 2016–2021. Seen = within {R:g} km, inside a camera's field of view and a point "
          f"{h} m above the ground in line of sight (64 m terrain, Earth curvature and refraction); locatable = seen by ≥ 2 "
          f"towers whose lines of sight cross at 10–170°. The range is the 95th percentile (rounded up to 5 km) of the "
          f"camera–origin distances of the fires the benchmark cameras filmed; the plume height is a planning choice "
          f"(other heights in the coverage figure, panel d).", "",
          "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] + ["---:"] * (len(hdr) - 1)) + "|"]
    md += ["| " + " | ".join(str(r[c]) for c in hdr) + " |" for r in tab]
    (tab_out / "tab_coverage.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    hd = {(r["objective"], r["k"]): r for r in hold}
    lines = ["# Step 5g: camera coverage and placement (San Diego County)", "",
             f"Run {datetime.now():%Y-%m-%d %H:%M}; {time.time() - t0:.0f} s. Parameters: `coverage_params.json`.", "",
             "## Calibration on the filmed fires", "",
             f"{len(pairs)} camera–fire pairs ({len({p['fire_id'] for p in pairs})} WFIGS-matched fires, Step 5b). "
             f"Camera–origin distance: median {np.median(dist):.1f} km, 95th pct {np.percentile(dist, 95):.1f}, "
             f"max {dist.max():.1f} → **R = {R:g} km**. Origin inside a camera's field of view: "
             f"{np.mean([p['in_fov'] for p in pairs]):.2f}.", "",
             "Share of camera–fire pairs in line of sight (point = the reported origin; 1 km disc = any point within 1 km); "
             "null = the same distance from the same camera at 11 other bearings; [95% CI of filmed − null, cluster "
             "bootstrap over fires].", "",
             "| plume height h, m | filmed: point | null: point | diff CI | filmed: 1 km disc | null: 1 km disc | diff CI |",
             "|---:|---:|---:|---|---:|---:|---|"]
    lines += [f"| {v['h_m']} | {v['filmed_point']:.2f} | {v['null_point']:.2f} | [{v['diff_point_lo']:+.2f}, "
              f"{v['diff_point_hi']:+.2f}] | {v['filmed_disc1km']:.2f} | {v['null_disc1km']:.2f} | "
              f"[{v['diff_disc1km_lo']:+.2f}, {v['diff_disc1km_hi']:+.2f}] |" for v in vsum]
    lines += ["", f"→ Planning plume height **h = {h} m** (the ignition point itself is rarely in sight of the cameras "
              "that filmed the fire; they see the plume once it clears the terrain).", "",
              "## Networks", "", "| network | towers | added vs N1 | ignitions seen % | locatable % | seen by ≥3 % | "
              "land seen % | land locatable % |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['network']} {r['label']} | {r['towers']} | {r['added_vs_N1']} ({r['added_in_county']} in county) | "
              f"{r['inc_seen']} | {r['inc_locatable']} | {r['inc_seen_by_3plus']} | {r['area_seen']} | {r['area_locatable']} |"
              for r in cov_rows]
    lines += ["", "## Placement (added to N1)", "", "| k | greedy seen: seen % / locatable % | MILP seen: seen % | "
              "greedy locatable: seen % / locatable % | random mean: seen % / locatable % |", "|---:|---|---|---|---|"]
    for k in [k for k in list(range(1, 11)) + [15, 20, 27, 30, 40, 50, 60, 69, 70] if k <= a.k_max]:
        gs, gl_ = row_of("greedy_seen", k), row_of("greedy_locatable", k)
        ms = next((r for r in curves if r["method"] == "milp_seen" and r["k"] == k), None)
        rm = row_of("random_mean", k)
        lines.append(f"| {k} | {gs['inc_seen']} / {gs['inc_locatable']} | {ms['inc_seen'] if ms else ''} | "
                     f"{gl_['inc_seen']} / {gl_['inc_locatable']} | {rm['inc_seen']} / {rm['inc_locatable']} |")
    lines += ["", "## Temporal hold-out (choose on 2016–2018 ignitions, score on 2019–2021)", "",
              "| objective | k | chosen on 2016–18 | chosen on 2019–21 (oracle) | random mean |", "|---|---:|---:|---:|---:|"]
    for (obj, k), r in hd.items():
        if k in (0, 1, 3, 5, 10):
            lines.append(f"| {obj} | {k} | {r['chosen_2016_18']} | {r['chosen_2019_21_oracle']} | {r['random_mean']} |")
    lines += ["", "## Sensitivity (ignitions seen % / locatable %)", "", "| network | h, m | " +
              " | ".join(f"R {R_:g} km" for R_ in (20, 30, 40, 50, 60)) + " |", "|---|---:|" + "---|" * 5]
    for name in ("N1", "N2", "N3"):
        for h_ in HEIGHTS:
            cells = [next(r for r in sens_rows if r["network"] == name and r["range_km"] == R_ and r["smoke_h_m"] == h_)
                     for R_ in (20.0, 30.0, 40.0, 50.0, 60.0)]
            lines.append(f"| {name} | {h_} | " + " | ".join(f"{c['inc_seen']} / {c['inc_locatable']}" for c in cells) + " |")
    (out / "coverage_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out / "coverage_summary.md", f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
