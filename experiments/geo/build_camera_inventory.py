"""Step 5a: inventory of camera sites in PyroNear2025 (images + videos) and their coordinates.

Reads only file NAMES (image folders, the video zip's central directory) plus the downloaded camera metadata:
  - HPWREN  sites.js (site lat/long/elev + per-camera declared azimuth, horizontal view)   -> Datasets/geo_sources/hpwren/
  - Cal OES camera layer (ALERTCalifornia + ALERTWildfire points, live View_Degrees)        -> Datasets/geo_sources/caloes_webcams/
  - optional manual tables in experiments/geo/: camera_aliases.csv (our name -> metadata id), manual_sites.csv (lat/lon we
    looked up by hand, e.g. Pyronear stations).

Outputs (in --out):
  image_index.csv  one row per Pyro25 image: split, source, site, camera, azimuth from the name, timestamp, n_boxes
  video_index.csv  one row per video sequence: split, source, site, camera, azimuth, event date/name, n_frames
  sites.csv        one row per (source, site): counts by split, azimuths seen, lat/lon/elev + where they came from
  unparsed.txt     names no rule understood (should only be random/synthetic)

Usage: python -I build_camera_inventory.py --images <Pyro25 dir> --video_zip <zip> --geo_sources <dir> --out <dir>
"""
import argparse
import csv
import difflib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
TS_RE = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})[tT_](\d{2})[-_](\d{2})[-_](\d{2})")
DIR_AZ = {"n": 0, "e": 90, "s": 180, "w": 270}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def ts_of(name: str) -> str:
    m = TS_RE.search(name)
    return "{}-{}-{}T{}:{}:{}".format(*m.groups()) if m else ""


def az_from_signed(txt: str):
    """AWF pan angle '-0180' / '00080'; 01000 is a placeholder (no angle)."""
    v = int(txt)
    return (v % 360) if abs(v) <= 360 else None


# ---------------------------------------------------------------- metadata sources
def load_hpwren(path: Path):
    txt = path.read_text(encoding="utf-8")
    sites = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])  # parsed as JSON data, never executed
    cams = {}
    for sid, s in sites.items():
        for cid, c in s.get("cams", {}).items():
            cams[cid] = dict(site=sid, lat=s["lat"], lon=s["long"], elev=s.get("elev"),
                             az=c.get("azimuth"), hfov=c.get("horizontalView"), imager=c.get("imager"),
                             yaw=c.get("yaw"), name=c.get("name") or s.get("name"))
    compact = {}
    for cid in cams:
        compact.setdefault(norm(cid), cid)
        if cid.endswith("-c"):
            compact.setdefault(norm(cid[:-2]), cid)  # 'lp-s-mobo' (no imager letter) -> colour camera
    return sites, cams, compact


def load_camera_layers(geo: Path):
    """ALERTCalifornia / ALERTWildfire camera points from the Cal OES layer and the AlertWest Oregon layer,
    keyed by the normalised camera id ('Axis-McPeak' -> 'mcpeak', 'antelopemtn' -> 'antelopemtn')."""
    by_key = defaultdict(list)
    fc = json.loads((geo / "caloes_webcams" / "camera_locations.geojson").read_text(encoding="utf-8"))
    for f in fc["features"]:
        p = f["properties"]
        if p.get("Source") not in ("Alert Wildfire", "Alert California") or not f.get("geometry"):
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        rec = dict(id=(p.get("Camera_ID") or "").strip(), loc=p.get("Location") or "", state=p.get("State") or "",
                   src=f"Cal OES layer, {p['Source']}", lat=lat, lon=lon, elev_ft=p.get("Elevation_Ft"))
        by_key[norm(re.sub(r"^axis-", "", rec["id"].lower()))].append(rec)
    oregon = geo / "alertwest_oregon" / "cameras.geojson"
    if oregon.exists():
        for f in json.loads(oregon.read_text(encoding="utf-8"))["features"]:
            p = f["properties"]
            m = re.search(r"name=Axis-([A-Za-z0-9]+)", p.get("cam_img") or "")
            cid = m.group(1) if m else (p.get("cam_name") or "")
            rec = dict(id=f"Axis-{cid}", loc=(p.get("cam_name") or "").replace("_", " "), state=p.get("st") or "",
                       src="AlertWest Oregon layer", lat=p["lat"], lon=p["lon"], elev_ft=None)
            by_key[norm(cid)].append(rec)
    return by_key


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if not (r.get(next(iter(r))) or "").startswith("#")]


# ---------------------------------------------------------------- name parsers
HP_IMG = re.compile(r"^hpwren_figlib_(?:FIRE)?(?P<cam>[a-z0-9]+)X\d+_")
HP_FALLBACK = re.compile(r"^(?P<site>[a-z0-9]+?)(?P<dir>[nesw]|tcs\d+)(?P<kind>mobo|iqeye)(?P<im>[cm]?)$")
AWF_IMG = re.compile(r"^awf_nvseismolab_(?P<cam>[a-z0-9]+)X(?P<az>-?\d+)_", re.I)
AWF_AXIS_IMG = re.compile(r"^AWF_axis-(?P<cam>[a-z0-9-]+?)_\d{4}_", re.I)
# 2024 names: pyronear_<partner sdis-07|sdis_07|force-06>_<station>-<azimuth>_<ts>
PYRO_IMG = re.compile(r"^pyronear_(?P<partner>[a-z]+[-_]\d+)_(?P<station>[a-z-]+?)-(?P<az>\d+)_", re.I)
# 2023 names: pyronear_<station>[_<sub>]_<camera index>_<YYYY_...>  (no azimuth); pyronear_adf_<id>_<ts>
PYRO_IDX_IMG = re.compile(r"^pyronear_(?P<station>[a-z]+(?:_[a-z]+)*?)(?:_(?P<sub>\d))?_(?P<n>\d+)_\d{4}_", re.I)
CL_GUPO_IMG = re.compile(r"^chile_gupo-(?P<az>\d+)_(?P<seq>\d+)_")
# chile_ptz_<cam>-<preset>_<seq>[_fp|_smoke_fp]_<pose 0/90/180/270>_<ts>; whether <pose> is a true azimuth is unknown
CL_PTZ_IMG = re.compile(r"^chile_ptz_(?P<cam>[a-z]+\d*)[-_](?P<preset>\d+)_(?P<a>\d+)_(?:(?:smoke_)?fp_)?(?P<b>\d+)_")
ADF_IMG = re.compile(r"^ADF_(?P<id>\d+)_")

HP_VID = re.compile(r"^(?P<date>\d{8})_(?P<event>.+?)[_-](?P<cam>[a-z0-9]+-(?:[nesw]|tcs\d+)-(?:mobo|iqeye)(?:-[cm])?)$")
AWF_AXIS_VID = re.compile(r"^AWF_axis-(?P<cam>.+)$", re.I)
AWF_VID = re.compile(r"^awf_nvseismolab_(?P<cam>[a-z0-9]+)X(?P<az>-?\d+)$", re.I)
PYRO_ADF_VID = re.compile(r"^(?:pyronear_adf|ADF)_(?P<id>\d+)$", re.I)
PYRO_SEQ_VID = re.compile(r"^pyronear_(?P<station>[a-z_]+?)(?:_(?P<sub>\d))?_(?P<n>\d+)$", re.I)
PYRO_AZ_VID = re.compile(r"^(?P<station>[a-z-]+?)-(?P<az>\d+)$")
CL_GUPO_VID = re.compile(r"^gupo-(?P<az>\d+)$")
CL_PTZ_VID = re.compile(r"^ptz_(?P<cam>[a-z]+\d*)-(?P<preset>\d+)$")


def hpwren_cam(token: str, hp_compact, hp_cams):
    """token: compact 'lpsmoboc' or hyphenated 'lp-s-mobo-c' -> (site, camera_id, declared azimuth)."""
    key = norm(token)
    if key in hp_compact:
        cid = hp_compact[key]
        return hp_cams[cid]["site"], cid, hp_cams[cid]["az"]
    if "-" in token:
        parts = token.split("-")
        site, d = parts[0], parts[1]
    else:
        m = HP_FALLBACK.match(key)
        if not m:
            return None, token, None
        site, d = m["site"], m["dir"]
    if d.startswith("tcs"):  # smer-tcs9-mobo-c: site key in sites.js is 'smertcs9'
        site = site + d
    return site, token, DIR_AZ.get(d)


def parse_image(stem: str, hp_compact, hp_cams):
    r = dict(source="", partner="", site="", camera="", az_name="")
    if m := HP_IMG.match(stem):
        site, cam, az = hpwren_cam(m["cam"], hp_compact, hp_cams)
        r.update(source="hpwren", site=site or "", camera=cam, az_name=az)
    elif m := AWF_IMG.match(stem):
        r.update(source="awf", site=m["cam"].lower(), camera=m["cam"].lower(), az_name=az_from_signed(m["az"]))
    elif m := AWF_AXIS_IMG.match(stem):
        r.update(source="awf", site=m["cam"].lower(), camera=m["cam"].lower())
    elif m := PYRO_IMG.match(stem):
        st = m["station"].lower()
        r.update(source="pyronear", partner=m["partner"].lower().replace("_", "-"), site=st, camera=f"{st}-{int(m['az'])}",
                 az_name=int(m["az"]))
    elif m := PYRO_IDX_IMG.match(stem):
        st = m["station"].lower().replace("_", "-")
        if st == "adf":
            r.update(source="adf", site=f"adf-{m['n']}", camera=f"adf-{m['n']}")
        else:
            st = st + (f"-{m['sub']}" if m["sub"] else "")
            r.update(source="pyronear", site=st, camera=f"{st}-cam{m['n']}")
    elif m := CL_GUPO_IMG.match(stem):
        r.update(source="chile", site="gupo", camera=f"gupo-{int(m['az'])}", az_name=int(m["az"]))
    elif m := CL_PTZ_IMG.match(stem):
        r.update(source="chile", site=m["cam"], camera=f"{m['cam']}-{int(m['preset']):02d}")  # meaning of the 2 numbers unknown
    elif m := ADF_IMG.match(stem):
        r.update(source="adf", site=f"adf-{m['id']}", camera=f"adf-{m['id']}")
    elif stem.startswith(("random_", "synthetic_")):
        r.update(source=stem.split("_")[0])
    return r


def parse_sequence(seq: str, hp_compact, hp_cams):
    r = dict(source="", partner="", site="", camera="", az_name="", event_date="", event_name="")
    if m := HP_VID.match(seq):
        site, cam, az = hpwren_cam(m["cam"], hp_compact, hp_cams)
        r.update(source="hpwren", site=site or "", camera=cam, az_name=az, event_date=m["date"], event_name=m["event"])
    elif m := AWF_AXIS_VID.match(seq):
        r.update(source="awf", site=m["cam"].lower(), camera=m["cam"].lower())
    elif m := AWF_VID.match(seq):
        r.update(source="awf", site=m["cam"].lower(), camera=m["cam"].lower(), az_name=az_from_signed(m["az"]))
    elif m := PYRO_ADF_VID.match(seq):
        r.update(source="adf", site=f"adf-{m['id']}", camera=f"adf-{m['id']}")
    elif m := CL_GUPO_VID.match(seq):
        r.update(source="chile", site="gupo", camera=f"gupo-{int(m['az'])}", az_name=int(m["az"]))
    elif m := CL_PTZ_VID.match(seq):
        r.update(source="chile", site=m["cam"], camera=f"{m['cam']}-{int(m['preset']):02d}")
    elif m := PYRO_SEQ_VID.match(seq):
        st = m["station"].lower() + (f"_{m['sub']}" if m["sub"] else "")
        r.update(source="pyronear", site=st.replace("_", "-"), camera=st.replace("_", "-"))
    elif m := PYRO_AZ_VID.match(seq):
        st = m["station"].lower()
        r.update(source="pyronear", site=st, camera=f"{st}-{int(m['az'])}", az_name=int(m["az"]))
    elif seq.lower() in ("random", "synthetic", "sythetic"):
        r.update(source=seq.lower().replace("sythetic", "synthetic"))
    return r


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="Pyro25 folder with images/{train,val,test} and labels/...")
    ap.add_argument("--video_zip", required=True)
    ap.add_argument("--geo_sources", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, geo = Path(a.out), Path(a.geo_sources)
    out.mkdir(parents=True, exist_ok=True)

    hp_sites, hp_cams, hp_compact = load_hpwren(geo / "hpwren" / "sites.js.txt")
    caloes = load_camera_layers(geo)
    aliases = {(r["source"], r["site"]): r for r in read_csv(out / "camera_aliases.csv")}
    manual = {(r["source"], r["site"]): r for r in read_csv(out / "manual_sites.csv")}
    unparsed = []

    # images
    img_rows = []
    root = Path(a.images)
    for split in SPLITS:
        for p in sorted((root / "images" / split).iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lab = root / "labels" / split / (p.stem + ".txt")
            n_boxes = sum(1 for ln in lab.read_text().splitlines() if ln.strip()) if lab.exists() else ""
            r = parse_image(p.stem, hp_compact, hp_cams)
            if not r["source"]:
                unparsed.append(f"image {split} {p.name}")
            img_rows.append(dict(split=split, file=p.name, **r, timestamp=ts_of(p.stem),
                                 has_label=int(lab.exists()), n_boxes=n_boxes))

    # videos (zip central directory only)
    frames, labels = Counter(), Counter()
    with zipfile.ZipFile(a.video_zip) as z:
        for n in z.namelist():
            q = n.split("/")
            if len(q) > 4 and q[1] == "data" and q[2] in SPLITS and q[3] and q[-1]:
                key = (q[2], q[3])
                if q[-1].lower().endswith(".jpg"):
                    frames[key] += 1
                elif q[-1].endswith(".txt") and "labels" in q:
                    labels[key] += 1
    vid_rows = []
    for (split, seq) in sorted(set(frames) | set(labels)):
        r = parse_sequence(seq, hp_compact, hp_cams)
        if not r["source"]:
            unparsed.append(f"video {split} {seq}")
        vid_rows.append(dict(split=split, sequence=seq, **r, n_frames=frames[(split, seq)], n_label_files=labels[(split, seq)]))

    # sites
    agg = defaultdict(lambda: dict(cams=set(), az=set(), partner=set(), **{f"img_{s}": 0 for s in SPLITS},
                                   **{f"seq_{s}": 0 for s in SPLITS}))
    for r in img_rows:
        if r["site"]:
            g = agg[(r["source"], r["site"])]
            g[f"img_{r['split']}"] += 1
            g["cams"].add(r["camera"]); g["partner"].add(r["partner"])
            if r["az_name"] != "" and r["az_name"] is not None:
                g["az"].add(int(r["az_name"]))
    for r in vid_rows:
        if r["site"]:
            g = agg[(r["source"], r["site"])]
            g[f"seq_{r['split']}"] += 1
            g["cams"].add(r["camera"]); g["partner"].add(r["partner"])
            if r["az_name"] != "" and r["az_name"] is not None:
                g["az"].add(int(r["az_name"]))

    site_rows = []
    for (src, site), g in sorted(agg.items()):
        row = dict(source=src, site=site, partner=";".join(sorted(x for x in g["partner"] if x)),
                   **{k: g[k] for k in g if k.startswith(("img_", "seq_"))},
                   n_cameras=len(g["cams"]), azimuths=";".join(str(x) for x in sorted(g["az"])),
                   lat="", lon="", elev_m="", hfov_deg="", coord_source="", meta_id="", meta_name="", note="")
        if src == "hpwren":
            if site in hp_sites:
                s = hp_sites[site]
                row.update(lat=s["lat"], lon=s["long"], elev_m=s.get("elev", ""), meta_id=site, meta_name=s.get("name", ""),
                           coord_source="HPWREN sites.js", hfov_deg=90)
            else:
                row["note"] = "site not in current HPWREN sites.js (retired/renamed?)"
        elif src == "awf":
            alias = aliases.get((src, site))
            key = alias["meta_id"] if alias else site
            cands = caloes.get(norm(re.sub(r"^axis-", "", key.lower())), [])
            if cands:
                lat = sum(c["lat"] for c in cands) / len(cands)
                lon = sum(c["lon"] for c in cands) / len(cands)
                spread = max(haversine_km(lat, lon, c["lat"], c["lon"]) for c in cands)
                el = [c["elev_ft"] for c in cands if c["elev_ft"]]
                notes = [f"spread {spread:.2f} km"] if spread > 0.05 else []
                if alias:
                    notes.append(f"alias ({alias['quality']}): {alias['reason']}")
                row.update(lat=round(lat, 6), lon=round(lon, 6), elev_m=round(el[0] * 0.3048) if el else "",
                           meta_id=cands[0]["id"], meta_name=cands[0]["loc"] + f" ({cands[0]['state']})",
                           coord_source=f"{cands[0]['src']} (n={len(cands)})", note="; ".join(notes))
            else:
                row["note"] = "no camera-layer match"
                close = difflib.get_close_matches(norm(site), list(caloes), n=3, cutoff=0.6)
                if close:
                    row["note"] += "; candidates: " + ", ".join(
                        f"{caloes[c][0]['id']} = {caloes[c][0]['loc']} ({caloes[c][0]['state']})" for c in close)
        mrow = manual.get((src, site))
        if mrow and not row["lat"]:
            row.update(lat=mrow["lat"], lon=mrow["lon"], elev_m=mrow.get("elev_m", ""), coord_source=mrow["coord_source"],
                       meta_name=mrow.get("name", ""), note=mrow.get("note", ""))
        site_rows.append(row)

    write_csv(out / "image_index.csv", img_rows)
    write_csv(out / "video_index.csv", vid_rows)
    write_csv(out / "sites.csv", site_rows)
    (out / "unparsed.txt").write_text("\n".join(unparsed), encoding="utf-8")

    # console summary
    print(f"images {len(img_rows)}, sequences {len(vid_rows)}, unparsed {len(unparsed)}")
    by = defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in site_rows:
        b = by[r["source"]]
        n_img = sum(r[f"img_{s}"] for s in SPLITS); n_seq = sum(r[f"seq_{s}"] for s in SPLITS)
        b[0] += 1; b[1] += bool(r["lat"]); b[2] += n_img; b[3] += n_img if r["lat"] else 0; b[4] += n_seq
    print("source   sites  with_coords  images  images_with_coords  sequences")
    for s, b in sorted(by.items()):
        print(f"{s:8s} {b[0]:5d} {b[1]:12d} {b[2]:7d} {b[3]:19d} {b[4]:10d}")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def write_csv(path: Path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
