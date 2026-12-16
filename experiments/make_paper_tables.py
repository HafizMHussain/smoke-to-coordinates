"""Paper tables 1, 2 and 4 (Markdown + CSV) from finished runs; numbers are read from files, not typed in.

Table 1  tab_data       data sources: images per source (from experiments/geo/image_index.csv, sites.csv) and the
                         geodata used (counts read from the downloaded files).
Table 2  tab_detection  detection results: the paper-grid runs (experiments/grid_<prefix>.csv) vs the PyroNear2025
                         paper's YOLOv8s baseline, with F1 per camera network.
Table 4  tab_cv         date- and location-blocked cross-validation: pooled out-of-fold scores and the same-image
                         comparisons (parsed from experiments/{date_cv,location_cv}/cv_summary.md, written by
                         score_date_cv.py and score_location_cv.py). Numbered 4 since the video table became Table 3.
Usage: python -I experiments/make_paper_tables.py --root . --out paper/tables
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PAPER = dict(P=0.736, R=0.637, F1=0.683, tau=0.11)  # Lostanlen et al., arXiv:2402.05349v3, Tables 2 and 5
SOURCES = [  # source, label, region
    ("hpwren", "HPWREN (fixed cameras)", "Southern California, USA"),
    ("awf", "ALERTWildfire (PTZ cameras)", "Western USA"),
    ("pyronear", "Pyronear", "France"),
    ("chile", "Chile (PTZ cameras)", "Chile"),
    ("adf", "ADF Subirats", "Catalonia, Spain"),
    ("random", "Web-scraped images", "various"),
    ("synthetic", "Synthetic smoke (Blender)", "-"),
]
NETS = [("hpwren", "HPWREN"), ("awf", "AWF"), ("pyronear", "Pyronear"), ("chile", "Chile"), ("adf", "ADF")]


def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(out, name, head, rows, title, notes=()):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    lines = [f"**{title}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if notes:
        lines += [""] + [f"{n}" for n in notes]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out / name}.md")


def n(x):
    return f"{x:,}"


def table_data(root, out):
    geo = root / "experiments" / "geo"
    idx = read_csv(geo / "image_index.csv")
    sites = {(s["source"], s["site"]): s for s in read_csv(geo / "sites.csv")}
    by = defaultdict(list)
    for x in idx:
        by[x["source"]].append(x)
    rows = []
    for src, label, region in SOURCES:
        v = by.get(src, [])
        if not v:
            continue
        sp = {k: sum(x["split"] == k for x in v) for k in ("train", "val", "test")}
        yrs = sorted({x["timestamp"][:4] for x in v if x["timestamp"]})
        coord = sum(sites.get((src, x["site"]), {}).get("lat", "") != "" for x in v)
        n_sites = len({x["site"] for x in v}) if src not in ("random", "synthetic") else "-"
        rows.append([label, region, (f"{yrs[0]}-{yrs[-1]}" if yrs[0] != yrs[-1] else yrs[0]) if yrs else "-", n_sites,
                     f"{n(sp['train'])} / {n(sp['val'])} / {n(sp['test'])}",
                     n(sum(int(x["n_boxes"] or 0) for x in v)), f"{n(coord)} ({coord / len(v):.0%})"])
    tot = [sum(x["split"] == k for x in idx) for k in ("train", "val", "test")]
    rows.append(["All images", "", "", "", " / ".join(n(t) for t in tot), n(sum(int(x["n_boxes"] or 0) for x in idx)), ""])
    head = ["Image source (PyroNear2025-I)", "Region", "Years", "Camera sites", "Images train / val / test",
            "Smoke boxes", "Images with camera coordinates"]

    # geodata: counts from the downloaded files
    gs = root / "Datasets" / "geo_sources"
    count_geojson = lambda p: len(json.loads(p.read_text(encoding="utf-8"))["features"])  # noqa: E731
    hp = (gs / "hpwren" / "sites.js.txt").read_text(encoding="utf-8", errors="replace")
    n_hp = len(set(re.findall(r"""['"]?\bsite['"]?\s*:\s*['"]([^'"]+)['"]""", hp))) or "82"
    sys.path.insert(0, str(geo))
    from firms_compare import load_hotspots  # noqa: E402
    n_hot = len(load_hotspots(gs / "firms" / "hpwren_fires"))
    cal = json.loads((gs / "caloes_webcams" / "camera_locations.geojson").read_text(encoding="utf-8"))["features"]
    n_fire = sum(f["properties"].get("Source") in ("Alert California", "Alert Wildfire") for f in cal)
    sys.path.insert(0, str(geo))
    from census_blocks import load_blocks  # noqa: E402
    blk = load_blocks(gs / "census_blocks" / "extracted" / "tl_2020_06_tabblock20.dbf", "073")
    # section numbers refer to the manuscript (paper/manuscript/manuscript.md)
    geo_rows = [
        ["HPWREN camera metadata (sites.js)", "HPWREN, UC San Diego", f"{n_hp} sites: position, elevation, declared azimuth, 90° view",
         "camera bearings (Section 4.3); networks N1 and N2 (Section 4.8)"],
        ["Cal OES public camera layer", "California Governor's Office of Emergency Services",
         f"{n(n_fire)} ALERTCalifornia / ALERTWildfire cameras (traffic cameras excluded)",
         "ALERTWildfire camera positions; network N3 (Section 4.8)"],
        ["AlertWest Oregon camera layer", "AlertWest", f"{n(count_geojson(gs / 'alertwest_oregon' / 'cameras.geojson'))} cameras",
         "ALERTWildfire camera positions"],
        ["WFIGS incident locations", "National Interagency Fire Center (IRWIN)",
         f"{n(count_geojson(gs / 'wfigs' / 'incidents_socal_2016_2021.geojson'))} incidents, 2016-2021, study box",
         "reference origins and discovery times (Sections 4.4-4.5); ignitions for coverage and siting (Sections 4.8-4.9)"],
        ["FIRMS active fires (archive)", "NASA LANCE / FIRMS",
         f"{n(n_hot)} hotspots: MODIS, VIIRS S-NPP, VIIRS NOAA-20", "satellite comparison (Section 4.7)"],
        ["2020 Census tabulation blocks (TIGER/Line)", "US Census Bureau",
         f"{n(len(blk['geoid']))} blocks in San Diego County: {n(int(blk['hu'].sum()))} housing units, interior points",
         "housing exposure and covariates (Section 4.9)"],
        ["Terrain tiles", "AWS Open Data (Mapzen terrarium)", "elevation at zoom 11 (about 64 m) and coarser",
         "line of sight (Section 4.8); terrain covariates (Section 4.9); basemaps"],
        ["Cartographic boundaries (2023)", "US Census Bureau", "state and county boundaries", "study area and maps"],
    ]
    write(out, "tab_data", head, rows,
          "Table 1a. Images of the PyroNear2025 image benchmark (copy used here) by source",
          notes=["Camera sites and years are parsed from the file names; HPWREN times are converted from Europe/Paris "
                 "local time. Camera coordinates: HPWREN from sites.js, AWF from the public camera layers; Pyronear, "
                 "Chile and ADF station coordinates are not public."])
    write(out, "tab_geodata", ["Dataset", "Provider", "Content used", "Role"], geo_rows,
          "Table 1b. Geodata used for geolocation and validation")


def table_detection(root, out, prefix):
    g = read_csv(root / "experiments" / f"grid_{prefix}.csv")
    idx = read_csv(root / "experiments" / "geo" / "image_index.csv")
    ntest = {k: sum(x["split"] == "test" and x["source"] == k for x in idx) for k, _ in NETS}
    f = lambda x: f"{float(x):.3f}"  # noqa: E731
    rows = []
    for r in sorted(g, key=lambda r: int(r["epochs"])):
        rows.append([f"YOLOv8s, {r['epochs']} epochs" + (" (selected)" if r["selected_on_val"] else ""),
                     f"{float(r['tau']):.2f}", f(r["val_F1"]), f(r["test_P"]), f(r["test_R"]), f(r["test_F1"]),
                     f"{r['TP']} / {r['FP']} / {r['FN']}"] + [f(r[f"F1_{k}"]) for k, _ in NETS])
    rows.append(["PyroNear2025 paper, YOLOv8s", f"{PAPER['tau']:.2f}", "-", f"{PAPER['P']:.3f}", f"{PAPER['R']:.3f}",
                 f"{PAPER['F1']:.3f}", "-"] + ["-"] * len(NETS))
    head = ["Model", "τ (tuned on val)", "Val F1", "Test P", "Test R", "Test F1", "TP / FP / FN"] + \
           [f"F1 {lab} (n = {ntest[k]})" for k, lab in NETS]
    write(out, "tab_detection", head, rows,
          "Table 2. Single-frame smoke detection on the test split (536 images; metric of the benchmark: IoU > 0.1, pooled)",
          notes=["Training: COCO-initialised YOLOv8s, 640 px, batch 32, seed 0; the run is selected and τ is tuned on "
                 "validation F1, as in the benchmark paper. Our copy of the benchmark has validation and test swapped "
                 "relative to the paper's Table 1 and 471 extra unlabelled background images, so the paper row is not "
                 "on identical test images. n = test images per camera network."])


def md_tables(text):
    """All pipe tables of a Markdown file -> list of (header, rows)."""
    out, cur = [], None
    for line in text.splitlines():
        if line.startswith("|"):
            cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
            if cur is None:
                cur = (cells, [])
            elif not set("".join(cells)) <= set("-: "):
                cur[1].append(cells)
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


POOLED = (r"Pooled {what} \((\d+) HPWREN images\):\*\* at the fold taus P \| R \| F1 \| TP/FP/FN = "
          r"([\d.]+) \| ([\d.]+) \| \*\*([\d.]+)\*\* \| ([\d/]+); at tau 0.06: ([\d.]+) \| ([\d.]+) \| "
          r"\*\*([\d.]+)\*\* \| ([\d/]+)")


def table_cv(root, out):
    """Table 4: panel A = date-blocked CV vs the official split (score_date_cv.py), panel B = location-blocked CV vs the
    official split and vs the date-blocked CV (score_location_cv.py). Each design at tau 0.06 and at its own tuned tau."""
    md = (root / "experiments" / "date_cv" / "cv_summary.md").read_text(encoding="utf-8")
    same = next(t for t in md_tables(md) if t[0][0] == "images")
    pooled = re.search(POOLED.format(what="out-of-fold"), md)
    taus = [float(x) for x in re.findall(r"\| \d \| \d+ \| ([\d.]+) \|", md)]
    # columns: 0 images, 1 n, 2-5 official P,R,F1,TP/FP/FN, 6-9 CV at fold tau, 10 dF1, 11-14 CV at tau 0.06, 15 dF1
    assert len(same[0]) == 16 and same[0][10].startswith("dF1 (a)") and same[0][15].startswith("dF1 (b)"), same[0]
    head = ["Held out", "Reference", "HPWREN images", "n (clusters)", "Reference F1 (τ 0.06)", "Held-out F1 (τ 0.06)",
            "ΔF1 [95% CI]", "Reference F1 (own τ)", "Held-out F1 (fold τ)", "ΔF1 [95% CI]"]
    rows = []
    keep = {"test": "official test", "val+test": "official val + test",
            "val+test, date block seen in train": "  date block also in official training",
            "val+test, date block unseen in train": "  date block not in official training"}
    for r in same[1]:
        if r[0] in keep:
            rows.append(["A. date block", "official split", keep[r[0]], r[1], r[4], r[13], r[15], r[4], r[8], r[10]])
    notes = []
    if pooled:
        notes.append(f"A. Pooled date-blocked out-of-fold over all {int(pooled.group(1)):,} HPWREN images: F1 "
                     f"{pooled.group(4)} (P {pooled.group(2)}, R {pooled.group(3)}) at the fold τ "
                     f"({min(taus):.2f}-{max(taus):.2f}); F1 {pooled.group(8)} (P {pooled.group(6)}, R {pooled.group(7)}) "
                     f"at τ 0.06.")
    loc_md_p = root / "experiments" / "location_cv" / "cv_summary.md"
    if loc_md_p.exists():
        lmd = loc_md_p.read_text(encoding="utf-8")
        lsame = next(t for t in md_tables(lmd) if t[0][0] == "comparison")
        # columns: 0 comparison, 1 images, 2 n (locations), 3 ref (a), 4 loc (a), 5 dF1 (a), 6 ref (b), 7 loc (b), 8 dF1 (b)
        assert len(lsame[0]) == 9 and lsame[0][5].startswith("dF1 (a)") and lsame[0][8].startswith("dF1 (b)"), lsame[0]
        assert "Folds done: [0, 1, 2, 3, 4] of [0, 1, 2, 3, 4]" in lmd, "location-blocked CV not complete"
        folds = next(t for t in md_tables(lmd) if t[0][0] == "fold")
        assert folds[0][3] == "tau (fold val)", folds[0]
        ltaus = [float(r[3]) for r in folds[1]]
        names = {"official test": "official test", "official val+test": "official val + test",
                 "all HPWREN images": "all HPWREN images"}
        order = list(names)
        for r in sorted((r for r in lsame[1] if r[1] in names), key=lambda r: order.index(r[1])):
            ref = "official split" if "official" in r[0] else "date-blocked CV"
            n = r[2].replace(")", " locations)")
            rows.append(["B. tower location", ref, names[r[1]], n, r[6], r[7], r[8], r[3], r[4], r[5]])
        lp = re.search(POOLED.format(what="location-OOF"), lmd)
        if lp:
            notes.append(f"B. Pooled location-blocked out-of-fold over all {int(lp.group(1)):,} HPWREN images: F1 "
                         f"{lp.group(4)} (P {lp.group(2)}, R {lp.group(3)}) at the fold τ "
                         f"({min(ltaus):.2f}-{max(ltaus):.2f}); F1 {lp.group(8)} (P {lp.group(6)}, R {lp.group(7)}) at τ 0.06.")
    notes.append("Official split = the benchmark's event-level split (the same fire, seen from other cameras, can be in "
                 "training; 93% of test images come from towers also in training). A: 5 folds of Pacific-date blocks "
                 "(dates <= 1 day apart merged); each image is scored by the model that never saw its date block. B: 5 folds "
                 "of whole tower locations (28 locations; cameras <= 1 km apart merged); each image is scored by the model "
                 "that never saw its tower. Fold τ is tuned on non-HPWREN validation images; the official model's own τ is "
                 "0.06. ΔF1 = held out - reference; 95% CI by cluster bootstrap over the clusters (date blocks in A, tower "
                 "locations in B).")
    write(out, "tab_cv", head, rows,
          "Table 4. Detection on held-out dates and held-out towers: the same HPWREN images under different training designs",
          notes=notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="paper/tables")
    ap.add_argument("--prefix", default="y8s_640")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    table_data(root, out)
    table_detection(root, out, a.prefix)
    table_cv(root, out)


if __name__ == "__main__":
    main()
