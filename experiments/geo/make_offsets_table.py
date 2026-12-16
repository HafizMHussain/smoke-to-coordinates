"""Table S3: per-camera azimuth offsets estimated from matched incidents (calibrate.py, all matched fires, labelled boxes).

Reads <geo_dir>/cal_gt_rect_offsets.csv (camera = "<site>|<declared azimuth>", n_fires, offset_deg, spread_mad_deg,
per_fire) and writes <tab_out>/tab_offsets.{md,csv}: cameras with >= --min_fires fires, sorted by |offset|.
Usage: python -I make_offsets_table.py --geo_dir experiments/geo --tab_out paper/tables
"""
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--tab_out", required=True)
    ap.add_argument("--min_fires", type=int, default=2)
    a = ap.parse_args()
    with open(Path(a.geo_dir) / "cal_gt_rect_offsets.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keep = [r for r in rows if int(r["n_fires"]) >= a.min_fires]
    keep.sort(key=lambda r: -abs(float(r["offset_deg"])))
    head = ["HPWREN camera (site, declared azimuth °)", "fires", "offset, median (°)", "spread, MAD (°)",
            "per-fire median residuals (°)"]
    out_rows = []
    for r in keep:
        site, az = r["camera"].split("|")
        out_rows.append([f"{site}, {float(az):.0f}", r["n_fires"], f"{float(r['offset_deg']):+.1f}",
                         f"{float(r['spread_mad_deg']):.1f}", r["per_fire"].replace(";", ", ")])
    out = Path(a.tab_out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tab_offsets.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(out_rows)
    md = [f"**Table S3. Azimuth offsets of the HPWREN cameras in 2016-2021, estimated from reported incidents "
          f"({len(keep)} cameras with >= {a.min_fires} matched fires, of {len(rows)})**", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(c for c in r) + " |" for r in out_rows]
    md += ["", "Offset = median over fires of the camera's per-fire median bearing residual (observed bearing - bearing "
           "from the camera to the WFIGS origin), labelled boxes, rectilinear lens model, all 58 matched fires (the "
           "leave-one-fire-out evaluation of Section 5.3 re-estimates them without the fire being located). MAD = median "
           "absolute deviation of the per-fire values: a small MAD means a stable offset, a large one a camera that was "
           "re-aimed or a few poorly located incidents."]
    (out / "tab_offsets.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {out / 'tab_offsets.md'} ({len(keep)} cameras)")


if __name__ == "__main__":
    main()
