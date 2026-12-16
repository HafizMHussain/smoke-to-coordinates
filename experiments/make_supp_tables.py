"""Supplementary tables as CSV + Markdown, read from the run summaries (captions are left for the authors):
  S5 tab_cv_folds              per-fold results of the date-blocked and location-blocked cross-validation
                               (experiments/{date_cv,location_cv}/cv_summary.md);
  S6 tab_coverage_sensitivity  ignitions seen / locatable by network, detection range and plume height
                               (experiments/geo/coverage/coverage_sensitivity.csv).
Usage: python -I experiments/make_supp_tables.py --root . --out paper/tables
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_paper_tables import md_tables, write  # noqa: E402

CAPTION = "[Caption to be written by the authors.]"


def fold_table(path):
    return next(t for t in md_tables(Path(path).read_text(encoding="utf-8")) if t[0][0] == "fold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="paper/tables")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)

    date = fold_table(root / "experiments" / "date_cv" / "cv_summary.md")
    loc = fold_table(root / "experiments" / "location_cv" / "cv_summary.md")
    assert date[0] == ["fold", "n held-out", "tau (fold val)", "val F1", "held-out P", "R", "F1", "TP/FP/FN",
                       "F1 at tau 0.06"], date[0]
    assert loc[0] == ["fold", "locations", "n held-out", "tau (fold val)", "val F1", "held-out P", "R", "F1",
                      "TP/FP/FN", "F1 at tau 0.06"], loc[0]
    head = ["Cross-validation", "Fold", "Held-out tower locations", "Held-out HPWREN images", "τ (tuned on validation)",
            "Validation F1", "Held-out P", "Held-out R", "Held-out F1", "TP / FP / FN", "Held-out F1 at τ 0.06"]
    rows = [["date-blocked", r[0], "–", r[1], r[2], r[3], r[4], r[5], r[6], r[7].replace("/", " / "), r[8]]
            for r in date[1]]
    rows += [["location-blocked", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8].replace("/", " / "), r[9]]
             for r in loc[1]]
    write(out, "tab_cv_folds", head, rows, f"Table S5. {CAPTION}",
          notes=["Facts for the caption: benchmark metric (IoU > 0.1, pooled); fold τ tuned on the 267 non-HPWREN "
                 "validation images; date-blocked folds = Pacific-date blocks; location-blocked folds = tower locations "
                 "(cameras <= 1 km apart merged)."])

    with open(root / "experiments" / "geo" / "coverage" / "coverage_sensitivity.csv", encoding="utf-8") as fh:
        sens = list(csv.DictReader(fh))
    ranges = sorted({float(r["range_km"]) for r in sens})
    heights = sorted({int(float(r["smoke_h_m"])) for r in sens})
    head = ["Network", "Plume height, m"] + [f"R = {v:g} km" for v in ranges]
    rows = []
    for net in ("N1", "N2", "N3"):
        for h in heights:
            cells = []
            for v in ranges:
                r = next(x for x in sens if x["network"] == net and float(x["range_km"]) == v
                         and int(float(x["smoke_h_m"])) == h)
                cells.append(f"{r['inc_seen']} / {r['inc_locatable']}")
            rows.append([net, h] + cells)
    write(out, "tab_coverage_sensitivity", head, rows, f"Table S6. {CAPTION}",
          notes=["Facts for the caption: cells = % of the 1,118 WFIGS wildfire ignitions 2016-2021 in San Diego County "
                 "seen / locatable; N1 = HPWREN towers of the benchmark (23), N2 = HPWREN 2026 (48), N3 = N2 + "
                 "ALERTCalifornia/ALERTWildfire (88)."])


if __name__ == "__main__":
    main()
