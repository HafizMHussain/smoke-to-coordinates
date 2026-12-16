"""Step 5e: paper figure + tables for geolocation from detector boxes (out-of-fold, date-blocked CV) vs labelled boxes.

Fig. fig_detector_geoloc (190 mm):
  (a) map: fires triangulated from labelled boxes vs from out-of-fold detector boxes (fold thresholds); detector fires
      within 3 km of a labelled fire that shares an image ("same fire") vs mislocated ones (> 3 km, linked to it);
  (b) same WFIGS incidents: localisation error with labelled boxes (x) vs detector boxes (y), uncalibrated and
      leave-one-fire-out calibrated, 1:1 line;
  (c) cumulative distribution of bearing errors: detector ray vs labelled ray (detector-induced) and labelled ray vs
      the reported origin (camera orientation + origin error), log scale.
Tables tab_detector_geoloc.{csv,md}: one row per box source (labelled; detector at fold tau; detector at tau 0.06), and
tab_detector_geoloc_paired.{csv,md}: errors on the same incidents.
Every number is computed here from the pipeline outputs (compare_fires.compare, cal_*_lofo.csv, val_*_matches.csv,
the WFIGS file for the chance level), nothing is typed in.
Usage: python -I make_detector_geoloc.py --geo_dir experiments/geo --sources Datasets/geo_sources --cv_dir experiments/date_cv
       --fig_out paper/figures --tab_out paper/tables
"""
import argparse
import csv
import re
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402  (backend set by make_maps)
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from compare_fires import compare, read_csv  # noqa: E402
from make_maps import (AQUA, BLUE, GRID, INK, INK2, MM, ORANGE, SOCAL, basemap, label_axes, map_frame,  # noqa: E402,F401
                       mexico_border, north_arrow,
                       save, scalebar, ticks_deg)
from match_incidents import best_match, load_incidents  # noqa: E402

RUNS = [("gt", "labelled boxes", "-", None), ("oof", "detector boxes, date-blocked CV (out-of-fold)", "fold", "date"),
        ("oof06", "detector boxes, date-blocked CV (out-of-fold)", "0.06", "date"),
        ("loc", "detector boxes, location-blocked CV (out-of-fold, unseen towers)", "fold", "loc")]


def med_iqr(v, fmt="{:.2f}"):
    if not v:
        return "n/a"
    qs = statistics.quantiles(v, n=4) if len(v) > 3 else [float("nan")] * 3
    return f"{fmt.format(statistics.median(v))} ({fmt.format(qs[0])}-{fmt.format(qs[2])})"


def chance_rate(fires, inc):
    a = SimpleNamespace(before_h=3, after_h=1, max_km=15)  # the rule used by run_geo_pipeline.ps1
    rates = [sum(1 for f in fires if best_match(f, inc, k * 86400, a)) / max(len(fires), 1)
             for k in (-28, -21, -14, -7, 7, 14, 21, 28)]
    return statistics.mean(rates)


def lofo_stats(geo, tag):
    from scipy.stats import wilcoxon
    rows = read_csv(geo / f"cal_{tag}_rect_lofo.csv")
    u = [float(r["err_uncal_km"]) for r in rows]
    c = [float(r["err_cal_km"]) for r in rows]
    return len(rows), statistics.median(u), statistics.median(c), wilcoxon(u, c).pvalue


def fold_taus(cv_dir):
    # the LAST "taus {...}" of the summary = this CV's fold taus (score_location_cv.py also prints the date-CV taus first)
    m = re.findall(r"taus (\{[^}]*\})", (Path(cv_dir) / "cv_summary.md").read_text(encoding="utf-8"))[-1]
    taus = sorted(float(x.split(":")[1]) for x in m.strip("{}").split(","))
    return taus[0], taus[-1]


def write_table(rows, out, name, title):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0].keys())
    md = [f"**{title}**\n", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    (out / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out / f"{name}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--cv_dir", required=True)
    ap.add_argument("--fig_out", required=True)
    ap.add_argument("--tab_out", required=True)
    ap.add_argument("--loc_cv_dir", default="", help="location-blocked CV folder (adds the obs/tri/val/cal_loc rows)")
    a = ap.parse_args()
    geo, src, fig_out, tab_out = Path(a.geo_dir), Path(a.sources), Path(a.fig_out), Path(a.tab_out)
    inc = load_incidents(src / "wfigs" / "incidents_socal_2016_2021.geojson")
    t_lo, t_hi = fold_taus(a.cv_dir)
    tau_rng = {"date": (t_lo, t_hi), "loc": fold_taus(a.loc_cv_dir) if a.loc_cv_dir else None}
    runs = [r for r in RUNS if r[3] != "loc" or tau_rng["loc"]]
    R = {tag: compare(geo, "gt", tag) for tag, _, _, cv in runs if cv}

    # ---------------------------------------------------------------- tables
    rows = []
    for tag, name, tau, cv in runs:
        fires = read_csv(geo / f"tri_{tag}_rect_fires.csv")
        m = [x for x in read_csv(geo / f"val_{tag}_rect_matches.csv") if x["matched"] == "1"]
        n_l, mu, mc, p = lofo_stats(geo, tag)
        row = {"boxes": name, "threshold": f"fold ({tau_rng[cv][0]:.2f}-{tau_rng[cv][1]:.2f})" if tau == "fold" else tau}
        if tag == "gt":
            obs = read_csv(geo / f"obs_{tag}.csv")
            row.update({"rays with a bearing": sum(1 for o in obs if o["hfov"] != "" and o["bearing_rect"] != ""),
                        "rays on a labelled plume": "-", "bearing vs labelled ray, median (IQR) deg": "-",
                        "fires": len(fires), "labelled fires found": "-", "fires within 3 km of a labelled fire": "-",
                        "mislocated fires (> 3 km)": "-"})
        else:
            r = R[tag]
            n_r = r["tp"] + r["fp"]
            row.update({"rays with a bearing": n_r, "rays on a labelled plume": f"{r['tp']} ({r['tp'] / n_r:.0%})",
                        "bearing vs labelled ray, median (IQR) deg": med_iqr(r["db"]),
                        "fires": len(fires), "labelled fires found": f"{len(r['found'])}/{len(r['G']['fires'])} "
                        f"({len(r['found']) / len(r['G']['fires']):.0%})",
                        "fires within 3 km of a labelled fire": f"{len(r['link'])} ({len(r['link']) / len(fires):.0%})",
                        "mislocated fires (> 3 km)": f"{len(r['mislocated'])} ({len(r['mislocated']) / len(fires):.0%})"})
        row.update({"matched to a WFIGS incident (chance)": f"{len(m)} ({len(m) / len(fires):.0%}; {chance_rate(fires, inc):.0%})",
                    "error vs origin, median (IQR) km": med_iqr([float(x["dist_km"]) for x in m], "{:.1f}"),
                    "LOFO error uncal -> cal, median km": f"{mu:.2f} -> {mc:.2f} (n={n_l})",
                    "Wilcoxon p": f"{p:.3f}"})
        rows.append(row)
    write_table(rows, tab_out, "tab_detector_geoloc",
                "Table 5. Geolocation from labelled vs out-of-fold detector boxes (HPWREN, 2016-21; 80 fires triangulated "
                "from labelled boxes)")

    paired = []
    for tag, name, tau, cv in runs:
        if not cv:
            continue
        both = [r for r in R[tag]["rows"] if r["pred_err_km"] != ""]
        row = {"detector boxes": "location-blocked CV" if cv == "loc" else "date-blocked CV",
               "detector threshold": f"fold ({tau_rng[cv][0]:.2f}-{tau_rng[cv][1]:.2f})" if tau == "fold" else tau,
               "same incidents": len(both)}
        for col, lab in (("err_km", "triangulation"), ("err_uncal_km", "robust LS, uncalibrated"),
                         ("err_cal_km", "robust LS, LOFO-calibrated")):
            pr = [r for r in both if r["gt_" + col] != "" and r["pred_" + col] != ""]
            row[f"{lab}: labelled"] = med_iqr([float(r["gt_" + col]) for r in pr], "{:.2f}")
            row[f"{lab}: detector"] = med_iqr([float(r["pred_" + col]) for r in pr], "{:.2f}")
        paired.append(row)
    write_table(paired, tab_out, "tab_detector_geoloc_paired",
                "Table S4. Localisation error (km, median (IQR)) on the same WFIGS incidents: labelled vs detector boxes")

    # ---------------------------------------------------------------- figure
    r = R["oof"]
    G, P = r["G"], r["P"]
    gt_by_id = {f["fire_id"]: f for f in G["fires"]}
    sites = [s for s in read_csv(geo / "sites.csv") if s["source"] == "hpwren" and s["lat"]
             and not s["coord_source"].startswith("ASSUMED")]
    fig = plt.figure(figsize=(190 * MM, 84 * MM))
    ax1 = fig.add_axes([0.0, 0.14, 0.37, 0.86])
    ax2 = fig.add_axes([0.445, 0.31, 0.235, 0.53])  # square: 0.235*190 mm = 0.53*84 mm
    ax3 = fig.add_axes([0.765, 0.31, 0.235, 0.53])

    # (a) map
    basemap(ax1, src, 10, SOCAL, shade_range=(0.84, 1.0))
    mexico_border(ax1)
    ax1.scatter([float(s["lon"]) for s in sites], [float(s["lat"]) for s in sites], s=9, marker="^", c="white",
                edgecolors=INK2, linewidths=0.5, zorder=3)
    ax1.scatter([float(f["lon"]) for f in G["fires"]], [float(f["lat"]) for f in G["fires"]], s=30, marker="o",
                facecolors="none", edgecolors=INK, linewidths=0.7, zorder=4)
    ok = [f for f in P["fires"] if f["fire_id"] in r["link"]]
    ax1.scatter([float(f["lon"]) for f in ok], [float(f["lat"]) for f in ok], s=9, marker="o", c=BLUE,
                edgecolors="white", linewidths=0.3, zorder=6)
    outside = 0
    for f, gid, _ in r["mislocated"]:
        g0 = gt_by_id[gid]
        lo, la = float(f["lon"]), float(f["lat"])
        outside += not (SOCAL[0] < lo < SOCAL[2] and SOCAL[1] < la < SOCAL[3])
        ax1.plot([lo, float(g0["lon"])], [la, float(g0["lat"])], color=ORANGE, lw=0.6, ls=(0, (2, 1.5)), zorder=5)
    ax1.scatter([float(f["lon"]) for f, _, _ in r["mislocated"]], [float(f["lat"]) for f, _, _ in r["mislocated"]],
                s=14, marker="^", c=ORANGE, edgecolors="white", linewidths=0.4, zorder=7)
    n_found, nG, nP = len(r["found"]), len(G["fires"]), len(P["fires"])
    ax1.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=5, mew=0.7, label=f"from labelled boxes ({nG})"),
        Line2D([], [], marker="o", ls="", mfc=BLUE, mec="white", ms=3.8,
               label=f"from detector boxes: same fire ({len(r['link'])} of {nP})"),
        Line2D([], [], marker="^", ls="", mfc="white", mec=INK2, ms=4, label="HPWREN camera site"),
        Line2D([], [], marker="^", ls=(0, (2, 1.5)), color=ORANGE, mfc=ORANGE, mec="white", ms=4.5, lw=0.6,
               label=f"from detector boxes: > 3 km off ({len(r['mislocated'])})")],
        loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=2, fontsize=5.8, handletextpad=0.3, borderpad=0.4,
        columnspacing=1.0, labelspacing=0.45, title=f"triangulated fires: {n_found} of {nG} labelled fires found by the detector",
        title_fontsize=6.2)
    map_frame(ax1, 0.5, labels="lbt")
    north_arrow(ax1, -117.82, 32.555, 0.075)
    scalebar(ax1, 20, -117.74, 32.585)
    label_axes(ax1, "(a)")

    # (b) same incidents: labelled vs detector error
    both = [x for x in r["rows"] if x["pred_err_uncal_km"] != "" and x["gt_err_uncal_km"] != ""]
    lim = 1.05 * max(max(float(x[k]) for x in both) for k in ("gt_err_uncal_km", "pred_err_uncal_km",
                                                                  "gt_err_cal_km", "pred_err_cal_km"))
    ax2.plot([0, lim], [0, lim], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for key, color, marker, filled, lab in (("uncal", ORANGE, "o", False, "uncalibrated"),
                                            ("cal", BLUE, "s", True, "calibrated (LOFO)")):
        xs = [float(x[f"gt_err_{key}_km"]) for x in both]
        ys = [float(x[f"pred_err_{key}_km"]) for x in both]
        ax2.scatter(xs, ys, s=14, marker=marker, facecolors=color if filled else "none", edgecolors=color,
                    linewidths=0.8 if not filled else 0.3, zorder=3 if filled else 2,
                    label=f"{lab}\nmedian x {statistics.median(xs):.1f} km, y {statistics.median(ys):.1f} km")
    ax2.set_xlim(0, lim)
    ax2.set_ylim(0, lim)
    ax2.set_aspect("equal")
    ax2.set_xlabel("error with labelled boxes (km)")
    ax2.set_ylabel("error with detector boxes (km)")
    ax2.text(0.97 * lim, 0.82 * lim, "1:1", color=INK2, fontsize=6, ha="right", va="top")
    ax2.grid(color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=5.8, handletextpad=0.3,
               borderpad=0.35, columnspacing=0.9, frameon=False)
    ax2.set_title(f"same {len(both)} reported incidents", fontsize=6.8, color=INK, pad=3)
    ax2.text(-0.30, 1.10, "(b)", transform=ax2.transAxes, fontsize=8, fontweight="bold", va="top")

    # (c) bearing errors, log scale
    cam = [abs(float(x["res_rect"])) for x in read_csv(geo / "val_gt_rect_rays.csv")]
    # labels in the empty areas: upper left of the blue curve, lower right of the orange one
    for v, color, lab, xy_txt in ((r["db"], BLUE, "Detector ray vs\nlabelled ray", (0.012, 0.60)),
                                  (cam, ORANGE, "Labelled ray vs\nreported origin", (3.0, 0.03))):
        e = np.sort(np.maximum(v, 1e-3))
        y = np.arange(1, len(e) + 1) / len(e)
        ax3.step(e, y, where="post", color=color, lw=1.6)
        med = float(np.median(e))
        ax3.plot([med], [0.5], marker="o", ms=3.8, color=color, mec="white", mew=0.6, zorder=5)
        ax3.annotate(f"{lab}\nmedian {med:.2f}°\nn = {len(e):,}" if med < 1 else f"{lab}\nmedian {med:.1f}°\nn = {len(e):,}",
                     (med, 0.5), xytext=xy_txt, textcoords="data", fontsize=6.5, color=INK, ha="left", va="bottom",
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax3.set_xscale("log")
    ax3.set_xlim(0.01, 90)
    ax3.set_ylim(0, 1)
    ax3.set_xticks([0.01, 0.1, 1, 10])
    ax3.set_xticklabels(["0.01°", "0.1°", "1°", "10°"])
    ax3.set_xlabel("absolute bearing error")
    ax3.set_ylabel("fraction of rays")
    ax3.grid(color=GRID, lw=0.5)
    ax3.set_axisbelow(True)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)
    ax3.text(-0.30, 1.10, "(c)", transform=ax3.transAxes, fontsize=8, fontweight="bold", va="top")
    save(fig, fig_out, "fig_detector_geoloc")
    print(f"mislocated detector fires outside the map extent: {outside}")


if __name__ == "__main__":
    main()
