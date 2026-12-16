"""Figure for Step 5g: camera coverage of San Diego County and camera placement (reads coverage.py outputs).

(a) HPWREN benchmark network (N1): land cells not seen / seen / locatable for a young plume, + towers, + ignitions.
(b) N1 + 10 towers placed by greedy covering for triangulation (numbered by order of choice).
(c) Share of 2016-21 ignitions seen / locatable vs number of added towers: greedy, exact MILP, random; real 2026 networks.
(d) Share of ignitions seen / locatable vs plume height for the three networks (range fixed).

Run: python -I make_coverage_fig.py --cov_dir coverage --sources ../../Datasets/geo_sources --fig_out ../../paper/figures
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_maps import (AQUA, BLUE, GRID, INK, INK2, MM, ORANGE, basemap, label_axes, map_frame,  # noqa: E402
                       mexico_border, north_arrow, place, plt, save, scalebar, ticks_deg)
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import viewshed as vs  # noqa: E402

SD_BOX = (-117.66, 32.50, -116.03, 33.53)
C_GAP, C_SEEN, C_LOC = "#f6b48f", "#a8cdf3", "#257de0"


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def coverage_map(ax, src, g, cnt, loc, rings):
    basemap(ax, src, 10, SD_BOX, shade_range=(0.80, 1.0), despike=True)
    mexico_border(ax)
    cls = np.full(g["mask"].shape, np.nan)
    c = np.where(loc, 2, np.where(cnt >= 1, 1, 0)).astype(float)
    cls[g["mask"]] = c
    lat, lon = g["lat"], g["lon"]
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    ax.imshow(np.ma.masked_invalid(cls), extent=(lon[0] - dlon / 2, lon[-1] + dlon / 2, lat[-1] - dlat / 2, lat[0] + dlat / 2),
              cmap=ListedColormap([C_GAP, C_SEEN, C_LOC]), vmin=-0.5, vmax=2.5, alpha=0.72, interpolation="nearest",
              zorder=2)
    for r in rings:
        ax.plot(r[:, 0], r[:, 1], color=INK, lw=0.9, zorder=3)  # study region outline
    map_frame(ax, 0.5, labels="lb", ystep=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov_dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--fig_out", required=True)
    a = ap.parse_args()
    cov, src, out = Path(a.cov_dir), Path(a.sources), Path(a.fig_out)
    par = json.load(open(cov / "coverage_params.json"))
    g = dict(np.load(cov / "grids.npz"))
    rings = vs.county_polygons(src / "census_counties" / "extracted" / "cb_2023_us_county_500k.kml", "06073")
    towers = read_csv(cov / "towers.csv")
    inc = read_csv(cov / "incidents.csv")
    sites = read_csv(cov / "placement_sites.csv")
    curves = read_csv(cov / "placement_curves.csv")
    nets = {r["network"]: r for r in read_csv(cov / "coverage_networks.csv")}
    sens = read_csv(cov / "coverage_sensitivity.csv")
    R, h = par["range_km"], par["smoke_h_m"]

    H = 150.0
    fig = plt.figure(figsize=(190 * MM, H * MM))
    map_h, top = 70.5 / H, 1 - 5.0 / H
    ax_a = fig.add_axes([0.0, top - map_h, 0.49, map_h])
    ax_b = fig.add_axes([0.51, top - map_h, 0.49, map_h])
    ax_c = fig.add_axes([0.065, 11.0 / H, 0.395, 34.0 / H])
    ax_d = fig.add_axes([0.585, 11.0 / H, 0.395, 34.0 / H])

    n1 = [t for t in towers if t["network"] == "N1"]
    inside = lambda t: SD_BOX[0] < float(t["lon"]) < SD_BOX[2] and SD_BOX[1] < float(t["lat"]) < SD_BOX[3]  # noqa: E731
    lon_i = np.array([float(r["lon"]) for r in inc])
    lat_i = np.array([float(r["lat"]) for r in inc])
    for ax, key, letter, title in ((ax_a, "N1", "(a)", f"HPWREN benchmark network (N1, {len(n1)} towers)"),
                                   (ax_b, "N1+greedyloc10", "(b)", "N1 + 10 towers placed for triangulation (greedy)")):
        coverage_map(ax, src, g, g[f"cnt_{key}"], g[f"loc_{key}"], rings)
        ax.scatter(lon_i, lat_i, s=0.8, c=INK, linewidths=0, alpha=0.55, zorder=4)
        ax.scatter([float(t["lon"]) for t in n1 if inside(t)], [float(t["lat"]) for t in n1 if inside(t)], s=16, marker="^",
                   c="white", edgecolors=INK, linewidths=0.7, zorder=5)
        ax.set_title(title, loc="left", pad=3, color=INK)
        label_axes(ax, letter)
    ax_b.tick_params(labelleft=False, labelright=True)
    new = [s for s in sites if s["method"] == "greedy_locatable" and int(s["rank"]) <= 10]
    ax_b.scatter([float(s["lon"]) for s in new], [float(s["lat"]) for s in new], s=34, marker="*", c=INK,
                 edgecolors="white", linewidths=0.5, zorder=6)
    for s in new:
        ax_b.annotate(s["rank"], (float(s["lon"]), float(s["lat"])), xytext=(3, 2), textcoords="offset points",
                      fontsize=6, color=INK, zorder=7, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.7))
    for ax in (ax_a, ax_b):
        place(ax, -117.5, 32.95, "Pacific\nOcean", kind="water")
        place(ax, -116.45, 32.53, "MEXICO")
    north_arrow(ax_b, -117.60, 32.575, 0.065)
    scalebar(ax_b, 20, -117.53, 32.60)
    handles = [Patch(fc=C_GAP, alpha=0.72, label="not seen"), Patch(fc=C_SEEN, alpha=0.72, label="seen (1 tower or poor angle)"),
               Patch(fc=C_LOC, alpha=0.72, label="locatable (≥ 2 towers crossing at 10–170°)"),
               Line2D([], [], ls="", marker="^", mfc="white", mec=INK, ms=4.5, label="tower in N1"),
               Line2D([], [], ls="", marker="*", mfc=INK, mec="white", ms=7, label="added tower (order chosen)"),
               Line2D([], [], ls="", marker="o", mfc=INK, mec="none", ms=1.8, alpha=0.6, label="WFIGS ignition 2016–21")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 79.5 / H), ncol=6, fontsize=6,
               handletextpad=0.4, columnspacing=1.2, borderpad=0.4,
               title=f"Plume {h:g} m above the ignition point, range {R:g} km (500 m cells of county land)", title_fontsize=6)

    # (c) placement curves
    def series(method, col):
        rows = sorted((r for r in curves if r["method"] == method and r[col] != ""), key=lambda r: int(r["k"]))
        return [int(r["k"]) for r in rows], [float(r[col]) for r in rows]

    k0 = next(r for r in curves if r["method"].startswith("N1"))
    for col, color in (("inc_seen", BLUE), ("inc_locatable", ORANGE)):
        meth = "greedy_seen" if col == "inc_seen" else "greedy_locatable"
        x, y = series(meth, col)
        ax_c.plot([0] + x, [float(k0[col])] + y, color=color, lw=1.5, zorder=3)
        x, y = series("random_mean", col)
        ax_c.plot([0] + x, [float(k0[col])] + y, color=color, lw=0.9, ls=(0, (3, 2)), zorder=2)
        for name, mk in (("N2", "D"), ("N3", "s")):
            ax_c.plot(int(nets[name]["added_vs_N1"]), float(nets[name][col]), ls="", marker=mk, ms=4, mfc=color, mec="white",
                      mew=0.6, zorder=5)
    x, y = series("milp_seen", "inc_seen")
    ax_c.plot(x, y, ls="", marker="o", ms=2.6, mfc="white", mec=BLUE, mew=0.7, zorder=4)
    leg_c = [Line2D([], [], color=BLUE, lw=1.5, label="seen"), Line2D([], [], color=ORANGE, lw=1.5, label="locatable"),
             Line2D([], [], color=INK2, lw=1.5, label="greedy"),
             Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label="random sites (mean)"),
             Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=INK2, label="exact optimum"),
             Line2D([], [], ls="", marker="D", ms=3.5, mfc=INK2, mec="white", label=f"HPWREN 2026 (+{nets['N2']['added_vs_N1']})"),
             Line2D([], [], ls="", marker="s", ms=3.5, mfc=INK2, mec="white", label=f"all 2026 (+{nets['N3']['added_vs_N1']})")]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=5.8, handlelength=2.0,
                borderpad=0.3, labelspacing=0.3, columnspacing=0.9, borderaxespad=0)
    ax_c.set_xlabel("towers added to N1")
    ax_c.set_ylabel("2016–21 ignitions, %")
    ax_c.set_xlim(0, 70)
    ax_c.set_xticks(range(0, 71, 10))
    ax_c.grid(color=GRID, lw=0.5)
    ax_c.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax_c.spines[s_].set_visible(False)
    label_axes(ax_c, "(c)")

    # (d) coverage vs plume height
    hs = sorted({float(r["smoke_h_m"]) for r in sens})
    leg_d = []
    for name, color, lab in (("N1", BLUE, "N1 benchmark"), ("N2", ORANGE, "N2 HPWREN 2026"), ("N3", AQUA, "N3 all 2026")):
        for col, ls in (("inc_seen", "-"), ("inc_locatable", (0, (3, 2)))):
            ys = [float(next(r[col] for r in sens if r["network"] == name and float(r["range_km"]) == R
                             and float(r["smoke_h_m"]) == hh)) for hh in hs]
            ax_d.plot(hs, ys, color=color, ls=ls, lw=1.2, marker="o", ms=2.3, zorder=3)
        leg_d.append(Line2D([], [], color=color, lw=1.2, label=f"{lab} ({nets[name]['towers']})"))
    leg_d += [Line2D([], [], color=INK2, lw=1.0, label="seen"), Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 2)), label="locatable")]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=5.8, handlelength=2.0,
                borderpad=0.3, labelspacing=0.3, columnspacing=0.9, borderaxespad=0)
    ax_d.axvline(h, color=INK2, lw=0.6, ls=":", zorder=1)
    ax_d.set_xscale("symlog", linthresh=25, linscale=0.6)
    ax_d.set_xlim(0, 800)
    ax_d.set_xticks(hs)
    ax_d.set_xticklabels([f"{v:g}" for v in hs])
    ax_d.minorticks_off()
    ax_d.set_xlabel(f"plume height above the ignition point, m (range {R:g} km)")
    ax_d.set_ylabel("2016–21 ignitions, %")
    ax_d.grid(color=GRID, lw=0.5)
    ax_d.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax_d.spines[s_].set_visible(False)
    label_axes(ax_d, "(d)")
    save(fig, out, "fig_coverage")


if __name__ == "__main__":
    main()
