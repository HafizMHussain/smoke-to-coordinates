"""Figure for the risk-weighted camera placement (reads coverage_risk.py outputs).

(a) ignition likelihood surface fitted on 2016-18 (relative to uniform, log colour scale) + the 2019-21 test ignitions;
(b) risk surface (likelihood x housing within 2 km, relative to uniform) + the 10 sites chosen from 2016-18 ignition
    points vs the 10 sites chosen from the risk surface (objective: locatable), + N1 towers;
(c) share of the 2019-21 ignitions locatable after adding 10 towers, per siting rule; (d) the same weighted by housing
    exposure (separate axes: the two measures have different ranges); dashed lines = N1 alone.
Labels are kept short and factual; the caption is for the authors to write.

Run: python -I make_risk_fig.py --risk_dir coverage_risk --cov_dir coverage --sources ../../Datasets/geo_sources
     --fig_out ../../paper/figures
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_maps import (BLUE, GRID, INK, INK2, MM, ORANGE, basemap, label_axes, map_frame,  # noqa: E402
                       mexico_border, north_arrow, plt, save, scalebar, ticks_deg)
from make_maps import place as map_label  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import viewshed as vs  # noqa: E402

SD_BOX = (-117.66, 32.50, -116.03, 33.53)


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def surface_map(ax, src, g, values, cmap, rings, vmin, vmax):
    basemap(ax, src, 10, SD_BOX, shade_range=(0.80, 1.0), despike=True)
    mexico_border(ax)
    arr = np.full(g["mask"].shape, np.nan)
    v = values.astype(float).copy()
    v[v <= 0] = np.nan
    arr[g["mask"]] = v
    lat, lon = g["lat"], g["lon"]
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    im = ax.imshow(np.ma.masked_invalid(arr), extent=(lon[0] - dlon / 2, lon[-1] + dlon / 2, lat[-1] - dlat / 2,
                                                       lat[0] + dlat / 2),
                   cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax), alpha=0.85, interpolation="nearest", zorder=2)
    for r in rings:
        ax.plot(r[:, 0], r[:, 1], color=INK, lw=0.9, zorder=3)  # study region outline
    map_frame(ax, 0.5, labels="lb", ystep=0.25)
    return im


def colorbar(fig, ax, im, label):
    cax = ax.inset_axes([0.03, 0.47, 0.20, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    # plain numbers (0.01, 0.1, 1, 10) instead of powers of ten: superscripts would print below 6 pt
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.outline.set_linewidth(0.4)
    cax.set_title(label, fontsize=6.5, pad=2, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk_dir", required=True)
    ap.add_argument("--cov_dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--fig_out", required=True)
    a = ap.parse_args()
    rd, cd, src, out = Path(a.risk_dir), Path(a.cov_dir), Path(a.sources), Path(a.fig_out)
    par = json.load(open(rd / "risk_params.json"))
    g = dict(np.load(rd / "surfaces.npz"))
    rings = vs.county_polygons(src / "census_counties" / "extracted" / "cb_2023_us_county_500k.kml", "06073")
    n1 = [t for t in read_csv(cd / "towers.csv") if t["network"] == "N1"]
    inside = lambda t: SD_BOX[0] < float(t["lon"]) < SD_BOX[2] and SD_BOX[1] < float(t["lat"]) < SD_BOX[3]  # noqa: E731
    sites = read_csv(rd / "risk_sites.csv")
    place = [r for r in read_csv(rd / "risk_placement.csv") if r["objective"] == "locatable"]
    n = g["likelihood"].size
    r_km = par["main_radius_km"]

    H = 132.0
    fig = plt.figure(figsize=(190 * MM, H * MM))
    map_h, top = 70.5 / H, 1 - 5.0 / H
    ax_a = fig.add_axes([0.0, top - map_h, 0.49, map_h])
    ax_b = fig.add_axes([0.51, top - map_h, 0.49, map_h])
    ax_c = fig.add_axes([0.255, 9.0 / H, 0.335, 33.0 / H])
    ax_d = fig.add_axes([0.64, 9.0 / H, 0.335, 33.0 / H])

    rel_l = n * g["likelihood"]
    rel_r = n * g["risk_2km"]
    im_a = surface_map(ax_a, src, g, rel_l, "Blues", rings, 0.1, float(np.percentile(rel_l, 99.5)))
    pos_r = rel_r[rel_r > 0]
    im_b = surface_map(ax_b, src, g, rel_r, "Oranges", rings, float(np.percentile(pos_r, 5)),
                       float(np.percentile(pos_r, 99.5)))
    test = (g["inc_year"] >= 2019)
    ax_a.scatter(g["inc_lon"][test], g["inc_lat"][test], s=0.9, c=INK, linewidths=0, alpha=0.6, zorder=4)
    for ax in (ax_a, ax_b):
        ax.scatter([float(t["lon"]) for t in n1 if inside(t)], [float(t["lat"]) for t in n1 if inside(t)], s=16,
                   marker="^", c="white", edgecolors=INK, linewidths=0.7, zorder=5)
        map_label(ax, -116.45, 32.53, "MEXICO")
    ax_a.set_title("(a) ignition likelihood, model fitted on 2016–18", loc="left", pad=3, color=INK)
    ax_b.set_title(f"(b) likelihood × housing within {r_km:g} km; 10 added towers", loc="left", pad=3, color=INK)
    colorbar(fig, ax_a, im_a, "× uniform")
    colorbar(fig, ax_b, im_b, "× uniform")
    pts = [s for s in sites if s["method"] == "points" and s["objective"] == "locatable"]
    rsk = [s for s in sites if s["method"] == "risk" and s["objective"] == "locatable"]
    ax_b.scatter([float(s["lon"]) for s in pts], [float(s["lat"]) for s in pts], s=30, marker="o", facecolors="none",
                 edgecolors=BLUE, linewidths=1.1, zorder=6)
    ax_b.scatter([float(s["lon"]) for s in rsk], [float(s["lat"]) for s in rsk], s=36, marker="*", c=INK,
                 edgecolors="white", linewidths=0.5, zorder=7)
    ax_b.tick_params(labelleft=False, labelright=True)
    north_arrow(ax_b, -117.60, 32.575, 0.065)
    scalebar(ax_b, 20, -117.53, 32.60)
    handles = [Line2D([], [], ls="", marker="o", mfc=INK, mec="none", ms=1.8, alpha=0.7, label="WFIGS ignition 2019–21 (test)"),
               Line2D([], [], ls="", marker="^", mfc="white", mec=INK, ms=4.5, label="tower in N1"),
               Line2D([], [], ls="", marker="o", mfc="none", mec=BLUE, mew=1.1, ms=5, label="sited on 2016–18 ignition points"),
               Line2D([], [], ls="", marker="*", mfc=INK, mec="white", ms=7, label="sited on the risk surface")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 77.0 / H), ncol=4, fontsize=6,
               handletextpad=0.4, columnspacing=1.4, borderpad=0.4)

    # (c), (d): one measure per panel (their ranges differ, so no shared axis)
    order = [("area", "land area"), ("points", "2016–18 ignition points"),
             ("points_exposure", "2016–18 ignition points × housing"), ("likelihood", "likelihood surface"),
             ("risk", "likelihood × housing"), ("random_mean", "random sites (mean)"),
             ("oracle_count", "oracle: 2019–21 points"), ("oracle_exposure", "oracle: 2019–21 points × housing")]
    by = {r["method"]: r for r in place}
    ys = np.arange(len(order))[::-1]
    for ax, col, color, mk, title in ((ax_c, "test_locatable", BLUE, "o", "(c) all 2019–21 ignitions"),
                                      (ax_d, "test_locatable_expw", ORANGE, "s",
                                       f"(d) 2019–21 ignitions weighted by housing within {r_km:g} km")):
        xs = [float(by[mid][col]) for mid, _ in order]
        base_x = float(by["N1"][col])
        for y, x in zip(ys, xs):
            ax.plot([base_x, x], [y, y], color=GRID, lw=1.2, zorder=1)
            ax.plot(x, y, ls="", marker=mk, ms=4.2, mfc=color, mec="white", mew=0.5, zorder=3)
            ax.text(x, y + 0.28, f"{x:.1f}", fontsize=5.5, color=INK2, ha="center", va="bottom", zorder=4)
        ax.axvline(base_x, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=0)
        ax.text(base_x, len(order) - 0.35, f" N1 alone {base_x:.1f}", fontsize=5.8, color=INK2, ha="left", va="bottom")
        lo_, hi_ = min(xs + [base_x]), max(xs + [base_x])
        pad = 0.08 * (hi_ - lo_)
        ax.set_xlim(lo_ - pad, min(100.0, hi_ + pad) if hi_ + pad > 100 else hi_ + pad)
        ax.set_ylim(-0.6, len(order) + 0.2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_yticks(ys)
        ax.set_title(title, loc="left", pad=3, color=INK)
        ax.set_xlabel("locatable after adding 10 towers to N1, %")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    ax_c.set_yticklabels([lab for _, lab in order])
    ax_d.set_yticklabels([])
    save(fig, out, "fig_risk")


if __name__ == "__main__":
    main()
