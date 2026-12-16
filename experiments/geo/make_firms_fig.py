"""Step 5f figure: ground cameras vs NASA FIRMS satellite hotspots for the WFIGS incidents seen by the cameras.

(a) timeline per incident seen by a satellite (hotspot within the main radius of the reported origin, 12 h before to
    48 h after the first camera image): first hotspot of each sensor, WFIGS discovery and the detector's first hit,
    in hours after the first camera image (symmetric-log axis); the incidents no satellite saw are counted below.
(b) distance to the reported origin for the same incidents: first-overpass hotspots vs the camera fix (uncalibrated
    and leave-one-fire-out calibrated).
Input: firms_<gt>_units.csv from firms_compare.py.
Usage: python -I make_firms_fig.py --geo_dir experiments/geo --fig_out paper/figures
"""
import argparse
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402  (backend and style set by make_maps)
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from compare_fires import read_csv  # noqa: E402
from make_maps import BLUE, GRID, INK, INK2, MM, ORANGE, save  # noqa: E402

SENSORS = [("MODIS", "MODIS (Terra/Aqua)", "^"), ("VIIRS_SNPP", "VIIRS S-NPP", "s"), ("VIIRS_NOAA20", "VIIRS NOAA-20", "D")]


def hours(t1, t0):
    return (datetime.fromisoformat(t1) - datetime.fromisoformat(t0)).total_seconds() / 3600


def name(r):
    n = r["inc_name"].strip()
    n = n.title() if n.isupper() else n
    return f"{n}  {r['t_cam'][:10]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--gt", default="gt")
    ap.add_argument("--fig_out", required=True)
    a = ap.parse_args()
    rows = [r for r in read_csv(Path(a.geo_dir) / f"firms_{a.gt}_units.csv") if r["kind"] == "WFIGS"]
    seen = sorted([r for r in rows if r["t_sat"]], key=lambda r: float(r["lead_cam_h"]), reverse=True)
    r_km = rows[0]["radius_km"]

    fig = plt.figure(figsize=(190 * MM, 92 * MM))
    ax1 = fig.add_axes([0.19, 0.27, 0.47, 0.65])
    ax2 = fig.add_axes([0.765, 0.27, 0.235, 0.65])

    # (a) timeline
    y = np.arange(len(seen))
    ax1.axvline(0, color=BLUE, lw=1.2, zorder=1)
    for i, r in zip(y, seen):
        xs = [float(r[f"lead_cam_h_{s}"]) for s, _, _ in SENSORS if r[f"lead_cam_h_{s}"] != ""]
        ax1.plot([0, min(xs)], [i, i], color=GRID, lw=2.4, solid_capstyle="butt", zorder=0)
        for s, _, mk in SENSORS:
            if r[f"lead_cam_h_{s}"] != "":
                ax1.plot(float(r[f"lead_cam_h_{s}"]), i, marker=mk, ms=4.6 if mk != "D" else 3.9, ls="",
                         mfc=ORANGE, mec="white", mew=0.5, zorder=4)
        if r["t_wfigs"]:
            ax1.plot(hours(r["t_wfigs"], r["t_cam"]), i, marker="|", ms=7, mew=1.2, color=INK, ls="", zorder=5)
        if r["t_det"]:
            ax1.plot(hours(r["t_det"], r["t_cam"]), i, marker="o", ms=3.2, mfc=BLUE, mec="white", mew=0.5, ls="", zorder=6)
    ax1.set_xscale("symlog", linthresh=1, linscale=0.55)
    ax1.set_xlim(-2.6, 50)
    ticks = [-2, -1, -0.5, 0, 0.5, 1, 2, 6, 12, 24, 48]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(["−2", "−1", "−0.5", "0", "0.5", "1", "2", "6", "12", "24", "48"])
    ax1.xaxis.set_minor_locator(plt.NullLocator())
    ax1.set_yticks(y)
    ax1.set_yticklabels([name(r) for r in seen], fontsize=6)
    ax1.set_ylim(-0.7, len(seen) - 0.3)
    ax1.tick_params(axis="y", length=0)
    ax1.grid(axis="x", color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.set_xlabel("hours after the first camera image (symmetric log scale)")
    lc = [float(r["lead_cam_h"]) for r in seen]
    # no heading on the panel: what it shows is stated in the caption (Elsevier: captions are not part of the artwork)
    ax1.text(-0.36, 1.06, "(a)", transform=ax1.transAxes, fontsize=8, fontweight="bold", va="top")
    ax1.text(0.98, 0.985, f"Camera first in {sum(x > 0 for x in lc)} of {len(lc)}\nmedian lead {statistics.median(lc):.1f} h",
             transform=ax1.transAxes, fontsize=6.5, color=INK, ha="right", va="top")
    handles = [Line2D([], [], color=BLUE, lw=1.2, label="first camera image"),
               Line2D([], [], marker="o", ls="", ms=3.2, mfc=BLUE, mec="white", label="detector's first hit")]
    handles += [Line2D([], [], marker=mk, ls="", ms=4.4, mfc=ORANGE, mec="white", label=f"first hotspot, {lab}")
                for _, lab, mk in SENSORS]
    handles.append(Line2D([], [], marker="|", ls="", ms=7, mew=1.2, color=INK, label="WFIGS discovery"))
    ax1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=3, fontsize=6.5, handletextpad=0.3,
               borderpad=0.3, labelspacing=0.45, columnspacing=1.2, frameon=False)

    # (b) location
    cols = [("d_sat_origin_km", "Satellite\nfirst pass", ORANGE, "o", True),
            ("cam_err_km", "Camera fix\nuncalibrated", BLUE, "o", False),
            ("cam_err_cal_km", "Camera fix\ncalibrated", BLUE, "s", True)]
    rng = np.random.default_rng(0)
    for j, (k, lab, color, mk, filled) in enumerate(cols):
        v = [float(r[k]) for r in seen if r[k] != ""]
        jx = j + rng.uniform(-0.17, 0.17, len(v))
        ax2.scatter(jx, v, s=13, marker=mk, facecolors=color if filled else "none", edgecolors=color if not filled else "white",
                    linewidths=0.8 if not filled else 0.4, zorder=3)
        m = statistics.median(v)
        ax2.plot([j - 0.3, j + 0.3], [m, m], color=INK, lw=1.1, zorder=4)
        ax2.text(j + 0.33, m, f"{m:.1f}", fontsize=6, color=INK, va="center", ha="left")
    ax2.set_xticks(range(len(cols)))
    ax2.set_xticklabels([c[1] for c in cols], fontsize=6.5)
    ax2.set_xlim(-0.45, len(cols) - 0.55)
    ax2.set_ylim(0, None)
    ax2.set_ylabel("distance to the reported origin (km)")
    ax2.grid(axis="y", color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.text(-0.36, 1.06, "(b)", transform=ax2.transAxes, fontsize=8, fontweight="bold", va="top")

    out = Path(a.fig_out)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "fig_firms")
    print(f"wrote {out / 'fig_firms.png'}")


if __name__ == "__main__":
    main()
