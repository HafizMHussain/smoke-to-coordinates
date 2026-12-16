"""Graphical abstract for the CEUS submission.

Elsevier (www.elsevier.com/researcher/author/tools-and-resources/graphical-abstract, read 2026-12-16):
separate file; at least 1328 x 531 px (w x h) at 300 dpi or more, in a 5:2 ratio (shown in a 500 x 200 px window);
Arial or Times large enough to read at that size; a clear left-to-right reading order; no "graphical abstract"
heading, no extra text, no unnecessary white space.

Four panels, read left to right, each with one headline number:
  1 Detect   a PyroNear2025 test image (HPWREN, the image of Fig. 1) with the selected detector's box;
  2 Locate   an example fire triangulated from labelled boxes (fire 74, three towers): per-tower median bearings,
             the camera fix and the reported incident origin (its errors, 3.5 km uncalibrated and 2.0 km calibrated,
             lie near the medians of 5.9 and 2.7 km);
  3 Compare  the 17 WFIGS incidents seen by both cameras and satellites: first hotspot minus first camera image;
  4 Plan     San Diego County land locatable by the benchmark network (N1) and the land gained with 10 added towers.
All visuals are real data; the headline numbers are computed from the result files and asserted against the values
reported in the manuscript.

Outputs: <out>/graphical_abstract.png (300 dpi), .pdf (vector) and <out>/tiff/graphical_abstract.tif (600 dpi, RGB).
Run: python -I experiments/make_graphical_abstract.py --root . --out paper/figures
"""
import argparse
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "geo"))
import matplotlib.pyplot as plt  # noqa: E402  (backend and style set by make_maps)
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from PIL import Image  # noqa: E402

from geo_utils import from_local  # noqa: E402
from make_maps import BLUE, INK, INK2, MM, ORANGE, basemap, mexico_border, read_csv  # noqa: E402
import viewshed as vs  # noqa: E402

W, H = 125.0, 50.0            # 5:2, as the ScienceDirect window
MARGIN, GAP = 0.8, 3.6
PW = (W - 2 * MARGIN - 3 * GAP) / 4
LIGHT = "#f2f4f6"
F_HEAD, F_HERO, F_CAP, F_SMALL = 9.0, 12.0, 7.5, 7.0
MIN_PT = 7.0
IMG = ("test", "hpwren_figlib_mgwmobocX01000_2018_08_09T22_16_40")
RUN, TAU = "y8s_640_e50_b32", 0.06
EXAMPLE_FIRE = "74"
C_NONE, C_N1, C_GAIN = "#dde1e6", "#a8cdf3", BLUE
_TTP = TextToPath()


def width_mm(s, size, bold=False):
    prop = FontProperties(family="Arial", size=size, weight="bold" if bold else "normal")
    w, _, _ = _TTP.get_text_width_height_descent(s, prop, ismath=False)
    return w / 72 * 25.4


def wrap(text, max_mm, size):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and width_mm(trial, size) > max_mm:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur]


def fit_bbox(lon_c, lat_c, half_lat, aspect_wh):
    """Lon/lat box centred on (lon_c, lat_c) whose map aspect (with cos-lat scaling) equals aspect_wh."""
    half_lon = half_lat * aspect_wh / math.cos(math.radians(lat_c))
    return (lon_c - half_lon, lat_c - half_lat, lon_c + half_lon, lat_c + half_lat)


def numbers(root):
    """Headline numbers, computed from the result files and checked against the manuscript values."""
    geo = root / "experiments" / "geo"
    lofo = read_csv(geo / "cal_gt_rect_lofo.csv")
    unc = st.median(float(r["err_uncal_km"]) for r in lofo)
    cal = st.median(float(r["err_cal_km"]) for r in lofo)
    units = [r for r in read_csv(geo / "firms_gt_units.csv") if r["kind"] == "WFIGS"]
    seen = [r for r in units if r["t_sat"]]
    leads = sorted(float(r["lead_cam_h"]) for r in seen)
    nets = {r["network"]: r for r in read_csv(geo / "coverage" / "coverage_networks.csv")}
    k10 = [r for r in read_csv(geo / "coverage" / "placement_curves.csv")
           if r["method"] == "greedy_locatable" and r["k"] == "10"]
    n = dict(unc=unc, cal=cal, n_units=len(units), n_seen=len(seen), cam_first=sum(v > 0 for v in leads),
             lead=st.median(leads), leads=leads, loc_n1=float(nets["N1"]["inc_locatable"]),
             loc_10=float(k10[0]["inc_locatable"]))
    # values as reported in the manuscript (abstract, highlights, Sections 5.3-5.6)
    assert f"{unc:.1f}" == "5.9" and f"{cal:.1f}" == "2.7", (unc, cal)
    assert (n["n_units"], n["n_seen"], n["cam_first"]) == (34, 17, 15), n
    assert f"{n['lead']:.1f}" == "1.0", n["lead"]
    assert (n["loc_n1"], n["loc_10"]) == (78.1, 91.2), n
    return n


def panel(ax, i, title):
    x = MARGIN + i * (PW + GAP)
    ax.add_patch(FancyBboxPatch((x, MARGIN), PW, H - 2 * MARGIN, boxstyle="round,pad=0,rounding_size=1.8",
                                fc=LIGHT, ec="none", zorder=0))
    cy = H - MARGIN - 3.9
    ax.add_patch(Circle((x + 3.3, cy), 2.25, fc=INK, ec="none", zorder=3))
    ax.text(x + 3.3, cy - 0.05, str(i + 1), ha="center", va="center", color="white", fontsize=F_HEAD,
            fontweight="bold", zorder=4)
    ax.text(x + 6.4, cy, title, ha="left", va="center", color=INK, fontsize=F_HEAD, fontweight="bold", zorder=4)
    if i < 3:  # chevron to the next panel
        xa = x + PW + 0.35
        ax.add_patch(FancyArrowPatch((xa, 29.5), (xa + GAP - 0.7, 29.5), arrowstyle="-|>", mutation_scale=9,
                                     color=INK2, lw=1.1, shrinkA=0, shrinkB=0, zorder=5))
    return x


def message(ax, x, hero, caption):
    ax.text(x + 1.6, 15.6, hero, ha="left", va="center", color=INK, fontsize=F_HERO, fontweight="bold", zorder=4)
    lines = wrap(caption, PW - 3.0, F_CAP)
    assert len(lines) <= 3, (hero, lines)
    ax.text(x + 1.6, 12.0, "\n".join(lines), ha="left", va="top", color=INK, fontsize=F_CAP, linespacing=1.15,
            zorder=4)


def visual_axes(fig, x, h_mm=None, y0=19.2, pad=1.2):
    top = H - MARGIN - 8.2
    h_mm = h_mm or (top - y0)
    w_mm = PW - 2 * pad
    return fig.add_axes([(x + pad) / W, y0 / H, w_mm / W, h_mm / H]), w_mm, h_mm


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    geo, src = root / "experiments" / "geo", root / "Datasets" / "geo_sources"
    n = numbers(root)

    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()

    # ---------------- 1 detect: real test image + the selected detector's box
    x = panel(ax, 0, "Detect")
    axv, w_mm, h_mm = visual_axes(fig, x)
    split, stem = IMG
    im = Image.open(root / "Datasets" / "datasets-pyro" / "Pyro25" / "images" / split / f"{stem}.jpg").convert("RGB")
    pred = root / "experiments" / RUN / "models" / split / "test_preds" / RUN / "labels" / f"{stem}.txt"
    boxes = [tuple(map(float, ln.split()[1:6])) for ln in pred.read_text().splitlines() if ln.strip()]
    bx, by, bw, bh, conf = max(boxes, key=lambda b: b[4])
    assert conf >= TAU, conf
    Wi, Hi = im.size
    cw = 430
    ch = int(round(cw * h_mm / w_mm))
    cx, cy = bx * Wi, by * Hi
    l = int(min(max(cx - cw * 0.45, 0), Wi - cw))
    t = int(min(max(cy - ch * 0.5, 0), Hi - ch))
    axv.imshow(np.asarray(im.crop((l, t, l + cw, t + ch))), extent=(0, cw, ch, 0), interpolation="lanczos")
    rx, ry = (bx - bw / 2) * Wi - l, (by - bh / 2) * Hi - t
    axv.add_patch(Rectangle((rx, ry), bw * Wi, bh * Hi, fill=False, ec=BLUE, lw=1.3, zorder=5))
    axv.text(rx + bw * Wi / 2, ry - 4, f"smoke {conf:.2f}", ha="center", va="bottom", fontsize=F_SMALL, color="white",
             bbox=dict(boxstyle="square,pad=0.15", fc=BLUE, ec="none"), zorder=6)
    axv.set_xlim(0, cw)
    axv.set_ylim(ch, 0)
    axv.set_axis_off()
    message(ax, x, "F1 0.72", "0.03–0.06 lower at towers unseen in training")

    # ---------------- 2 locate: example fire, rays from three towers
    x = panel(ax, 1, "Locate")
    axv, w_mm, h_mm = visual_axes(fig, x)
    fire = {r["fire_id"]: r for r in read_csv(geo / "tri_gt_rect_fires.csv")}[EXAMPLE_FIRE]
    match = {r["fire_id"]: r for r in read_csv(geo / "val_gt_rect_matches.csv")}[EXAMPLE_FIRE]
    assert match["matched"] == "1"
    obs = {f"{o['file']}#{o['box']}": o for o in read_csv(geo / "obs_gt.csv")}
    per_site = defaultdict(list)
    for k in fire["keys"].split(";"):
        o = obs[k]
        per_site[(o["site"], float(o["site_lat"]), float(o["site_lon"]))].append(float(o["bearing_rect"]))
    assert len(per_site) == 3, per_site.keys()
    flat, flon = float(fire["lat"]), float(fire["lon"])
    ilat, ilon = float(match["inc_lat"]), float(match["inc_lon"])
    lats = [flat, ilat] + [s[1] for s in per_site]
    lons = [flon, ilon] + [s[2] for s in per_site]
    half = (max(lats) - min(lats)) / 2 * 1.22
    lat_c, lon_c = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    bb = fit_bbox(lon_c, lat_c, half, w_mm / h_mm)
    if bb[2] - bb[0] < (max(lons) - min(lons)) * 1.15:  # widen if the towers spread east-west
        half_lon = (max(lons) - min(lons)) / 2 * 1.15
        half = half_lon * math.cos(math.radians(lat_c)) * h_mm / w_mm
        bb = fit_bbox(lon_c, lat_c, half, w_mm / h_mm)
    basemap(axv, src, 10, bb, shade_range=(0.80, 1.0))
    mexico_border(axv)
    for (site, la0, lo0), bs in per_site.items():
        b = math.radians(st.median(bs))
        d = 1.25 * math.hypot((flat - la0) * 111320, (flon - lo0) * 111320 * math.cos(math.radians(la0)))
        la1, lo1 = from_local(la0, lo0, d * math.sin(b), d * math.cos(b))
        axv.plot([lo0, lo1], [la0, la1], color=ORANGE, lw=1.2, zorder=4, solid_capstyle="round")
        axv.scatter([lo0], [la0], s=26, marker="^", c="white", edgecolors=INK, linewidths=0.8, zorder=6)
    axv.scatter([ilon], [ilat], s=22, marker="x", c=INK, linewidths=1.2, zorder=7)
    axv.scatter([flon], [flat], s=70, marker="*", c=INK, edgecolors="white", linewidths=0.5, zorder=8)
    (s_name, s_lat, s_lon) = max(per_site, key=lambda k: k[1] - 0.2 * k[2])  # north-western tower: label it
    axv.annotate("tower", (s_lon, s_lat), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                 fontsize=F_SMALL, color=INK, zorder=7)
    axv.legend(handles=[Line2D([], [], ls="", marker="*", ms=7, mfc=INK, mec="white", mew=0.4, label="camera fix"),
                        Line2D([], [], ls="", marker="x", ms=4.5, mec=INK, mew=1.2, label="reported origin")],
               loc="upper left", fontsize=F_SMALL, handlelength=0.9, handletextpad=0.35, borderpad=0.3,
               labelspacing=0.2, borderaxespad=0.25, framealpha=0.9, edgecolor="none")
    axv.set_xlim(bb[0], bb[2])
    axv.set_ylim(bb[1], bb[3])
    axv.set_xticks([])
    axv.set_yticks([])
    for sp in axv.spines.values():
        sp.set_visible(False)
    message(ax, x, f"{n['cal']:.1f} km", f"median error after camera calibration ({n['unc']:.1f} km before)")
    ex_err = float({r["fire_id"]: r for r in read_csv(geo / "cal_gt_rect_lofo.csv")}[EXAMPLE_FIRE]["err_uncal_km"])

    # ---------------- 3 compare: first satellite hotspot vs first camera image
    x = panel(ax, 2, "Compare")
    axv, w_mm, h_mm = visual_axes(fig, x, y0=21.0, pad=1.6)
    x_max = 6.0
    bins = defaultdict(int)
    for v in n["leads"]:
        xv = min(v, x_max)
        b = round(xv / 0.5) * 0.5
        k = bins[b]
        bins[b] += 1
        mk = ">" if v > x_max else "o"
        axv.scatter([b], [0.55 + 0.9 * k], s=24, marker=mk, c=ORANGE, edgecolors="white", linewidths=0.5, zorder=5,
                    clip_on=False)
    axv.axvline(0, color=BLUE, lw=1.6, zorder=4)
    top = max(bins.values()) * 0.9 + 0.6
    axv.text(0.25, top + 0.15, "camera", ha="left", va="bottom", fontsize=F_SMALL, color=INK)
    axv.text(1.0, 1.55 + 0.9, "satellites", ha="left", va="bottom", fontsize=F_SMALL, color=INK)
    axv.set_xlim(-1.0, x_max + 0.4)
    axv.set_ylim(0, top + 2.2)
    axv.set_yticks([])
    axv.set_xticks([0, 2, 4, 6])
    axv.set_xticklabels(["0", "2", "4", "6 h"])
    axv.tick_params(axis="x", labelsize=F_SMALL, length=2, pad=1.5, colors=INK)
    for side in ("left", "right", "top"):
        axv.spines[side].set_visible(False)
    axv.spines["bottom"].set_color(INK2)
    axv.patch.set_alpha(0)
    message(ax, x, f"{n['lead']:.0f} h earlier",
            "than satellites (median); half the fires had no hotspot")

    # ---------------- 4 plan: locatable land, N1 and the gain from 10 added towers
    x = panel(ax, 3, "Plan")
    axv, w_mm, h_mm = visual_axes(fig, x, y0=26.0)  # legend goes underneath
    cov = geo / "coverage"
    g = dict(np.load(cov / "grids.npz"))
    rings = vs.county_polygons(src / "census_counties" / "extracted" / "cb_2023_us_county_500k.kml", "06073")
    lat, lon = g["lat"], g["lon"]
    m = g["mask"]
    rlon = [p for r in rings for p in r[:, 0]]
    rlat = [p for r in rings for p in r[:, 1]]
    lat_c, lon_c = (max(rlat) + min(rlat)) / 2, (max(rlon) + min(rlon)) / 2
    half = max((max(rlat) - min(rlat)) / 2,
               (max(rlon) - min(rlon)) / 2 * math.cos(math.radians(lat_c)) * h_mm / w_mm) * 1.04
    bb = fit_bbox(lon_c, lat_c, half, w_mm / h_mm)
    basemap(axv, src, 11, bb, shade_range=(0.80, 1.0), despike=True)  # zoom-11 tiles cover the county with margin
    mexico_border(axv)
    cls = np.full(m.shape, np.nan)
    loc1, loc10 = g["loc_N1"], g["loc_N1+greedyloc10"]
    cls[m] = np.where(loc1, 1, np.where(loc10, 2, 0))
    assert not np.any(loc1 & ~loc10), "adding towers cannot remove coverage"
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    axv.imshow(np.ma.masked_invalid(cls), extent=(lon[0] - dlon / 2, lon[-1] + dlon / 2, lat[-1] - dlat / 2,
                                                  lat[0] + dlat / 2),
               cmap=ListedColormap([C_NONE, C_N1, C_GAIN]), vmin=-0.5, vmax=2.5, alpha=0.9, interpolation="nearest",
               zorder=2)
    for r in rings:
        axv.plot(r[:, 0], r[:, 1], color=INK2, lw=0.5, zorder=3)
    sites = [s for s in read_csv(cov / "placement_sites.csv") if s["method"] == "greedy_locatable" and int(s["rank"]) <= 10]
    assert len(sites) == 10
    axv.scatter([float(s["lon"]) for s in sites], [float(s["lat"]) for s in sites], s=34, marker="*", c=INK,
                edgecolors="white", linewidths=0.4, zorder=6)
    axv.set_xlim(bb[0], bb[2])
    axv.set_ylim(bb[1], bb[3])
    axv.set_xticks([])
    axv.set_yticks([])
    for sp in axv.spines.values():
        sp.set_visible(False)
    star = Line2D([], [], ls="", marker="*", ms=6, mfc=INK, mec="white", mew=0.4)
    axv.legend(handles=[Patch(fc=C_N1, alpha=0.9), (Patch(fc=C_GAIN, alpha=0.9), star)],
               labels=["locatable today", "gained, 10 towers"], handler_map={tuple: HandlerTuple(ndivide=1)},
               loc="upper left", bbox_to_anchor=(-0.02, -0.01), fontsize=F_SMALL, handlelength=1.1, handleheight=0.9,
               handletextpad=0.35, borderpad=0.0, labelspacing=0.25, borderaxespad=0.0, frameon=False)
    message(ax, x, f"{n['loc_n1']:.0f}% → {n['loc_10']:.0f}%", "of ignitions locatable after adding 10 towers")

    # legibility: nothing below MIN_PT
    sizes = [tt.get_fontsize() for tt in fig.findobj(Text) if tt.get_text().strip() and tt.get_visible()]
    assert min(sizes) >= MIN_PT, min(sizes)

    out.mkdir(parents=True, exist_ok=True)
    (out / "tiff").mkdir(exist_ok=True)
    fig.savefig(out / "graphical_abstract.png", dpi=300)
    fig.savefig(out / "graphical_abstract.pdf", dpi=600)
    tif = out / "tiff" / "graphical_abstract.tif"
    fig.savefig(tif, dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    with Image.open(tif) as im_t:
        rgba = im_t.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, (255, 255, 255))
    rgb.paste(rgba, mask=rgba.split()[3])
    rgb.save(tif, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    with Image.open(out / "graphical_abstract.png") as p:
        px = p.size
    assert px[0] >= 1328 and px[1] >= 531 and abs(px[0] / px[1] - 2.5) < 0.01, px
    print(f"wrote {out / 'graphical_abstract'}.png/.pdf/.tif: {W:g} x {H:g} mm, PNG {px[0]} x {px[1]} px (300 dpi), "
          f"TIFF {rgb.size[0]} x {rgb.size[1]} px (600 dpi); lettering {min(sizes):g}-{max(sizes):g} pt; "
          f"example fire {EXAMPLE_FIRE} ({fire['t_first'][:10]}, sites {fire['sites']}, uncalibrated error "
          f"{ex_err:.1f} km)")


if __name__ == "__main__":
    main()
