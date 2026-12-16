"""Step 5d: paper maps (static print figures, light mode) from the Step 5 outputs.

Fig. 1 study area: (a) western US, camera sites with coordinates; (b) southern California, HPWREN sites + viewing sectors.
Fig. 2 triangulation accuracy: (a) uncalibrated and (b) leave-one-fire-out calibrated positions vs reported origins (WFIGS);
       (c) cumulative distribution of the localisation error.
Fig. 3 split overlap: (a) triangulated fires by the splits of the images that see them; (b) one example fire with its rays.

Palette: reference categorical slots 1-3 (blue #257de0, orange #f47230, aqua #00b894), validated all-pairs (light);
orange/aqua are < 3:1 on white, so every series also differs by marker shape and is named in a legend / direct label.
Basemap: AWS Terrain Tiles (Mapzen terrarium; USGS 3DEP, SRTM, ...), Census cartographic boundary states 1:20M.
Usage: python -I make_maps.py --geo_dir experiments/geo --sources Datasets/geo_sources --out paper/figures
"""
import argparse
import csv
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_utils import from_local  # noqa: E402
from terrain import hillshade, load_dem  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# map style (cartographic layout after published CEUS maps: neat line with graticule labels on the sides, north arrow
# and ticked scale bar together, open-circle city symbols, haloed labels, bold outline of the study region)
SEA, COAST, BORDER, INTL = "#dce8f3", "#7f97ad", "#9a9a9a", "#4a4a4a"
LAND = (0.980, 0.976, 0.965)     # US land, multiplied by the hillshade
LAND_MX = (0.905, 0.905, 0.905)  # other countries, recessive
WATER_TXT, PLACE_TXT = "#4f6d8a", "#5a5a5a"
MM = 1 / 25.4
SOCAL = (-117.9, 32.45, -116.15, 33.85)
WEST = (-125.0, 31.0, -109.0, 49.0)
# US-Mexico boundary west of the Rio Grande, from the treaty corner points (Pacific terminus, Colorado River at the
# Gila confluence and 20 miles below it, 111th meridian at 31 deg 20', 31 deg 20' and 31 deg 47' parallels).
# The California-Baja California part is a straight line.
MX_LINE = [(-117.1236, 32.5343), (-114.7192, 32.7186), (-114.8131, 32.4939), (-111.0748, 31.3322),
           (-108.2085, 31.3322), (-108.2085, 31.7837), (-106.5281, 31.7837)]
MX_BORDER = MX_LINE[:2]
# reference cities (city-centre coordinates, decimal degrees)
CITIES = {"San Diego": (32.7157, -117.1611), "Tijuana": (32.5149, -117.0382), "Escondido": (33.1192, -117.0864),
          "Oceanside": (33.1959, -117.3795)}
ERR = {"unc": "err_uncal_km", "cal": "err_cal_km"}

# Elsevier artwork rules (elsevier.com, artwork and media instructions): widths 90 / 140 / 190 mm; lettering 7 pt at
# final size and never below 6 pt; Arial/Helvetica, Times, Courier or Symbol with fonts embedded; 300 dpi for halftones,
# 500 dpi for combination art; RGB. save() enforces the width, the 6 pt floor and the embedded TrueType fonts.
plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.title_fontsize": 6.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": True, "legend.edgecolor": "#dddddd", "legend.framealpha": 0.92, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42,
})
ELSEVIER_WIDTHS_MM = (90, 140, 190)
MIN_PT = 6.0


def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


HALO = [pe.withStroke(linewidth=1.8, foreground="white")]


def _rgb(hexcol):
    return np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def in_mexico(lon, lat):
    """True south of the US-Mexico boundary (MX_LINE, extended west over the sea and east of the Rio Grande corner)."""
    poly = MplPath([(-140.0, MX_LINE[0][1])] + MX_LINE + [(-90.0, MX_LINE[-1][1]), (-90.0, 5.0), (-140.0, 5.0)])
    pts = np.column_stack([np.ravel(lon), np.ravel(lat)])
    return poly.contains_points(pts).reshape(np.shape(lon))


def ocean_mask(elev):
    """Cells at or below sea level that are connected to the west or south edge of the frame (rows run north to
    south): the Pacific and the Gulf of California, but not inland depressions such as the Salton Sink, the Coachella
    Valley or Death Valley."""
    from scipy import ndimage
    lab, _ = ndimage.label(elev <= 0)
    edge = np.unique(np.r_[lab[-1], lab[:, 0]])
    return np.isin(lab, edge[edge > 0])


def relief_rgb(elev, hs, lon2, lat2, shade_lo, land=LAND, land_mx=LAND_MX, mx_shade=0.30):
    """Shaded relief: US land = land colour x hillshade; Mexico lighter and flatter; sea flat."""
    f = shade_lo + (1.0 - shade_lo) * hs
    ocean = ocean_mask(elev)
    mx = in_mexico(lon2, lat2) & ~ocean
    rgb = f[..., None] * np.asarray(land)[None, None, :]
    fm = 1.0 - mx_shade * (1.0 - f)
    rgb[mx] = (fm[..., None] * np.asarray(land_mx)[None, None, :])[mx]
    rgb[ocean] = _rgb(SEA)
    return rgb, ocean


def basemap(ax, src, z, bbox, shade_range=(0.78, 1.0), coast=True, despike=False):
    elev, lon, lat = load_dem(src / "terrain_tiles", z, bbox)
    if despike:  # remove the terrain-tile artefacts (harbour spikes); see viewshed.despike
        from viewshed import despike as _despike
        elev, _ = _despike(elev)
    hs = hillshade(elev, lon, lat, z_factor=1.5)
    lon2, lat2 = np.meshgrid(lon, lat)
    rgb, ocean = relief_rgb(elev, hs, lon2, lat2, shade_range[0])
    ax.imshow(rgb, extent=(lon[0], lon[-1], lat[-1], lat[0]), interpolation="bilinear", zorder=0)
    if coast:  # the shoreline of the sea only (inland depressions are land)
        ax.contour(lon, lat, np.where(ocean, elev, np.maximum(elev, 1.0)), levels=[0.5], colors=[COAST],
                   linewidths=0.45, zorder=1)
    ax.set_xlim(bbox[0], bbox[2])
    ax.set_ylim(bbox[1], bbox[3])
    ax.set_aspect(1 / math.cos(math.radians((bbox[1] + bbox[3]) / 2)))


def densify(pts, step=0.05):
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step)))
        out += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1)]
    return np.array(out)


def mexico_border(ax, proj=None):
    """International boundary (dash-dot), on lon/lat axes or, with proj, on projected axes."""
    p = densify(MX_LINE)
    x, y = (p[:, 0], p[:, 1]) if proj is None else proj.fwd(p[:, 0], p[:, 1])
    ax.plot(x, y, color=INTL, lw=0.75, ls=(0, (5, 1.6, 1, 1.6)), zorder=2.5)


def shared_edges(kml, statefp=None):
    """Boundaries shared by two features of a Census cartographic-boundary KML (state lines, county lines): the coast
    and the national border are used by one feature only and are left out. -> {frozenset(names): [(2, 2) segments]}"""
    from collections import defaultdict
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    users = defaultdict(set)
    for pm in ET.parse(kml).getroot().iterfind(".//k:Placemark", ns):
        sd = {d.get("name"): d.text for d in pm.iterfind(".//k:SimpleData", ns)}
        if statefp and sd.get("STATEFP") != statefp:
            continue
        for c in pm.iterfind(".//k:LinearRing/k:coordinates", ns):
            r = [tuple(round(float(v), 6) for v in p.split(",")[:2]) for p in c.text.split()]
            for a, b in zip(r[:-1], r[1:]):
                if a != b:
                    users[frozenset((a, b))].add(sd.get("NAME"))
    out = defaultdict(list)
    for e, names in users.items():
        if len(names) == 2:
            out[frozenset(names)].append(np.array(sorted(e)))
    return out


def states(ax, src, proj=None, **kw):
    """State lines (land boundaries between states only)."""
    from matplotlib.collections import LineCollection
    segs = [s for v in shared_edges(src / "census_states" / "extracted" / "cb_2023_us_state_20m.kml").values() for s in v]
    if proj is not None:
        segs = [np.column_stack(proj.fwd(s[:, 0], s[:, 1])) for s in segs]
    ax.add_collection(LineCollection(segs, colors=kw.get("color", "#8c8c8c"), linewidths=kw.get("lw", 0.45),
                                     zorder=kw.get("zorder", 2), capstyle="round"))


def counties(ax, src, bold="San Diego", statefp="06"):
    """County lines of a state (thin), with the land boundary of one county in bold (the study region)."""
    from matplotlib.collections import LineCollection
    edges = shared_edges(src / "census_counties" / "extracted" / "cb_2023_us_county_500k.kml", statefp)
    thin = [s for k, v in edges.items() if bold not in k for s in v]
    thick = [s for k, v in edges.items() if bold in k for s in v]
    ax.add_collection(LineCollection(thin, colors="#9a9a9a", linewidths=0.4, zorder=2, capstyle="round"))
    ax.add_collection(LineCollection(thick, colors=INK, linewidths=1.0, zorder=2.6, capstyle="round"))


def scalebar(ax, km, x, y, seg=4, proj=False, unit="km"):
    """Ticked scale bar starting at (x, y): ticks every km/seg, labels at 0, km/2 and km, unit after the bar.
    On lon/lat axes the length is computed at latitude y; with proj=True the axes are in metres."""
    L = km * 1000.0 if proj else km / (111.32 * math.cos(math.radians(y)))
    yr = ax.get_ylim()
    th = 0.014 * (yr[1] - yr[0])
    kw = dict(color=INK, solid_capstyle="butt", zorder=8, path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    ax.plot([x, x + L], [y, y], lw=0.8, **kw)
    for k in range(seg + 1):
        major = k in (0, seg) or 2 * k == seg
        ax.plot([x + L * k / seg] * 2, [y, y + (th if major else 0.55 * th)], lw=0.6, **kw)
    for k, txt in ((0, "0"), (seg / 2, f"{km / 2:g}"), (seg, f"{km:g}")):
        ax.text(x + L * k / seg, y + 1.35 * th, txt, ha="center", va="bottom", fontsize=6, color=INK, zorder=8,
                path_effects=HALO)
    ax.text(x + L + 0.04 * L, y, unit, ha="left", va="center", fontsize=6, color=INK, zorder=8, path_effects=HALO)


def north_arrow(ax, x, y, h, rot=0.0):
    """North arrow: a filled arrowhead with N above; base centre (x, y), height h in y data units. The width is
    corrected for the axes aspect (lon/lat axes); rot (deg, counter-clockwise) turns it to grid north on a conic map."""
    a = ax.get_aspect()
    a = 1.0 if a in ("auto", "equal") else float(a)
    w = 0.30 * h * a
    pts = np.array([(0, h), (w, 0), (0, 0.32 * h), (-w, 0)])
    if rot:  # only on equal-aspect (projected) axes
        assert a == 1.0, "a rotated north arrow needs an equal-aspect map"
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pts = np.array([(px * c - py * s, px * s + py * c) for px, py in pts])
    ax.add_patch(Polygon(pts + (x, y), closed=True, fc=INK, ec="white", lw=0.4, zorder=8))
    ax.text(x, y + 1.06 * h, "N", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK, zorder=8,
            path_effects=HALO)


def cities(ax, names=None, offsets=None):
    """City symbols (circle with a dot) and haloed names."""
    offsets = offsets or {}
    for name in names or CITIES:
        la, lo = CITIES[name]
        ax.scatter([lo], [la], s=13, marker="o", facecolor="white", edgecolor=INK, linewidths=0.7, zorder=7)
        ax.scatter([lo], [la], s=1.5, marker="o", c=INK, linewidths=0, zorder=7.1)
        dx, dy, ha = offsets.get(name, (4, 0, "left"))
        ax.annotate(name, (lo, la), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha, va="center",
                    color=INK, zorder=7.2, path_effects=HALO)


def place(ax, x, y, s, kind="place", **kw):
    """Haloed map label: kind 'water' (italic blue-grey), 'place' (grey capitals) or 'region'."""
    style = {"water": dict(color=WATER_TXT, style="italic", fontsize=6.5),
             "place": dict(color=PLACE_TXT, fontsize=6),
             "region": dict(color=PLACE_TXT, fontsize=6.5)}[kind]
    style.update(kw)
    return ax.text(x, y, s, ha=style.pop("ha", "center"), va=style.pop("va", "center"), zorder=style.pop("zorder", 3),
                   path_effects=HALO, **style)


class Albers:
    """Albers equal-area conic projection on a sphere (R = 6371 km; Snyder 1987, eqs. 14-1 to 14-28). The standard
    parallels 29.5 and 45.5 deg N are those of the USGS maps of the conterminous United States."""

    def __init__(self, lon0=-117.0, lat0=38.0, lat1=29.5, lat2=45.5, R=6371000.0):
        p1, p2, p0 = map(math.radians, (lat1, lat2, lat0))
        self.n = (math.sin(p1) + math.sin(p2)) / 2
        self.C = math.cos(p1) ** 2 + 2 * self.n * math.sin(p1)
        self.R, self.lon0 = R, lon0
        self.rho0 = R * math.sqrt(self.C - 2 * self.n * math.sin(p0)) / self.n

    def fwd(self, lon, lat):
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        rho = self.R * np.sqrt(self.C - 2 * self.n * np.sin(np.radians(lat))) / self.n
        th = self.n * np.radians(lon - self.lon0)
        return rho * np.sin(th), self.rho0 - rho * np.cos(th)

    def inv(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        rho = np.hypot(x, self.rho0 - y)
        th = np.arctan2(x, self.rho0 - y)
        lat = np.degrees(np.arcsin(np.clip((self.C - (rho * self.n / self.R) ** 2) / (2 * self.n), -1, 1)))
        return self.lon0 + np.degrees(th / self.n), lat

    def convergence(self, lon):
        """Angle (deg, counter-clockwise) from grid north to true north at longitude lon."""
        return self.n * (lon - self.lon0)


def basemap_albers(ax, src, proj, frame, z=5, nx=900, shade_lo=0.86, z_factor=4.0):
    """Shaded relief resampled from the lon/lat terrain mosaic to an Albers grid covering frame (x0, y0, x1, y1, m).
    Returns the land mask (for checks)."""
    from scipy.ndimage import map_coordinates
    x0, y0, x1, y1 = frame
    ny = int(round(nx * (y1 - y0) / (x1 - x0)))
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y1, y0, ny)
    X, Y = np.meshgrid(xs, ys)
    lon2, lat2 = proj.inv(X, Y)
    bb = (float(lon2.min()) - 1, float(lat2.min()) - 1, float(lon2.max()) + 1, float(lat2.max()) + 1)
    elev_ll, lon, lat = load_dem(src / "terrain_tiles", z, bb)
    r = (lat[0] - lat2) / (lat[0] - lat[-1]) * (len(lat) - 1)
    c = (lon2 - lon[0]) / (lon[-1] - lon[0]) * (len(lon) - 1)
    elev = map_coordinates(elev_ll, [r, c], order=1, mode="nearest")
    d = xs[1] - xs[0]
    gy, gx = np.gradient(elev * z_factor, d, d)  # rows run from north to south
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(315.0), math.radians(45.0)
    hs = np.clip(np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect), 0, 1)
    rgb, ocean = relief_rgb(elev, hs, lon2, lat2, shade_lo, mx_shade=0.25)
    ax.imshow(rgb, extent=(x0 - d / 2, x1 + d / 2, y0 - d / 2, y1 + d / 2), interpolation="bilinear", zorder=0)
    ax.contour(xs, ys, np.where(ocean, elev, np.maximum(elev, 1.0)), levels=[0.5], colors=[COAST], linewidths=0.4,
               zorder=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    return ~ocean


def frame_style(ax):
    """Neat line: a thin black frame with outward ticks on all four sides."""
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.7)
        ax.spines[side].set_zorder(9)
    ax.tick_params(which="both", direction="out", length=2.2, width=0.6, color=INK, labelcolor=INK, labelsize=6.5,
                   pad=1.5)


def map_frame(ax, step, labels="lbrt", ystep=None):
    """Graticule ticks on all four sides of a lon/lat map, labelled on the sides in labels (l, b, r, t); latitude
    labels are set vertically, as on printed maps."""
    ticks_deg(ax, step, ystep)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()  # no label in a corner (vertical labels are long)
    xs = [v for v in ax.get_xticks() if x0 + 0.03 * (x1 - x0) < v < x1 - 0.03 * (x1 - x0)]
    ys = [v for v in ax.get_yticks() if y0 + 0.07 * (y1 - y0) < v < y1 - 0.07 * (y1 - y0)]
    ax.set_xticks(xs, [f"{abs(v):g}°W" for v in xs])
    ax.set_yticks(ys, [f"{v:g}°N" for v in ys])
    frame_style(ax)
    ax.tick_params(top=True, right=True, labeltop="t" in labels, labelbottom="b" in labels,
                   labelleft="l" in labels, labelright="r" in labels)
    for t in ax.yaxis.get_major_ticks():
        t.label1.set(rotation=90, va="center", ha="right", rotation_mode="anchor")
        t.label2.set(rotation=270, va="center", ha="left", rotation_mode="anchor")


def albers_frame(ax, proj, lons, lats, labels="lbrt"):
    """Graticule labels where the meridians cross the bottom/top edges and the parallels cross the left/right edges
    of a projected (Albers) map; each side has its own tick positions (secondary axes)."""
    from scipy.optimize import brentq
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    frame_style(ax)

    def on_x(lon, yv):  # meridian lon crosses the horizontal edge y = yv
        lat = brentq(lambda la: float(proj.fwd(lon, la)[1]) - yv, -10, 80)
        return float(proj.fwd(lon, lat)[0])

    def on_y(lat, xv):  # parallel lat crosses the vertical edge x = xv
        lon = brentq(lambda lo: float(proj.fwd(lo, lat)[0]) - xv, proj.lon0 - 80, proj.lon0 + 80)
        return float(proj.fwd(lon, lat)[1])

    def lon_lab(v):
        return f"{abs(v):g}°W" if v < 0 else f"{v:g}°E"

    sides = {"b": ([on_x(v, y0) for v in lons], [lon_lab(v) for v in lons]),
             "t": ([on_x(v, y1) for v in lons], [lon_lab(v) for v in lons]),
             "l": ([on_y(v, x0) for v in lats], [f"{v:g}°N" for v in lats]),
             "r": ([on_y(v, x1) for v in lats], [f"{v:g}°N" for v in lats])}
    for side, (pos, labs) in sides.items():
        lo, hi = (x0, x1) if side in "bt" else (y0, y1)
        m = 0.02 if side in "bt" else 0.035  # keep labels clear of the corners
        keep = [(p, s) for p, s in zip(pos, labs) if lo + m * (hi - lo) < p < hi - m * (hi - lo)]
        pos, labs = [p for p, _ in keep], [s for _, s in keep]
        show = side in labels
        if side == "b":
            ax.set_xticks(pos, labs if show else [""] * len(pos))
        elif side == "l":
            ax.set_yticks(pos, labs if show else [""] * len(pos))
            for t in ax.get_yticklabels():
                t.set(rotation=90, va="center", ha="right", rotation_mode="anchor")
        else:
            sec = (ax.secondary_xaxis("top") if side == "t" else ax.secondary_yaxis("right"))
            sec.set_ticks(pos, labs if show else [""] * len(pos))
            sec.tick_params(direction="out", length=2.2, width=0.6, color=INK, labelcolor=INK, labelsize=6.5, pad=1.5)
            sec.spines[{"t": "top", "r": "right"}[side]].set_visible(False)
            if side == "r":
                for t in sec.get_yticklabels():
                    t.set(rotation=270, va="center", ha="left", rotation_mode="anchor")
    ax.tick_params(top=False, right=False)


def wedge(lat, lon, az, hfov, r_m, n=24):
    pts = [(lon, lat)]
    for k in range(n + 1):
        b = math.radians(az - hfov / 2 + hfov * k / n)
        la, lo = from_local(lat, lon, r_m * math.sin(b), r_m * math.cos(b))
        pts.append((lo, la))
    return pts


def label_axes(ax, letter):
    ax.text(0.015, 0.985, letter, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=10)


def ticks_deg(ax, step, ystep=None):
    ystep = ystep or step
    xs = np.arange(math.ceil(ax.get_xlim()[0] / step) * step, ax.get_xlim()[1], step)
    ys = np.arange(math.ceil(ax.get_ylim()[0] / ystep) * ystep, ax.get_ylim()[1], ystep)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xticklabels([f"{abs(v):g}°W" for v in xs])
    ax.set_yticklabels([f"{v:g}°N" for v in ys])


_NO_CAP = {"km", "m", "min", "h", "n", "u", "x", "y", "vs", "e.g."}


def sentence_case(s):
    """Capitalise the first word of a label or heading ("(a) uncalibrated" -> "(a) Uncalibrated"), except units and
    single-letter variables."""
    m = re.match(r"^(\s*\([a-z]\)\s*)?(.*)$", s, flags=re.S)
    pre, rest = m.group(1) or "", m.group(2)
    w = re.match(r"[a-z][a-z'.\-]*", rest)
    if not w or w.group(0) in _NO_CAP or len(w.group(0)) < 2:
        return s
    return pre + rest[0].upper() + rest[1:]


def _polish(fig):
    from matplotlib.text import Text
    for ax in fig.axes:
        ax.set_xlabel(sentence_case(ax.get_xlabel()))
        ax.set_ylabel(sentence_case(ax.get_ylabel()))
        for loc in ("left", "center", "right"):
            t = ax.get_title(loc=loc)
            if t:
                ax.set_title(sentence_case(t), loc=loc)
    for leg in [ax.get_legend() for ax in fig.axes] + list(fig.legends):
        if leg is None:
            continue
        if leg.get_title().get_text():
            leg.get_title().set_text(sentence_case(leg.get_title().get_text()))
        for t in leg.get_texts():
            t.set_text(sentence_case(t.get_text()))
    from matplotlib.ticker import FixedLocator
    for ax in fig.axes:  # categorical tick labels ("land area" -> "Land area"); numeric ticks are left alone
        for axis, setter in ((ax.xaxis, ax.set_xticklabels), (ax.yaxis, ax.set_yticklabels)):
            if isinstance(axis.get_major_locator(), FixedLocator):
                labs = [lab.get_text() for lab in axis.get_ticklabels()]
                new = [sentence_case(x) for x in labs]
                if new != labs:
                    setter(new)
    for t in fig.findobj(Text):  # Elsevier: no lettering below 6 pt at final size
        if t.get_text().strip() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)


def _tight_mm(fig, pad_in):
    """Width and height (mm) of the tightly cropped figure, the larger of the raster (Agg) and the PDF measurement:
    the PDF backend sets text slightly wider, and clipping the PDF to the raster box would cut letters."""
    import io
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = (bb.width + 2 * pad_in) * 25.4, (bb.height + 2 * pad_in) * 25.4
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", dpi=72, bbox_inches="tight", pad_inches=pad_in)
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", buf.getvalue())
    return max(w, float(m.group(1)) / 72 * 25.4), max(h, float(m.group(2)) / 72 * 25.4)


def _fit_width(fig, pad_in=0.02):
    """Resize the drawing (not the lettering) so that the saved, tightly cropped figure is one Elsevier width: the PDF
    exactly, the PNG/TIFF at most that width."""
    w0 = fig.get_size_inches()[0] * 25.4
    target = min(ELSEVIER_WIDTHS_MM, key=lambda t: abs(t - w0))
    for _ in range(12):
        w_mm, h_mm = _tight_mm(fig, pad_in)
        if -0.25 < w_mm - target < 0.05:
            break
        W, H = fig.get_size_inches()
        k = (W * 25.4 - (w_mm - target + 0.1)) / (W * 25.4)
        fig.set_size_inches(W * k, H * k)
    return target, w_mm, h_mm


def save(fig, out, name):
    """Write <name>.png (300 dpi, for the manuscript file), <name>.pdf (vector, embedded TrueType fonts, raster parts at
    600 dpi) and tiff/<name>.tif (LZW; artwork upload), at an Elsevier width with lettering >= 6 pt.
    TIFF resolution follows Elsevier's artwork rules: line art (no raster image in the figure) 1000 dpi;
    combination artwork (photographs or hillshade with lines and text; minimum 500 dpi) 600 dpi."""
    from matplotlib.image import AxesImage, FigureImage
    from matplotlib.text import Text
    _polish(fig)
    target, w_mm, h_mm = _fit_width(fig)
    line_art = not any(im.get_visible() for im in fig.findobj(lambda o: isinstance(o, (AxesImage, FigureImage))))
    tif_dpi = 1000 if line_art else 600
    kw = dict(bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", dpi=300, **kw)
    fig.savefig(out / f"{name}.pdf", dpi=600, **kw)
    (out / "tiff").mkdir(exist_ok=True)
    tif = out / "tiff" / f"{name}.tif"
    fig.savefig(tif, dpi=tif_dpi, pil_kwargs={"compression": "tiff_lzw"}, **kw)
    from PIL import Image  # Elsevier artwork is RGB: flatten matplotlib's RGBA onto white
    with Image.open(tif) as im:
        rgba = im.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, (255, 255, 255))
    rgb.paste(rgba, mask=rgba.split()[3])
    rgb.save(tif, compression="tiff_lzw", dpi=(tif_dpi, tif_dpi))
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()]
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf/.tif: {w_mm:.1f} x {h_mm:.1f} mm (target width {target} mm); "
          f"lettering {min(sizes):.1f}-{max(sizes):.1f} pt; TIFF {tif_dpi} dpi ({'line art' if line_art else 'combination'})")


# ---------------------------------------------------------------- figures
def fig_study_area(geo, src, out):
    sites = [s for s in read_csv(geo / "sites.csv") if s["lat"]]
    obs = read_csv(geo / "obs_gt.csv")
    n_img = {}
    for s in sites:
        n_img[(s["source"], s["site"])] = sum(int(s[f"img_{k}"]) for k in ("train", "val", "test"))
    hp = [s for s in sites if s["source"] == "hpwren" and not s["coord_source"].startswith("ASSUMED")]
    aw = [s for s in sites if s["source"] == "awf"]

    # (a) Albers equal-area conic; (b) lon/lat at the aspect of 33 deg N. Both maps have the same height.
    proj = Albers(lon0=-117.0, lat0=38.0)
    xa0, xa1 = float(proj.fwd(-125.9, 40.0)[0]), float(proj.fwd(-108.6, 40.0)[0])
    ya0, ya1 = float(proj.fwd(-117.0, 29.9)[1]), float(proj.fwd(-117.0, 47.9)[1])
    ra = (xa1 - xa0) / (ya1 - ya0)
    rb = (SOCAL[2] - SOCAL[0]) * math.cos(math.radians((SOCAL[1] + SOCAL[3]) / 2)) / (SOCAL[3] - SOCAL[1])
    gl, gm, gr, gb, gt = 5.5, 11.0, 5.5, 5.0, 5.0  # mm reserved for the graticule labels
    H = (190 - gl - gm - gr) / (ra + rb)
    Wf, Hf = 190.0, H + gb + gt
    fig = plt.figure(figsize=(Wf * MM, Hf * MM))
    ax1 = fig.add_axes([gl / Wf, gb / Hf, ra * H / Wf, H / Hf])
    ax2 = fig.add_axes([(gl + ra * H + gm) / Wf, gb / Hf, rb * H / Wf, H / Hf])

    # ---- (a) western United States
    basemap_albers(ax1, src, proj, (xa0, ya0, xa1, ya1))
    states(ax1, src, proj=proj)
    mexico_border(ax1, proj=proj)
    box = densify([(SOCAL[0], SOCAL[1]), (SOCAL[2], SOCAL[1]), (SOCAL[2], SOCAL[3]), (SOCAL[0], SOCAL[3]),
                   (SOCAL[0], SOCAL[1])], 0.02)
    ax1.plot(*proj.fwd(box[:, 0], box[:, 1]), color=INK, lw=0.9, zorder=6)
    bx, by = proj.fwd(SOCAL[2], SOCAL[1])
    ax1.annotate("(b)", (float(bx), float(by)), xytext=(2, -2), textcoords="offset points", ha="left", va="top",
                 fontsize=6.5, fontweight="bold", color=INK, zorder=7, path_effects=HALO)
    ax1.scatter(*proj.fwd([float(s["lon"]) for s in aw], [float(s["lat"]) for s in aw]), s=11, marker="^", c=ORANGE,
                edgecolors="white", linewidths=0.4, zorder=5)
    ax1.scatter(*proj.fwd([float(s["lon"]) for s in hp], [float(s["lat"]) for s in hp]), s=11, marker="o", c=BLUE,
                edgecolors="white", linewidths=0.4, zorder=5.5)
    for name, (lo, la) in {"WA": (-118.6, 47.25), "OR": (-117.9, 43.55), "CA": (-120.3, 36.1), "NV": (-116.2, 38.6),
                           "ID": (-114.3, 44.3), "UT": (-111.3, 39.4), "AZ": (-111.4, 34.5), "MT": (-111.0, 46.9),
                           "WY": (-109.2, 43.6)}.items():
        place(ax1, *proj.fwd(lo, la), name, kind="region")
    place(ax1, *proj.fwd(-112.6, 30.6), "MEXICO")
    place(ax1, *proj.fwd(-124.1, 36.1), "Pacific\nOcean", kind="water")
    leg = ax1.legend(handles=[Line2D([], [], ls="", marker="^", mfc=ORANGE, mec="white", mew=0.4, ms=4.6,
                                     label=f"ALERTWildfire ({len(aw)})"),
                              Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", mew=0.4, ms=4.2,
                                     label=f"HPWREN ({len(hp)})"),
                              Line2D([], [], color=INK, lw=0.9, label="Extent of (b)")],
                     title="Camera sites", loc="lower left", bbox_to_anchor=(0.015, 0.088), handletextpad=0.4,
                     borderpad=0.45, labelspacing=0.35, handlelength=1.4, fontsize=6, title_fontsize=6.5,
                     facecolor="white", edgecolor="#b5b5b5", framealpha=0.95)
    leg.get_title().set_fontweight("bold")
    leg.get_frame().set_linewidth(0.4)
    # north arrow (turned to true north at its longitude) left of the scale bar, as on the reference maps
    nxa, nya = xa0 + 0.05 * (xa1 - xa0), ya0 + 0.022 * (ya1 - ya0)
    north_arrow(ax1, nxa, nya, 0.042 * (ya1 - ya0), rot=proj.convergence(float(proj.inv(nxa, nya)[0])))
    scalebar(ax1, 400, xa0 + 0.115 * (xa1 - xa0), ya0 + 0.035 * (ya1 - ya0), proj=True)
    albers_frame(ax1, proj, lons=[-125, -120, -115, -110], lats=[30, 35, 40, 45], labels="lbrt")
    label_axes(ax1, "(a)")

    # ---- (b) southern California
    basemap(ax2, src, 10, SOCAL, shade_range=(0.80, 1.0))
    counties(ax2, src)
    mexico_border(ax2)
    cams = {}
    for o in obs:
        if o["source"] == "hpwren" and o["cam_az"] != "" and o["hfov"]:
            cams[(o["site"], float(o["cam_az"]))] = (float(o["site_lat"]), float(o["site_lon"]))
    hp_names = {s["site"] for s in hp}
    for (site, az), (la, lo) in cams.items():
        if site in hp_names:
            ax2.add_patch(Polygon(wedge(la, lo, az, 90, 14000), closed=True, fc=BLUE, ec="none", alpha=0.085, zorder=2.2))
    inside = [s for s in hp if SOCAL[0] < float(s["lon"]) < SOCAL[2] and SOCAL[1] < float(s["lat"]) < SOCAL[3]]
    size = [6 + 2.2 * math.sqrt(n_img[("hpwren", s["site"])]) for s in inside]
    ax2.scatter([float(s["lon"]) for s in inside], [float(s["lat"]) for s in inside], s=size, c=BLUE, marker="o",
                edgecolors="white", linewidths=0.6, zorder=5)
    # co-located sites share one label (SMER towers within 3 km; wc/mw 100 m apart)
    labels = {"smertcs3": None, "smertcs8": None, "smertcs10": None, "smertcs9": ("smer (4 towers)", (6, 4)),
              "mw": None, "wc": ("wc, mw", (5, 3)), "bh": ("bh", (-11, -9)), "bm": ("bm", (-12, -9))}
    for s in inside:
        text, off = labels.get(s["site"], (s["site"], (3, 3))) or (None, None)
        if text:
            ax2.annotate(text, (float(s["lon"]), float(s["lat"])), xytext=off, textcoords="offset points",
                         fontsize=6, color=INK, zorder=6, path_effects=HALO)
    cities(ax2, offsets={"San Diego": (-5, -1, "right"), "Tijuana": (5, 1, "left"), "Escondido": (-5, 0, "right"),
                         "Oceanside": (-5, 0, "right")})
    place(ax2, -117.63, 33.13, "Pacific\nOcean", kind="water")
    place(ax2, -116.47, 32.495, "MEXICO")
    place(ax2, -116.30, 33.20, "SAN DIEGO\nCOUNTY")
    place(ax2, -117.03, 33.74, "RIVERSIDE COUNTY")
    place(ax2, -117.71, 33.74, "ORANGE\nCOUNTY")
    lkw = dict(loc="lower left", handletextpad=0.4, borderpad=0.45, fontsize=6, title_fontsize=6.5,
               facecolor="white", edgecolor="#b5b5b5", framealpha=0.95)
    feat = [Patch(fc=BLUE, alpha=0.085 * 1.6, ec="none", label="90° view, 14 km"),
            Line2D([], [], ls="", marker="o", mfc="white", mec=INK, mew=0.7, ms=3.6, label="City"),
            Line2D([], [], color=INK, lw=1.0, label="San Diego County"),
            Line2D([], [], color="#9a9a9a", lw=0.5, label="County line"),
            Line2D([], [], color=INTL, lw=0.75, ls=(0, (5, 1.6, 1, 1.6)), label="International border")]
    leg2 = ax2.legend(handles=feat, title="Map features", bbox_to_anchor=(0.012, 0.014), labelspacing=0.35,
                      handlelength=2.0, **lkw)
    ax2.add_artist(leg2)
    fig.canvas.draw()
    top = leg2.get_window_extent(fig.canvas.get_renderer()).transformed(ax2.transAxes.inverted()).y1
    size_h = [Line2D([], [], ls="", marker="o", mfc=BLUE, mec="white", mew=0.6, ms=math.sqrt(6 + 2.2 * math.sqrt(n)),
                     label=lab) for n, lab in ((10, "10"), (100, "100"), (300, "300"))]
    leg1 = ax2.legend(handles=size_h, title="HPWREN site (images)", bbox_to_anchor=(0.012, top + 0.012), ncol=3,
                      columnspacing=0.9, handlelength=1.0, handletextpad=0.25, **{k: v for k, v in lkw.items()
                                                                                  if k != "handletextpad"})
    for lg in (leg1, leg2):
        lg.get_title().set_fontweight("bold")
        lg.get_frame().set_linewidth(0.4)
    scalebar(ax2, 20, -116.52, 33.735)
    north_arrow(ax2, -116.60, 33.715, 0.075)
    map_frame(ax2, 0.5, labels="lbrt")
    label_axes(ax2, "(b)")
    save(fig, out, "fig_study_area")


def fig_triangulation(geo, src, out):
    lofo = read_csv(geo / "cal_gt_rect_lofo.csv")
    sites = [s for s in read_csv(geo / "sites.csv") if s["source"] == "hpwren" and s["lat"]
             and not s["coord_source"].startswith("ASSUMED")]
    fig = plt.figure(figsize=(190 * MM, 70 * MM))
    axes = [fig.add_axes([0.0, 0.0, 0.33, 1.0]), fig.add_axes([0.335, 0.0, 0.33, 1.0]),
            fig.add_axes([0.73, 0.14, 0.27, 0.80])]
    for ax, key, color, marker, title in ((axes[0], "unc", ORANGE, "o", "(a) Uncalibrated"),
                                          (axes[1], "cal", BLUE, "s", "(b) Calibrated")):
        basemap(ax, src, 10, SOCAL, shade_range=(0.84, 1.0))
        mexico_border(ax)
        ax.scatter([float(s["lon"]) for s in sites], [float(s["lat"]) for s in sites], s=10, marker="^", c="white",
                   edgecolors=INK2, linewidths=0.6, zorder=3, label="camera site")
        for r in lofo:
            ax.plot([float(r[f"lon_{key}"]), float(r["inc_lon"])], [float(r[f"lat_{key}"]), float(r["inc_lat"])],
                    color=INK2, lw=0.5, zorder=4)
        ax.scatter([float(r["inc_lon"]) for r in lofo], [float(r["inc_lat"]) for r in lofo], s=12, marker="x", c=INK,
                   linewidths=0.8, zorder=5, label="reported origin")
        ax.scatter([float(r[f"lon_{key}"]) for r in lofo], [float(r[f"lat_{key}"]) for r in lofo], s=11, marker=marker,
                   c=color, edgecolors="white", linewidths=0.4, zorder=6, label="triangulated")
        errs = [float(r[ERR[key]]) for r in lofo]
        ax.text(0.98, 0.98, f"Median error {statistics.median(errs):.1f} km\nn = {len(errs)} fires", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85),
                zorder=8)
        map_frame(ax, 0.5, labels="lbt" if key == "unc" else "bt")
        ax.text(0.015, 0.985, title, transform=ax.transAxes, ha="left", va="top", fontsize=7, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=10)
        lg = ax.legend(loc="lower left", handletextpad=0.2, borderpad=0.35, fontsize=6, bbox_to_anchor=(0.012, 0.27),
                       facecolor="white", edgecolor="#b5b5b5", framealpha=0.95)
        lg.get_frame().set_linewidth(0.4)
    north_arrow(axes[0], -117.82, 32.555, 0.075)
    scalebar(axes[0], 20, -117.74, 32.585)

    ax = axes[2]
    for key, color, ls, name in (("unc", ORANGE, "-", "uncalibrated"), ("cal", BLUE, "-", "calibrated")):
        e = np.sort([float(r[ERR[key]]) for r in lofo])
        y = np.arange(1, len(e) + 1) / len(e)
        ax.step(np.r_[0, e], np.r_[0, y], where="post", color=color, lw=2 if key == "cal" else 1.6, ls=ls, label=name)
        med = float(np.median(e))
        ax.plot([med], [0.5], marker="o", ms=4, color=color, mec="white", mew=0.6, zorder=5)
        if key == "unc":  # below/right of the orange curve
            ax.annotate(f"{name.capitalize()}\nmedian {med:.1f} km", (med, 0.5), xytext=(6, -18), textcoords="offset points",
                        fontsize=6.5, color=INK)
        else:  # in the empty upper-left area, left of the blue curve
            ax.annotate(f"{name.capitalize()}\nmedian {med:.1f} km", (med, 0.5), xytext=(0.3, 0.78), textcoords="data",
                        fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("distance to reported origin (km)")
    ax.set_ylabel("fraction of fires")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower right", handlelength=1.6)
    ax.text(-0.22, 1.06, "(c)", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top")
    save(fig, out, "fig_triangulation")


def fig_split_overlap(geo, src, out):
    fires = read_csv(geo / "tri_gt_rect_fires.csv")
    obs = {f"{o['file']}#{o['box']}": o for o in read_csv(geo / "obs_gt.csv")}
    sites = [s for s in read_csv(geo / "sites.csv") if s["source"] == "hpwren" and s["lat"]
             and not s["coord_source"].startswith("ASSUMED")]

    def cat(f):
        sp = set(f["splits"].split(";"))
        if "test" not in sp:
            return 0
        return 1 if sp - {"test"} else 2
    names = ["training or validation images only", "test and training/validation images", "test images only"]
    styles = [(BLUE, "o"), (ORANGE, "^"), (AQUA, "s")]

    fig = plt.figure(figsize=(140 * MM, 92 * MM))
    ax = fig.add_axes([0.0, 0.215, 0.52, 0.785])
    basemap(ax, src, 10, SOCAL, shade_range=(0.84, 1.0))
    mexico_border(ax)
    ax.scatter([float(s["lon"]) for s in sites], [float(s["lat"]) for s in sites], s=10, marker="^", c="white",
               edgecolors=INK2, linewidths=0.6, zorder=3, label="HPWREN camera site")
    counts = [0, 0, 0]
    for f in fires:
        counts[cat(f)] += 1
    for k in (0, 1, 2):
        sel = [f for f in fires if cat(f) == k]
        if not sel:
            continue
        ax.scatter([float(f["lon"]) for f in sel], [float(f["lat"]) for f in sel], s=16, marker=styles[k][1],
                   c=styles[k][0], edgecolors="white", linewidths=0.5, zorder=5 + k, label=f"{names[k]} ({counts[k]})")
    map_frame(ax, 0.5, labels="lbt")
    lg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.075), title="Triangulated fire seen in",
                   title_fontsize=6.5, handletextpad=0.3, borderpad=0.4, fontsize=6, facecolor="white", edgecolor="#b5b5b5", framealpha=0.95)
    lg.get_title().set_fontweight("bold")
    lg.get_frame().set_linewidth(0.4)
    lg._legend_box.align = "left"
    north_arrow(ax, -117.80, 33.60, 0.085)
    scalebar(ax, 20, -117.72, 33.63)
    label_axes(ax, "(a)")

    # example: the mixed (test + train/val) fire whose rays agree best (smallest rms miss), with >= 8 rays
    mixed = [f for f in fires if cat(f) == 1 and int(f["n_rays"]) >= 8]
    ex = min(mixed, key=lambda f: (-len(f["sites"].split(";")), float(f["rms_miss_m"] or 1e9)))
    rays = [obs[k] for k in ex["keys"].split(";")]
    flat, flon = float(ex["lat"]), float(ex["lon"])
    ax.add_patch(Rectangle((flon - 0.02, flat - 0.02), 0.04, 0.04, fill=False, ec=INK, lw=0.8, zorder=9))
    ax2 = fig.add_axes([0.56, 0.215, 0.44, 0.785])
    ray_sites = {(r["site"], float(r["site_lat"]), float(r["site_lon"])) for r in rays}
    lats = [flat] + [s[1] for s in ray_sites]
    lons = [flon] + [s[2] for s in ray_sites]
    pad = 0.06
    bb = (min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad)
    basemap(ax2, src, 10, bb, shade_range=(0.84, 1.0))
    mexico_border(ax2)
    for r in rays:
        is_test = r["split"] == "test"
        b = math.radians(float(r["bearing_rect"]))
        la0, lo0 = float(r["site_lat"]), float(r["site_lon"])
        d = 1.15 * math.hypot((flat - la0) * 111320, (flon - lo0) * 111320 * math.cos(math.radians(la0)))
        la1, lo1 = from_local(la0, lo0, d * math.sin(b), d * math.cos(b))
        ax2.plot([lo0, lo1], [la0, la1], color=ORANGE if is_test else BLUE, lw=0.9 if is_test else 0.6,
                 alpha=0.9 if is_test else 0.5, zorder=4 if is_test else 3)
    for name, la, lo in ray_sites:
        ax2.scatter([lo], [la], s=18, marker="^", c="white", edgecolors=INK, linewidths=0.7, zorder=6)
        ax2.annotate(name, (lo, la), xytext=(4, -8), textcoords="offset points", fontsize=6.5, zorder=7)
    ax2.scatter([flon], [flat], s=30, marker="*", c=INK, edgecolors="white", linewidths=0.4, zorder=8)
    lg2 = ax2.legend(handles=[Line2D([], [], color=BLUE, lw=1, label="ray from a training or validation image"),
                              Line2D([], [], color=ORANGE, lw=1.2, label="ray from a test image"),
                              Line2D([], [], marker="*", color=INK, lw=0, ms=7, label="triangulated fire")],
                     loc="upper left", bbox_to_anchor=(0.0, -0.075), title="Rays and fix", title_fontsize=6.5,
                     fontsize=6, handlelength=1.6, borderpad=0.4, facecolor="white", edgecolor="#b5b5b5", framealpha=0.95)
    lg2.get_title().set_fontweight("bold")
    lg2.get_frame().set_linewidth(0.4)
    lg2._legend_box.align = "left"
    span = max(bb[2] - bb[0], bb[3] - bb[1])
    map_frame(ax2, 0.1 if span < 0.35 else 0.2, labels="rbt")
    km = 10 if span < 0.6 else 20
    north_arrow(ax2, bb[0] + 0.06 * (bb[2] - bb[0]), bb[3] - 0.25 * (bb[3] - bb[1]), 0.07 * (bb[3] - bb[1]))
    scalebar(ax2, km, bb[0] + 0.13 * (bb[2] - bb[0]), bb[3] - 0.22 * (bb[3] - bb[1]))
    ax2.text(0.015, 0.985, f"(b) {ex['t_first'][:10]}: {ex['n_images']} images, sites {ex['sites'].replace(';', ', ')}",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7, fontweight="bold",
             bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=10)
    save(fig, out, "fig_split_overlap")
    print(f"split categories: {dict(zip(names, counts))}; example fire {ex['fire_id']} ({ex['t_first']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    geo, src, out = Path(a.geo_dir), Path(a.sources), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_study_area(geo, src, out)
    fig_triangulation(geo, src, out)
    fig_split_overlap(geo, src, out)


if __name__ == "__main__":
    main()
