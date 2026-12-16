"""Paper Fig. 1: the detection-to-location pipeline (schematic; only panel 1 shows real data).

Top: five steps, (1) detect, (2) bearing, (3) triangulate, (4) calibrate, (5) validate.
Bottom: training/evaluation design (official event-level split vs date- or tower-blocked CV, feeding out-of-fold boxes to step 1)
and the reference data (camera metadata -> step 2; WFIGS incidents -> steps 4-5; NASA FIRMS -> step 5).
Panel 1 shows a real HPWREN test image with the selected detector's box (y8s_640_e50_b32, conf >= its tau).
Everything else is drawn geometry, not data.
Usage: python -I experiments/make_pipeline_fig.py --root . --out paper/figures
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "geo"))
import matplotlib.pyplot as plt  # noqa: E402  (backend and style set by make_maps)
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402
from PIL import Image  # noqa: E402

from make_maps import AQUA, BLUE, GRID, INK, INK2, MM, ORANGE, save  # noqa: E402

IMG = ("test", "hpwren_figlib_mgwmobocX01000_2018_08_09T22_16_40")
RUN = "y8s_640_e50_b32"
TAU = 0.06
W, H = 190.0, 104.0
LIGHT = "#f4f6f8"


def arrow(ax, p0, p1, color=INK2, lw=0.9, style="-|>", ms=6, ls="-", rad=0.0, z=4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def cam(ax, x, y, color=INK, s=2.2, z=6):
    ax.add_patch(Polygon([(x, y + s * 0.62), (x - s * 0.55, y - s * 0.38), (x + s * 0.55, y - s * 0.38)],
                         closed=True, fc="white", ec=color, lw=0.8, zorder=z))


def ray(ax, x, y, az_deg, length, color=BLUE, lw=0.9, ls="-", z=5):
    a = math.radians(az_deg)
    ax.plot([x, x + length * math.sin(a)], [y, y + length * math.cos(a)], color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="round")


def star(ax, x, y, color=ORANGE, s=7, z=7):
    ax.plot(x, y, marker="*", ms=s, color=color, mec="white", mew=0.5, zorder=z)


def panel(ax, x, y, w, h, num, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=LIGHT, ec="none", zorder=0))
    ax.add_patch(Circle((x + 3.3, y + h - 3.3), 2.15, fc=INK, ec="none", zorder=3))
    ax.text(x + 3.3, y + h - 3.35, str(num), ha="center", va="center", color="white", fontsize=6.5, fontweight="bold", zorder=4)
    ax.text(x + 6.4, y + h - 3.3, title, ha="left", va="center", color=INK, fontsize=7, fontweight="bold", zorder=4)


def body(ax, x, y, text, size=6.5):
    ax.text(x, y, text, ha="left", va="top", color=INK, fontsize=size, linespacing=1.3, zorder=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    root = Path(a.root)

    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.set_axis_off()

    pw, gap, top_y, ph = 34.2, 4.5, 41.0, 62.0  # 5 * pw + 4 * gap + 2 * 0.5 margin = W
    xs = [0.5 + i * (pw + gap) for i in range(5)]
    titles = ["Detect", "Bearing", "Triangulate", "Calibrate", "Validate"]
    for i, (x, t) in enumerate(zip(xs, titles)):
        panel(ax, x, top_y, pw, ph, i + 1, t)
        if i < 4:
            arrow(ax, (x + pw + 0.6, top_y + ph * 0.62), (x + pw + gap - 0.6, top_y + ph * 0.62), color=INK, lw=1.1, ms=8)
    sk0, sk1 = top_y + 20.5, top_y + ph - 7.5  # sketch band (y) inside each panel

    # ---------------- 1 detect: real image + detector box
    x = xs[0]
    split, stem = IMG
    im = Image.open(root / "Datasets" / "datasets-pyro" / "Pyro25" / "images" / split / f"{stem}.jpg").convert("RGB")
    Wi, Hi = im.size
    Hc = int(round(Wi * 9 / 16))
    off = (Hi - Hc) // 2
    imc = im.crop((0, off, Wi, off + Hc))
    im = np.asarray(imc.resize((800, 450), Image.LANCZOS))
    iw = pw - 3.0
    ih = iw * 9 / 16
    ix0, iy0 = x + 1.5, sk1 - ih - 1.0
    ax.imshow(im, extent=(ix0, ix0 + iw, iy0, iy0 + ih), zorder=2, interpolation="lanczos")
    pred = root / "experiments" / RUN / "models" / split / "test_preds" / RUN / "labels" / f"{stem}.txt"
    boxes = [tuple(map(float, ln.split()[1:6])) for ln in pred.read_text().splitlines() if ln.strip()]
    bx, by, bw, bh, conf = max(boxes, key=lambda b: b[4])
    assert conf >= TAU, conf
    by = (by * Hi - off) / Hc
    bh = bh * Hi / Hc
    rx, ry = ix0 + (bx - bw / 2) * iw, iy0 + (1 - by - bh / 2) * ih
    ax.add_patch(Rectangle((rx, ry), bw * iw, bh * ih, fc="none", ec=BLUE, lw=1.0, zorder=4))
    ax.text(rx + bw * iw / 2, ry + bh * ih + 0.6, f"smoke {conf:.2f}", ha="center", va="bottom", fontsize=6, color="white",
            bbox=dict(boxstyle="square,pad=0.12", fc=BLUE, ec="none"), zorder=5)
    # horizontal position u of the box centre
    uy = iy0 - 1.6
    ax.plot([ix0, ix0 + iw], [uy, uy], color=INK2, lw=0.5, zorder=3)
    ax.plot([ix0 + iw / 2] * 2, [uy - 0.8, uy + 0.8], color=INK2, lw=0.5, zorder=3)
    ax.plot(ix0 + bx * iw, uy, marker="v", ms=3.2, color=BLUE, zorder=4)
    ax.text(ix0 + iw / 2, uy - 1.2, "0", ha="center", va="top", fontsize=6, color=INK2)
    ax.text(ix0 + bx * iw + 0.8, uy - 1.2, "u", ha="left", va="top", fontsize=6.5, color=BLUE, style="italic")
    ax.text(ix0, uy - 1.2, "−0.5", ha="left", va="top", fontsize=6, color=INK2)
    ax.text(ix0 + iw, uy - 1.2, "+0.5", ha="right", va="top", fontsize=6, color=INK2)
    # enlarged view of the detection
    zx0, zx1, zy1 = ix0, ix0 + iw, uy - 4.4
    zy0 = top_y + 17.0
    zw_px = 0.20 * Hc * 16 / 9
    zh_px = zw_px * (zy1 - zy0) / (zx1 - zx0)
    ccx, ccy = bx * Wi, by * Hc
    l, t = max(0, ccx - zw_px / 2), max(0, ccy - zh_px / 2)
    z = np.asarray(imc.crop((int(l), int(t), int(l + zw_px), int(t + zh_px))).resize((600, int(600 * zh_px / zw_px)), Image.LANCZOS))
    ax.imshow(z, extent=(zx0, zx1, zy0, zy1), zorder=2, interpolation="lanczos")
    sx, sy = (zx1 - zx0) / zw_px, (zy1 - zy0) / zh_px
    ax.add_patch(Rectangle((zx0 + (bx * Wi - bw * Wi / 2 - l) * sx, zy1 - (by * Hc + bh * Hc / 2 - t) * sy),
                           bw * Wi * sx, bh * Hc * sy, fc="none", ec=BLUE, lw=1.0, zorder=4))
    ax.text(zx1 - 0.6, zy0 + 0.6, f"×{iw / ((zx1 - zx0) * zw_px / Wi):.0f}", ha="right", va="bottom", fontsize=6,
            color="white", bbox=dict(boxstyle="square,pad=0.12", fc="black", ec="none", alpha=0.6), zorder=5)
    body(ax, x + 1.6, top_y + 15.5, "YOLOv8s finds smoke boxes;\nconfidence ≥ τ tuned on\nvalidation. Box centre →\nhorizontal offset u.")

    # ---------------- 2 bearing: top view of the camera, 90 deg view, ray through u
    x = xs[1]
    cx, cy = x + pw / 2, sk0 + 1.5
    az, half, R = 8.0, 45.0, 19.5
    ax.add_patch(Wedge((cx, cy), R, 90 - az - half, 90 - az + half, fc="#dfe7f1", ec=INK2, lw=0.5, zorder=2))
    ray(ax, cx, cy, az, R + 1.5, color=INK2, lw=0.6, ls=(0, (2, 1.5)))  # declared azimuth
    u = 0.33
    th = az + math.degrees(math.atan(2 * u * math.tan(math.radians(half))))
    ray(ax, cx, cy, th, R + 2.5, color=BLUE, lw=1.1)
    # image plane at distance d: chord perpendicular to the azimuth
    d = R * 0.62
    pa = math.radians(az)
    px, py = cx + d * math.sin(pa), cy + d * math.cos(pa)
    ex, ey = math.cos(pa), -math.sin(pa)  # unit vector along the image plane (to the right)
    hw = d * math.tan(math.radians(half))
    ax.plot([px - hw * ex, px + hw * ex], [py - hw * ey, py + hw * ey], color=INK, lw=0.8, zorder=4)
    ux, uy2 = px + 2 * u * hw * ex, py + 2 * u * hw * ey
    ax.plot(ux, uy2, marker="o", ms=2.8, color=BLUE, mec="white", mew=0.4, zorder=6)
    cam(ax, cx, cy)
    ax.text(cx + (R + 2.0) * math.sin(pa) - 1.0, cy + (R + 2.0) * math.cos(pa) + 0.4, "α", fontsize=6.5, color=INK2,
            ha="right", va="bottom")
    ax.text(cx + (R + 3.0) * math.sin(math.radians(th)) + 0.4, cy + (R + 3.0) * math.cos(math.radians(th)), "β",
            fontsize=6.5, color=BLUE, ha="left", va="center")
    ax.annotate("", (x + 3.0, sk1 - 0.5), (x + 3.0, sk1 - 5.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6))
    ax.text(x + 3.0, sk1 - 6.3, "N", ha="center", va="top", fontsize=6, color=INK2)
    ax.text(cx + 2.0, cy - 0.6, "camera", fontsize=6, color=INK2, ha="left", va="top")
    body(ax, x + 1.6, top_y + 15.5, "β = α + arctan[2u tan(φ/2)]\nα: camera azimuth;\nφ = 90° horizontal view;\nrectilinear lens (Eq. 1).")

    # ---------------- 3 triangulate: three cameras, rays meet at the fire
    x = xs[2]
    fx, fy = x + pw * 0.55, sk1 - 9.0
    cams = [(x + 5.0, sk0 + 3.0), (x + pw - 4.5, sk0 + 1.5), (x + pw - 3.5, sk1 - 4.0)]
    jit = [1.4, -1.8, 2.2]
    for (qx, qy), j in zip(cams, jit):
        azq = math.degrees(math.atan2(fx - qx, fy - qy)) + j
        dist = math.hypot(fx - qx, fy - qy)
        ray(ax, qx, qy, azq, dist * 1.35, color=BLUE, lw=0.9)
        cam(ax, qx, qy)
    star(ax, fx, fy, color=ORANGE, s=8)
    ax.text(fx + 3.4, fy - 1.2, "fire", fontsize=6, color=INK, ha="left", va="center", zorder=8,
            bbox=dict(boxstyle="square,pad=0.1", fc=LIGHT, ec="none"))
    body(ax, x + 1.6, top_y + 15.5, "Rays from ≥ 2 sites,\n≤ 5 min apart, crossing\nat 10–170°, ≤ 60 km →\nfires by least squares (Eq. 2).")

    # ---------------- 4 calibrate: declared vs corrected ray, origin hit after correction
    x = xs[3]
    cx, cy = x + 7.0, sk0 + 2.0
    ox, oy = x + pw - 9.0, sk1 - 5.0
    true = math.degrees(math.atan2(ox - cx, oy - cy))
    dist = math.hypot(ox - cx, oy - cy)
    ray(ax, cx, cy, true - 11.0, dist * 1.12, color=INK2, lw=0.8, ls=(0, (2, 1.5)))
    ray(ax, cx, cy, true, dist * 1.12, color=BLUE, lw=1.1)
    ax.add_patch(Circle((ox, oy), 1.6, fc="none", ec=INK, lw=0.9, zorder=6))
    ax.text(ox + 2.3, oy - 0.2, "reported\norigin", fontsize=6, color=INK, ha="left", va="center")
    arc = Wedge((cx, cy), dist * 0.55, 90 - true, 90 - true + 11.0, width=0.01, fc="none", ec=AQUA, lw=0.9, zorder=5)
    ax.add_patch(arc)
    mid = math.radians(true - 5.5)
    ax.text(cx + dist * 0.62 * math.sin(mid), cy + dist * 0.62 * math.cos(mid), "δ", fontsize=6.5, color=AQUA,
            ha="left", va="center")
    cam(ax, cx, cy)
    ax.text(x + 2.0, sk1 - 1.0, "declared", fontsize=6, color=INK2, ha="left", va="top")
    ax.text(x + 2.0, sk1 - 3.6, "corrected", fontsize=6, color=BLUE, ha="left", va="top")
    body(ax, x + 1.6, top_y + 15.5, "Camera offset δ = median\nbearing residual over the\nother fires (leave-one-fire-\nout calibration; Eq. 3).")

    # ---------------- 5 validate: camera fix vs WFIGS origin and FIRMS hotspots, and a time line
    x = xs[4]
    lx, ly = x + 2.4, sk1 - 1.0  # legend column
    ax.plot(lx, ly, marker="o", ms=3.4, color=BLUE, mec="white", mew=0.4, zorder=6)
    ax.text(lx + 1.6, ly, "camera fix", fontsize=6, color=INK, va="center")
    ax.add_patch(Circle((lx, ly - 3.0), 1.0, fc="none", ec=INK, lw=0.8, zorder=6))
    ax.text(lx + 1.6, ly - 3.0, "reported origin", fontsize=6, color=INK, va="center")
    ax.add_patch(Rectangle((lx - 0.8, ly - 6.8), 1.6, 1.6, fc=ORANGE, ec="white", lw=0.3, zorder=6))
    ax.text(lx + 1.6, ly - 6.0, "satellite hotspot", fontsize=6, color=INK, va="center")
    fx_, fy_ = x + 9.5, sk0 + 10.5
    ox, oy = x + 23.0, sk0 + 7.0
    for dx, dy in ((0.9, 0.8), (2.6, -0.9), (1.5, 2.5), (3.6, 1.2), (-0.6, -1.9)):
        ax.add_patch(Rectangle((ox + dx - 0.95, oy + dy - 0.95), 1.9, 1.9, fc=ORANGE, ec="white", lw=0.3, zorder=5))
    ax.add_patch(Circle((ox, oy), 2.2, fc="none", ec=INK, lw=1.0, zorder=6))
    ax.plot(fx_, fy_, marker="o", ms=4.6, color=BLUE, mec="white", mew=0.5, zorder=7)
    ax.annotate("", (ox - 2.1, oy + 0.7), (fx_ + 1.1, fy_ - 0.4),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6, shrinkA=0, shrinkB=0))
    ax.text(fx_ - 1.5, fy_ - 2.4, "error (km)", fontsize=6, color=INK2, ha="left", va="top")
    ty = sk0 - 1.2
    ax.annotate("", (x + pw - 1.5, ty), (x + 2.0, ty), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6))
    for tx, mk, col, lab in ((x + 6.5, "|", BLUE, "camera"), (x + 14.0, "|", INK, "report"),
                             (x + 25.0, "s", ORANGE, "satellite")):
        ax.plot(tx, ty, marker=mk, ms=4.4 if mk == "|" else 3.4, mew=1.2 if mk == "|" else 0.3, color=col,
                mec=col if mk == "|" else "white", zorder=6)
        ax.text(tx, ty + 1.3, lab, fontsize=6, color=INK, ha="center", va="bottom")
    ax.text(x + pw - 1.5, ty - 1.1, "time", fontsize=6, color=INK2, ha="right", va="top")
    body(ax, x + 1.6, top_y + 15.5, "Match reported incidents\n(≤ 15 km, −3 h to +1 h;\nnull model) and FIRMS\nhotspots (MODIS, VIIRS).")

    # ---------------- bottom row: three boxes, each under the steps it feeds
    by0, bh0 = 1.0, 34.5
    box = lambda x0, w, title: (ax.add_patch(FancyBboxPatch((x0, by0), w, bh0, boxstyle="round,pad=0,rounding_size=1.6",  # noqa: E731
                                                              fc="white", ec=GRID, lw=0.8, zorder=0)),
                                 ax.text(x0 + 2.0, by0 + bh0 - 2.8, title, fontsize=7, fontweight="bold", color=INK,
                                         va="center"))
    up = lambda xx, col: arrow(ax, (xx, by0 + bh0 + 0.3), (xx, top_y - 0.5), color=col, lw=1.0, ms=6.5)  # noqa: E731

    # A: training and evaluation design -> step 1
    ax0, aw = 0.5, 55.0
    box(ax0, aw, "Training and evaluation design")
    y = by0 + bh0 - 8.0
    ax.text(ax0 + 2.0, y + 1.0, "Official split (by fire event)", fontsize=6.5, color=INK, va="center")
    ax.text(ax0 + 2.0, y - 2.6, "one fire, three cameras:", fontsize=6, color=INK2, va="center")
    for k, (lab, col) in enumerate((("train", INK2), ("train", INK2), ("test", ORANGE))):
        qx = ax0 + 27.5 + k * 8.2
        ax.add_patch(FancyBboxPatch((qx, y - 4.2), 7.3, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc=col, ec="none"))
        ax.text(qx + 3.65, y - 2.6, lab, fontsize=6, color="white", ha="center", va="center")
    ax.text(ax0 + 2.0, y - 6.4, "→ the same fire is in training and test", fontsize=6, color=INK2, va="center")
    y2 = by0 + 14.6
    ax.text(ax0 + 2.0, y2 + 1.6, "Blocked cross-validation (HPWREN):", fontsize=6.5, color=INK, va="center")
    nb, cw = 12, 2.55
    for k in range(nb):
        for f in range(5):
            ax.add_patch(Rectangle((ax0 + 2.0 + k * cw, y2 - 1.6 - f * 1.45), cw - 0.45, 1.1,
                                   fc=AQUA if k % 5 == f else "#d9dee3", ec="none"))
    ax.text(ax0 + 2.0 + nb * cw + 1.2, y2 - 4.4, "5 folds;\nheld-out dates\nor towers\nin aqua", fontsize=6, color=INK,
            va="center", linespacing=1.2)
    ax.text(ax0 + 2.0, by0 + 1.4, "→ out-of-fold boxes for every HPWREN image", fontsize=6, color=INK, va="bottom")
    up(xs[0] + pw * 0.5, AQUA)

    # B: camera metadata -> steps 2 and 3
    bx0, bw = ax0 + aw + 3.5, 54.0
    box(bx0, bw, "Camera metadata")
    for k, (t1, t2) in enumerate((("HPWREN sites.js", "position and elevation of 82 sites"),
                                  ("per camera", "declared azimuth α (n, e, s, w)\nand 90° horizontal view"))):
        cy_ = by0 + bh0 - 10.0 - k * 10.5
        ax.add_patch(Rectangle((bx0 + 2.0, cy_ - 3.0), 1.2, 6.0, fc=INK2, ec="none"))
        ax.text(bx0 + 4.4, cy_ + 1.4, t1, fontsize=6.5, color=INK, fontweight="bold", va="center")
        ax.text(bx0 + 4.4, cy_ - 0.6, t2, fontsize=6, color=INK2, va="top", linespacing=1.2)
    up(xs[1] + pw * 0.62, INK2)
    up(xs[2] + pw * 0.5, INK2)

    # C: reference data -> steps 4 and 5
    cx0 = bx0 + bw + 3.5
    cw0 = W - cx0 - 0.5
    box(cx0, cw0, "Reference data")
    for k, (t1, t2, col) in enumerate((("WFIGS incident locations (NIFC)", "reported origin and discovery time", INK),
                                       ("NASA FIRMS active fires (archive)", "MODIS, VIIRS S-NPP, VIIRS NOAA-20", ORANGE))):
        cy_ = by0 + bh0 - 10.0 - k * 10.5
        ax.add_patch(Rectangle((cx0 + 2.0, cy_ - 3.0), 1.2, 6.0, fc=col, ec="none"))
        ax.text(cx0 + 4.4, cy_ + 1.4, t1, fontsize=6.5, color=INK, fontweight="bold", va="center")
        ax.text(cx0 + 4.4, cy_ - 0.6, t2, fontsize=6, color=INK2, va="top")
    up(xs[3] + pw * 0.5, INK)
    up(xs[4] + pw * 0.35, INK)
    up(xs[4] + pw * 0.7, ORANGE)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "fig_pipeline")
    print(f"wrote {out / 'fig_pipeline.png'}; panel 1 image {stem} (detector conf {conf:.2f}, tau {TAU})")


if __name__ == "__main__":
    main()
