"""Paper Fig. 4: methodological flowchart (swimlanes, one per research question).

Each lane runs from the input data (Section 3) through the methods (Section 4, with equation numbers) to the results
(Section 5, with the tables and figures that report them). Arrows between lanes show where one analysis uses the output
of another. Table and figure numbers are read from paper/manuscript/captions.json, so they follow the manuscript.
Style (Arial, >= 6 pt, Elsevier width) comes from make_maps.save().
Usage: python -I experiments/make_flowchart_fig.py --root . --out paper/figures
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "geo"))
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (backend and style set by make_maps)
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402

from make_maps import AQUA, BLUE, INK, INK2, MM, ORANGE, save  # noqa: E402

W = 190.0
GREY = "#5f6b76"
LANES = [  # colour, light tint, label
    (BLUE, "#eaf2fc", "RQ1", "Detection"),
    (ORANGE, "#fdf0e8", "RQ2", "Geolocation"),
    (AQUA, "#e6f7f2", "RQ3", "Satellites"),
    (GREY, "#eff1f3", "RQ4", "Network design"),
]
T_SIZE, B_SIZE, R_SIZE = 7.0, 6.5, 6.0     # box title, body, reference line (pt)
STRIP, X_DATA, W_DATA, GAP, W_RES = 9.0, 10.0, 29.0, 3.6, 27.0
W_BOX = (W - X_DATA - W_DATA - W_RES - 5 * GAP) / 4   # four method slots
LANE_H, LANE_GAP, BOX_H, HEAD_H, KEY_H = 25.5, 6.0, 19.5, 6.0, 7.0
_TTP = TextToPath()


def width_mm(s, size, bold=False):
    prop = FontProperties(family="Arial", size=size, weight="bold" if bold else "normal")
    w, _, _ = _TTP.get_text_width_height_descent(s, prop, ismath=True if s.count("$") >= 2 else False)
    return w / 72 * 25.4


def wrap(text, max_mm, size, bold=False):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and width_mm(trial, size, bold) > max_mm:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def refs(nums, word):
    """[2, 3, 4] -> 'Tables 2–4'; [7, 8] -> 'Tables 7 and 8'; [6] -> 'Table 6'."""
    nums = sorted(nums)
    if len(nums) == 1:
        return f"{word} {nums[0]}"
    plural = "Figs." if word == "Fig." else word + "s"
    if len(nums) == 2:
        return f"{plural} {nums[0]} and {nums[1]}"
    assert nums == list(range(nums[0], nums[-1] + 1)), nums
    return f"{plural} {nums[0]}–{nums[-1]}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    root = Path(a.root)
    caps = json.loads((root / "paper" / "manuscript" / "captions.json").read_text(encoding="utf-8"))
    num = {it["file"]: it["num"].split()[1] for g in ("tables", "figures") for it in caps[g]}

    def results(tabs, figs):
        t = refs([int(num[x]) for x in tabs], "Table")
        f = refs([int(num[x]) for x in figs], "Fig.")
        return f"{t}; {f}"

    # lane content: data box, process boxes by slot (0-3), result box; text = (title, body, reference line)
    content = [
        dict(data=("Smoke imagery", "PyroNear2025: 3,675 / 488 / 536 images; 592 video sequences",
                   f"Section 3.2 · Table {num['tab_data']}"),
             proc={0: ("Detection models", "YOLOv8s detector; ResNet50–LSTM temporal filter", "Section 4.1"),
                   1: ("Evaluation designs", "Official split; date- and tower-blocked cross-validation", "Section 4.2")},
             res=("Detection accuracy", "Reproduction, split dependence and unseen towers",
                  results(["tab_detection", "tab_video", "tab_cv"], ["fig_video", "fig_split_overlap"]))),
        dict(data=("Camera metadata", "Tower positions, azimuths and fields of view; WFIGS incidents",
                   f"Sections 3.3–3.4 · Table {num['tab_geodata']}"),
             proc={0: ("Bearings", "Labelled or detector box centre to bearing", "Sections 4.3, 4.6 · Eq. (1)"),
                   1: ("Triangulation", "Rays from ≥ 2 towers within 5 min; least squares", "Section 4.4 · Eq. (2)"),
                   2: ("Validation", "Reported incidents within 15 km; time-shifted null model", "Section 4.4"),
                   3: ("Calibration", "Per-camera azimuth offsets, leave-one-fire-out", "Section 4.5 · Eq. (3)")},
             res=("Location accuracy", "Error budget of camera aiming and detection",
                  results(["tab_detector_geoloc"], ["fig_triangulation", "fig_detector_geoloc"]))),
        dict(data=("Satellite hotspots", "NASA FIRMS: MODIS, VIIRS S-NPP and VIIRS NOAA-20", "Section 3.4"),
             proc={2: ("Hotspot search", "Within 5 km of the origin, 12 h before to 48 h after", "Section 4.7"),
                   3: ("Comparison", "Share detected, lead time and distance; chance by time shift", "Section 4.7")},
             res=("Cameras vs satellites", "Timeliness, share of fires detected and location",
                  results(["tab_firms"], ["fig_firms"]))),
        dict(data=("Terrain, housing, ignitions", "64 m terrain; 2020 Census blocks; 1,118 WFIGS ignitions",
                   "Section 3.4"),
             proc={0: ("Plume viewsheds", "Line of sight from each tower; $R$ and $h$ from filmed fires", "Section 4.8"),
                   1: ("Coverage", "Ignitions seen and locatable by networks N1–N3", "Section 4.8"),
                   2: ("Camera siting", "Maximal covering location problem, greedy and exact", "Section 4.8 · Eq. (4)"),
                   3: ("Risk-weighted siting", "Ignition likelihood × housing; hold-out 2016–18 to 2019–21",
                       "Section 4.9 · Eq. (5)")},
             res=("Coverage and siting", "Coverage gaps, added towers and risk weighting",
                  results(["tab_coverage", "tab_risk"], ["fig_coverage", "fig_risk"]))),
    ]

    x_slot = [X_DATA + W_DATA + GAP + i * (W_BOX + GAP) for i in range(4)]
    x_res = x_slot[3] + W_BOX + GAP
    assert abs(x_res + W_RES - W) < 0.01, x_res + W_RES
    H = HEAD_H + 4 * LANE_H + 3 * LANE_GAP + KEY_H
    lane_top = [H - HEAD_H - i * (LANE_H + LANE_GAP) for i in range(4)]

    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.set_axis_off()

    # column headings
    for x0, w, lab in ((X_DATA, W_DATA, "Data (Section 3)"), (x_slot[0], x_slot[3] + W_BOX - x_slot[0], "Methods (Section 4)"),
                       (x_res, W_RES, "Results (Section 5)")):
        ax.text(x0 + w / 2, H - HEAD_H / 2, lab, ha="center", va="center", fontsize=T_SIZE, fontweight="bold", color=INK)
        ax.plot([x0, x0 + w], [H - HEAD_H + 0.6] * 2, color=INK2, lw=0.6)

    boxes = {}  # (lane, key) -> (x0, y0, w, h)

    def box(lane, key, x0, w, kind, text):
        color, tint = LANES[lane][0], LANES[lane][1]
        y0 = lane_top[lane] - (LANE_H + BOX_H) / 2
        if kind == "data":
            patch = FancyBboxPatch((x0, y0), w, BOX_H, boxstyle="round,pad=0,rounding_size=1.2", fc="#e9ecef", ec="none")
        elif kind == "proc":
            patch = Rectangle((x0, y0), w, BOX_H, fc="white", ec=color, lw=0.9)
        else:
            patch = FancyBboxPatch((x0, y0), w, BOX_H, boxstyle="round,pad=0,rounding_size=1.2", fc=tint, ec=color, lw=1.2)
        patch.set_zorder(3)
        ax.add_patch(patch)
        title, body, ref = text
        inner = w - 2.4
        tl = wrap(title, inner, T_SIZE, bold=True)
        bl = wrap(body, inner, B_SIZE)
        rl = wrap(ref, inner, R_SIZE)
        assert len(tl) + len(bl) + len(rl) <= 6, (title, tl, bl, rl)
        lh = lambda s: s * 1.22 / 72 * 25.4  # noqa: E731  line height in mm
        total = len(tl) * lh(T_SIZE) + len(bl) * lh(B_SIZE) + len(rl) * lh(R_SIZE) + 0.8
        assert total <= BOX_H - 1.2, (title, total)
        y = y0 + BOX_H / 2 + total / 2
        for s, size, weight, col in ([(s, T_SIZE, "bold", INK) for s in tl] + [(s, B_SIZE, "normal", INK) for s in bl]):
            ax.text(x0 + 1.2, y, s, ha="left", va="top", fontsize=size, fontweight=weight, color=col, zorder=4)
            y -= lh(size)
        y -= 0.8
        for s in rl:
            ax.text(x0 + 1.2, y, s, ha="left", va="top", fontsize=R_SIZE, color=INK2, zorder=4, style="italic")
            y -= lh(R_SIZE)
        boxes[(lane, key)] = (x0, y0, w, BOX_H)

    for i, (color, tint, rq, name) in enumerate(LANES):
        top = lane_top[i]
        ax.add_patch(FancyBboxPatch((0, top - LANE_H), W, LANE_H, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=tint, ec="none", zorder=0))
        ax.add_patch(FancyBboxPatch((0, top - LANE_H), STRIP - 1.0, LANE_H, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc=color, ec="none", zorder=1))
        ax.text((STRIP - 1.0) / 2, top - LANE_H / 2, f"{rq}\n{name}", ha="center", va="center", rotation=90,
                fontsize=6.5, fontweight="bold", color="white", linespacing=1.15, zorder=2)
        c = content[i]
        box(i, "data", X_DATA, W_DATA, "data", c["data"])
        for slot, txt in c["proc"].items():
            box(i, slot, x_slot[slot], W_BOX, "proc", txt)
        box(i, "res", x_res, W_RES, "res", c["res"])

    def right(b):
        x0, y0, w, h = b
        return (x0 + w, y0 + h / 2)

    def left(b):
        x0, y0, w, h = b
        return (x0, y0 + h / 2)

    def arrow(points, color=INK2, lw=0.9, halo=False):
        p = FancyArrowPatch(path=MPath(points), arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                            shrinkA=0, shrinkB=0, zorder=5, joinstyle="miter", capstyle="butt")
        if halo:
            p.set_path_effects([pe.Stroke(linewidth=lw + 2.6, foreground="white"), pe.Normal()])
        ax.add_patch(p)

    # within-lane flow: data -> first method -> ... -> result (straight, left to right)
    for i in range(4):
        keys = ["data"] + sorted(content[i]["proc"]) + ["res"]
        for k0, k1 in zip(keys[:-1], keys[1:]):
            p0, p1 = right(boxes[(i, k0)]), left(boxes[(i, k1)])
            arrow([p0, (p1[0] - 0.3, p1[1])], color=INK)

    # between lanes
    gap_y = lambda i: lane_top[i] - LANE_H - LANE_GAP / 2  # noqa: E731  middle of the gap below lane i
    bot = lambda b, f=0.5: (b[0] + f * b[2], b[1])  # noqa: E731
    top = lambda b, f=0.5: (b[0] + f * b[2], b[1] + b[3])  # noqa: E731
    # (1) out-of-fold detector boxes (evaluation designs) -> bearings
    s, t = bot(boxes[(0, 1)]), top(boxes[(1, 0)], 0.62)
    arrow([s, (s[0], gap_y(0)), (t[0], gap_y(0)), (t[0], t[1] + 0.3)], color=BLUE, lw=1.0)
    ax.text(s[0] + 1.5, gap_y(0) + 0.5, "out-of-fold detector boxes", ha="left", va="bottom",
            fontsize=6, color=BLUE, style="italic", zorder=6)
    # (2) validated fires -> hotspot search; calibrated camera fixes -> comparison
    for k in (2, 3):
        s, t = bot(boxes[(1, k)]), top(boxes[(2, k)])
        arrow([s, (t[0], t[1] + 0.3)], color=ORANGE, lw=1.0)
    ax.text(bot(boxes[(1, 2)])[0] + 1.0, gap_y(1) + 0.4, "matched fires", ha="left", va="center", fontsize=6,
            color=ORANGE, style="italic", zorder=6)
    ax.text(bot(boxes[(1, 3)])[0] + 1.0, gap_y(1) + 0.4, "camera fixes", ha="left", va="center", fontsize=6,
            color=ORANGE, style="italic", zorder=6)
    # (3) fires recorded by the cameras -> viewshed calibration (crosses lane 3, drawn with a halo)
    s = bot(boxes[(1, 2)], 0.15)
    t = top(boxes[(3, 0)], 0.5)
    arrow([s, (s[0], gap_y(1) - 0.9), (t[0], gap_y(1) - 0.9), (t[0], t[1] + 0.3)], color=ORANGE, lw=1.0, halo=True)
    ax.text(t[0] + 1.0, lane_top[2] - LANE_H - 0.6, "R and h", ha="left", va="top", fontsize=6, color=ORANGE,
            style="italic", zorder=6)

    # key
    ky = KEY_H / 2
    kx = X_DATA
    for kind, lab in (("data", "Data"), ("proc", "Method"), ("res", "Result")):
        if kind == "data":
            ax.add_patch(FancyBboxPatch((kx, ky - 1.6), 6, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc="#e9ecef",
                                        ec="none"))
        elif kind == "proc":
            ax.add_patch(Rectangle((kx, ky - 1.6), 6, 3.2, fc="white", ec=INK2, lw=0.9))
        else:
            ax.add_patch(FancyBboxPatch((kx, ky - 1.6), 6, 3.2, boxstyle="round,pad=0,rounding_size=0.6", fc="#eff1f3",
                                        ec=INK2, lw=1.2))
        ax.text(kx + 7.5, ky, lab, ha="left", va="center", fontsize=6.5, color=INK)
        kx += 8.5 + width_mm(lab, 6.5) + 6.0
    arrow([(kx, ky), (kx + 7, ky)], color=INK)
    ax.text(kx + 8.5, ky, "Flow within a lane", ha="left", va="center", fontsize=6.5, color=INK)
    kx += 8.5 + width_mm("Flow within a lane", 6.5) + 6.0
    arrow([(kx, ky), (kx + 7, ky)], color=ORANGE, lw=1.0)
    ax.text(kx + 8.5, ky, "Output used in another lane", ha="left", va="center", fontsize=6.5, color=INK)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "fig_flowchart")


if __name__ == "__main__":
    main()
