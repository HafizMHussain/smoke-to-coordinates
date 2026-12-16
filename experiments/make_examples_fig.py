"""Paper figure: example images of the PyroNear2025 image benchmark, one per camera network / origin, with the
labelled smoke boxes (red), a location label (top left), the camera network (bottom left) and a flag (bottom right).

Images are cropped to 16:9 (HPWREN frames are 1280x853 or 1280x960; the crop keeps every labelled box) and boxes are
moved with the crop. Boxes smaller than --min_box (fraction of the panel) are drawn at that size around their centre
so that they stay visible; the script prints when it does so (say it in the caption).
Flags are simple drawings (Spain: civil flag without the coat of arms).

Image rights: the panels show images from HPWREN, ALERTWildfire, Pyronear, ADF, the Chilean partner, the web and the
benchmark's synthetic set. Check each provider's terms before publishing (see the note printed at the end).
Usage: python -I experiments/make_examples_fig.py --pyro Datasets/datasets-pyro/Pyro25 --out paper/figures
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "geo"))
import matplotlib.pyplot as plt  # noqa: E402  (backend and style set by make_maps)
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from make_maps import MM, save  # noqa: E402

# split, file, location label, network label, flag
PANELS = [
    ("test", "hpwren_figlib_piwmobocX01000_2020_11_27T22_18_09.jpg", "Los Pinos, California, USA", "HPWREN", "us"),
    ("train", "hpwren_figlib_smertcs3mobocX01000_2016_06_04T20_59_08.jpg", "Santa Margarita, California, USA", "HPWREN", "us"),
    ("test", "awf_nvseismolab_geyserpeakX-0098_2019_06_11T14_48_54.jpg", "Geyser Peak, California, USA", "ALERTWildfire", "us"),
    ("test", "pyronear_force-06_cabanelle-327_2024-01-08t11-43-00.jpg", "Cabanelle, Alpes-Maritimes, France", "Pyronear", "fr"),
    ("train", "pyronear_sdis-07_brison-20_2024-06-22t15-23-43.jpg", "Brison, Ardèche, France", "Pyronear", "fr"),
    ("train", "ADF_5993_2023_05_30T18_22_18.jpg", "Mediona, Catalonia, Spain", "ADF", "es"),
    ("train", "chile_ptz_peumo18-02_307_90_2025-04-12T14_33_58.jpg", "Peumo, Chile", "PTZ camera", "cl"),
    ("train", "random_smoke_00000035.jpg", "Web-scraped image", "web", None),
    ("train", "synthetic_0663.jpg", "Synthetic smoke (rendered)", "synthetic", None),
]
RED = "#ff2b1c"


def load(pyro, split, file, aspect=16 / 9):
    im = Image.open(pyro / "images" / split / file).convert("RGB")
    W, H = im.size
    lab = pyro / "labels" / split / (Path(file).stem + ".txt")
    boxes = [tuple(map(float, ln.split()[1:5])) for ln in lab.read_text().splitlines() if ln.strip()] if lab.exists() else []
    Hc = int(round(W / aspect))
    if Hc < H:  # crop rows: centre crop, shifted so every box stays inside
        off = (H - Hc) // 2
        if boxes:
            top = min((y - h / 2) * H for _, y, _, h in boxes)
            bot = max((y + h / 2) * H for _, y, _, h in boxes)
            off = int(min(max(off, bot - Hc + 4), top - 4))
            off = max(0, min(off, H - Hc))
        im = im.crop((0, off, W, off + Hc))
        boxes = [(x, (y * H - off) / Hc, w, h * H / Hc) for x, y, w, h in boxes]
    im = im.resize((1100, int(round(1100 / aspect))), Image.LANCZOS)
    return np.asarray(im), boxes


def flag(ax, code, w_mm, h_panel_mm, w_panel_mm):
    """Draw a small flag in the bottom-right corner of an image axes (axes coordinates)."""
    ratio = 1.9 if code == "us" else 1.5
    fw, fh = w_mm / w_panel_mm, (w_mm / ratio) / h_panel_mm
    x0, y0 = 1 - fw - 0.012, 0.075  # above the providers' text strips at the bottom of the frame
    f = ax.inset_axes([x0, y0, fw, fh])
    f.set_xlim(0, 1)
    f.set_ylim(0, 1)
    f.set_axis_off()
    rect = lambda x, y, w, h, c: f.add_patch(Rectangle((x, y), w, h, fc=c, ec="none"))  # noqa: E731
    if code == "fr":
        for i, c in enumerate(("#0055a4", "#ffffff", "#ef4135")):
            rect(i / 3, 0, 1 / 3, 1, c)
    elif code == "es":
        rect(0, 0, 1, 1, "#aa151b")
        rect(0, 0.25, 1, 0.5, "#f1bf00")
    elif code == "cl":
        rect(0, 0, 1, 0.5, "#d52b1e")
        rect(0, 0.5, 1, 0.5, "#ffffff")
        cw = 0.5 * (w_mm / ratio) / w_mm  # square canton: height of the white band
        rect(0, 0.5, cw, 0.5, "#0039a6")
        f.plot(cw / 2, 0.75, marker="*", ms=2.6, color="white", mec="none")
    elif code == "us":
        for i in range(13):
            rect(0, i / 13, 1, 1 / 13, "#b22234" if i % 2 == 0 else "#ffffff")
        rect(0, 6 / 13, 0.4, 7 / 13, "#3c3b6e")
        for r in range(9):
            k = 6 if r % 2 == 0 else 5
            for j in range(k):
                x = ((2 * j + 1) if k == 6 else (2 * j + 2)) / 12 * 0.4
                f.plot(x, 1 - (r + 1) / 10 * 7 / 13, marker="o", ms=0.35, color="white", mec="none")
    f.add_patch(Rectangle((0, 0), 1, 1, fc="none", ec="#555555", lw=0.3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyro", required=True, help="Pyro25 folder with images/ and labels/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_box", type=float, default=0.035, help="minimum drawn box size, fraction of panel width")
    a = ap.parse_args()
    pyro = Path(a.pyro)

    ncol, gap = 3, 1.2 * MM
    W = 190 * MM
    pw = (W - (ncol - 1) * gap) / ncol
    ph = pw * 9 / 16
    nrow = int(np.ceil(len(PANELS) / ncol))
    H = nrow * ph + (nrow - 1) * gap
    fig = plt.figure(figsize=(W, H))
    enlarged = []
    for i, (split, file, loc, net, code) in enumerate(PANELS):
        r, c = divmod(i, ncol)
        ax = fig.add_axes([c * (pw + gap) / W, 1 - (r + 1) * ph / H - r * gap / H, pw / W, ph / H])
        img, boxes = load(pyro, split, file)
        ax.imshow(img, extent=(0, 1, 0, 1), aspect="auto", interpolation="lanczos")
        for x, y, w, h in boxes:
            mw, mh = a.min_box, a.min_box * 16 / 9
            if w < mw or h < mh:
                enlarged.append(file)
            w, h = max(w, mw), max(h, mh)
            ax.add_patch(Rectangle((x - w / 2, 1 - y - h / 2), w, h, fc="none", ec=RED, lw=1.1, zorder=3))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_axis_off()
        ax.text(0.0, 1.0, f" {loc} ", transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="white",
                fontweight="bold", bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.85), zorder=5)
        ax.text(0.0, 0.875, f" {net} ", transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color="white",
                bbox=dict(boxstyle="square,pad=0.2", fc="black", ec="none", alpha=0.6), zorder=5)
        if code:
            flag(ax, code, 7.5, ph / MM, pw / MM)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "fig_examples")
    print(f"wrote {out / 'fig_examples.png'} ({W / MM:.0f} x {H / MM:.0f} mm)")
    if enlarged:
        print(f"boxes drawn at the minimum size in: {sorted(set(enlarged))}")
    print("image rights to check before publishing: HPWREN, ALERTWildfire (Nevada Seismological Lab / partners; logos "
          "visible), Pyronear, ADF, Chile partner, web-scraped (unknown owner), synthetic (rendered on ALERTWildfire frames)")


if __name__ == "__main__":
    main()
