"""Paper table and figure for the video model (Step 4), from experiments/video/results_e50 (eval_video.py).

Table tab_video: HPWREN test clips; YOLO alone vs YOLO + CNN-LSTM at matched false-alarm rates (thresholds chosen on
the val HPWREN clips) and at the repo's default settings.
Figure fig_video: HPWREN test clips, threshold sweeps: (a) share of post-ignition frames detected and (b) mean time to
detection, both against the pre-ignition false-alarm rate; the val-chosen operating points are marked.
Usage: python -I experiments/video/make_video_outputs.py --res experiments/video/results_e50 --fig_out paper/figures --tab_out paper/tables
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "geo"))
sys.path.insert(0, str(ROOT))
from make_maps import BLUE, GRID, INK, INK2, MM, ORANGE, plt, save  # noqa: E402
from make_paper_tables import write  # noqa: E402

COL = {"YOLO alone": BLUE, "YOLO + CNN-LSTM": ORANGE}
MK = {"YOLO alone": "o", "YOLO + CNN-LSTM": "s"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--fig_out", required=True)
    ap.add_argument("--tab_out", required=True)
    a = ap.parse_args()
    res = Path(a.res)
    with open(res / "video_results.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test" and r["group"] == "HPWREN"]
    with open(res / "video_curves.csv", encoding="utf-8") as fh:
        curves = [r for r in csv.DictReader(fh) if r["split"] == "test"]

    # ---- table
    order = ["val FA <= 1%", "val FA <= 2%", "val FA <= 5%", "val FA <= 10%", "repo README", "repo 0.5"]
    label = {"val FA <= 1%": "≤ 1% (val)", "val FA <= 2%": "≤ 2% (val)", "val FA <= 5%": "≤ 5% (val)",
             "val FA <= 10%": "≤ 10% (val)", "repo README": "repo default", "repo 0.5": "repo default"}
    head = ["False-alarm budget", "Method", "τ", "False alarms before ignition (% of frames)", "P", "R", "F1",
            "Fires detected", "Time to detection, min: mean (median)", "Repo macro F1"]
    out_rows = []
    for how in order:
        for r in rows:
            if r["chosen_by"] != how:
                continue
            out_rows.append([label[how], r["method"], r["tau"], f"{100 * float(r['fa']):.1f}", f"{float(r['P']):.3f}",
                             f"{float(r['R']):.3f}", f"{float(r['F1']):.3f}", f"{r['fire_detected']} / {r['n_fire']}",
                             f"{float(r['delay_mean']):.1f} ({float(r['delay_median']):.0f})",
                             f"{float(r['macro_F1']):.3f}"])
    n_clips = rows[0]["n_clips"]
    write(Path(a.tab_out), "tab_video", head, out_rows,
          f"Table 3. Video: single-frame detector alone vs with the temporal CNN-LSTM filter, {n_clips} HPWREN test "
          "videos (1 frame/min, about 40 frames before ignition)",
          notes=["A frame is detected if the detector has a box with confidence ≥ τ (YOLO alone) or if a detector box "
                 "(confidence ≥ 0.01) has an LSTM probability ≥ τ (YOLO + CNN-LSTM). Detections before ignition are "
                 "false alarms; ignition = the first frame with a labelled smoke box. Thresholds are chosen on the "
                 "31 HPWREN validation videos as the lowest τ whose false-alarm rate there stays within the budget, "
                 "then applied unchanged to test; repo defaults: YOLO τ 0.20 (README), LSTM 0.5. P, R and F1 are "
                 "pooled over frames. Time to detection: ignition to the first detected frame at or after ignition, "
                 "over the fires detected. Repo macro F1: the benchmark's per-video average (videos without any "
                 "detection are left out).",
                 "Benchmark paper (64 test videos, repo macro metric): YOLO alone P 0.805 / R 0.775 / F1 0.790, mean "
                 "delay 1.76 min; YOLO + CNN-LSTM P 0.793 / R 0.853 / F1 0.822, 1.17 min."])

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(140 * MM, 58 * MM))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.30, top=0.90, wspace=0.28)
    for m in COL:
        # a parametric curve in threshold order (high tau -> low tau); thresholds with no false alarm at all cannot
        # be drawn on the log axis and are left out
        cs = sorted((r for r in curves if r["method"] == m and r["fa"] not in ("", "nan") and float(r["fa"]) > 0),
                    key=lambda r: -float(r["tau"]))
        x = [float(r["fa"]) * 100 for r in cs]
        axes[0].plot(x, [float(r["R"]) for r in cs], color=COL[m], lw=1.6, label=m, zorder=3)
        d = [(xx, float(r["delay_mean"])) for xx, r in zip(x, cs) if r["delay_mean"] not in ("", "nan")]
        axes[1].plot([p[0] for p in d], [p[1] for p in d], color=COL[m], lw=1.6, zorder=3)
        for r in rows:
            if r["method"] == m and r["chosen_by"].startswith("val FA"):
                fx = max(float(r["fa"]) * 100, 0.1)
                for ax, y in ((axes[0], float(r["R"])), (axes[1], float(r["delay_mean"]))):
                    ax.plot(fx, y, marker=MK[m], ms=4.5, color=COL[m], mec="white", mew=0.6, zorder=4, ls="none")
    for ax, yl, t in ((axes[0], "Post-ignition frames detected (recall)", "(a) detection"),
                      (axes[1], "Mean time to detection (min)", "(b) latency")):
        ax.set_xscale("log")
        ax.set_xlim(0.1, 60)
        ax.set_xticks([0.1, 1, 10, 50])
        ax.set_xticklabels(["0.1", "1", "10", "50"])
        ax.set_xlabel("False alarms before ignition (% of frames)")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left", color=INK, fontweight="bold")
        ax.grid(True, color=GRID, lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, None)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", color=INK2, ls="none", ms=4, mec="white"))
    lab.append("threshold chosen on validation for a 1, 2, 5 or 10% false-alarm budget")
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    out = Path(a.fig_out)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "fig_video")
    print(f"-> {out / 'fig_video.png'}")


if __name__ == "__main__":
    main()
