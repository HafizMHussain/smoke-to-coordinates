"""Step 4f: evaluate YOLO alone vs YOLO + CNN-LSTM on the video clips (PyroNear2025-V), with the repo's frame rule.

Per frame (repo rule, src/videos/eval/utils/file_processor.py): a frame is "detected" if
  YOLO alone      the detector has a box with conf >= tau
  YOLO + LSTM     a detector box (conf >= 0.01, the paper's frozen tau_d) has an LSTM probability >= tau
Frames before the clip's ignition: detected = FP, else TN; at or after ignition: detected = TP, else FN.

Main test bed = the HPWREN clips: continuous videos at 1 frame/min with ~40 frames before ignition, so false alarms
before ignition and the time to detection can be measured. Most other clips start with smoke already visible (no
pre-ignition frame): there, flagging every frame scores best, so those clips are reported apart and not used to tune.
Thresholds are chosen on the val HPWREN clips and applied unchanged to test:
  - best pooled frame F1;
  - matched false-alarm rate: the lowest threshold whose pre-ignition false-alarm rate (share of pre-ignition frames
    flagged) is <= 1, 2, 5, 10 % on val. This compares the two methods at the same false-alarm budget.
  - fixed settings for reference: YOLO tau 0.06 (the image model's val tau), 0.20 (repo README), LSTM 0.5 (repo).
Metrics: pooled frame P/R/F1; the repo's macro P/R/F1 (mean over clips whose P is defined: clips without any
detection are left out, which hides missed fires); fire clips detected; pre-ignition false-alarm rate; delay =
ignition -> first detected frame at or after ignition (minutes; mean and median over detected fires; the repo
floors to whole minutes).
Outputs: <out>/video_results.md, video_results.csv, video_curves.csv (threshold sweeps), video_clips_test.csv
Usage: python -I experiments/video/eval_video.py --frames experiments/video/frames.csv --dets experiments/video/dets_e50.csv
         --feat experiments/video/features --lstm experiments/video/lstm_e50 --out experiments/video/results_e50
"""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vidlib import load_clips, load_dets  # noqa: E402

PAPER = {"YOLO alone": dict(P=0.805, R=0.775, F1=0.790, delay=1.76),
         "YOLO + CNN-LSTM": dict(P=0.793, R=0.853, F1=0.822, delay=1.17)}  # arXiv:2402.05349v3, Tables 4 and 6
GRID = [round(0.01 * i, 2) for i in range(1, 100)]
FA_TARGETS = [0.01, 0.02, 0.05, 0.10]
NAMES = {"yolo": "YOLO alone", "lstm": "YOLO + CNN-LSTM"}


def frame_scores(clips, dets, samples, probs):
    """-> {rel_path: {'yolo': max conf, 'lstm': max LSTM prob}}"""
    lstm = defaultdict(float)
    for r, p in zip(samples, probs):
        lstm[r["path"]] = max(lstm[r["path"]], p)
    return {rel: dict(yolo=max((b[4] for b in dets.get(rel, ())), default=0.0), lstm=lstm.get(rel, 0.0))
            for c in clips.values() for _, rel, _ in c["frames"]}


def clip_stats(c, score, tau):
    tp = fp = fn = tn = 0
    delay = None
    for t, rel, _ in c["frames"]:
        d = score[rel] >= tau
        if c["ignition"] is not None and t >= c["ignition"]:
            tp += d
            fn += not d
            if d and delay is None:
                delay = (t - c["ignition"]).total_seconds() / 60
        else:
            fp += d
            tn += not d
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = (2 * p * r / (p + r) if p + r else 0.0) if p is not None and r is not None else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, P=p, R=r, F1=f, delay=delay, fire=c["ignition"] is not None)


def summarise(stats):
    v = [s for s in stats if s["P"] is not None]

    def mean_of(k):
        xs = [s[k] for s in v if s[k] is not None]
        return statistics.mean(xs) if xs else math.nan

    tp, fp, fn, tn = (sum(s[k] for s in stats) for k in ("tp", "fp", "fn", "tn"))
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    fire = [s for s in stats if s["fire"]]
    d = [s["delay"] for s in fire if s["delay"] is not None]
    return dict(n_clips=len(stats), n_fire=len(fire), P=P, R=R, F1=2 * P * R / (P + R) if P + R else 0.0,
                macro_P=mean_of("P"), macro_R=mean_of("R"), macro_F1=mean_of("F1"), tp=tp, fp=fp, fn=fn, tn=tn,
                fa=fp / (fp + tn) if fp + tn else math.nan, fire_detected=len(d),
                nofire_alarm=sum(s["fp"] > 0 for s in stats if not s["fire"]), n_nofire=len(stats) - len(fire),
                delay_mean=statistics.mean(d) if d else math.nan, delay_median=statistics.median(d) if d else math.nan,
                delay_floor_mean=statistics.mean(math.floor(x) for x in d) if d else math.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--feat", required=True)
    ap.add_argument("--lstm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau_image", type=float, default=0.06, help="the image model's val-tuned tau")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dets = load_dets(a.dets)
    clips, fs = {}, {}
    for split in ("val", "test"):
        clips[split] = load_clips(a.frames, splits=(split,))
        with open(Path(a.feat) / f"samples_{split}.csv", encoding="utf-8") as fh:
            samples = list(csv.DictReader(fh))
        with open(Path(a.lstm) / f"scores_{split}.csv", encoding="utf-8") as fh:
            probs = [float(r["p"]) for r in csv.DictReader(fh)]
        assert len(samples) == len(probs), split
        fs[split] = frame_scores(clips[split], dets, samples, probs)
    groups = {"HPWREN": lambda c: c["source"] == "hpwren", "other networks": lambda c: c["source"] != "hpwren",
              "all clips": lambda c: True}

    cache = {}

    def S(split, group, m, tau):
        key = (split, group, m, tau)
        if key not in cache:
            sc = {rel: v[m] for rel, v in fs[split].items()}
            cache[key] = summarise([clip_stats(c, sc, tau) for c in clips[split].values() if groups[group](c)])
        return cache[key]

    # operating points, chosen on val HPWREN
    ops = []
    for m in ("yolo", "lstm"):
        best = max(GRID, key=lambda t: (S("val", "HPWREN", m, t)["F1"], -t))
        ops.append((m, best, "best val F1"))
        for fa in FA_TARGETS:
            ok = [t for t in GRID if S("val", "HPWREN", m, t)["fa"] <= fa]
            if ok:
                ops.append((m, min(ok), f"val FA <= {fa:.0%}"))
    ops += [("yolo", a.tau_image, "image model tau"), ("yolo", 0.20, "repo README"), ("lstm", 0.5, "repo 0.5")]

    rows = []
    for split in ("val", "test"):
        for g in groups:
            for m, tau, how in ops:
                rows.append(dict(split=split, group=g, method=NAMES[m], tau=tau, chosen_by=how, **S(split, g, m, tau)))
    with open(out / "video_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "video_curves.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "group", "method", "tau", "fa", "R", "P", "F1", "fire_detected", "n_fire", "delay_mean",
                    "delay_median"])
        for split in ("val", "test"):
            for m in ("yolo", "lstm"):
                for t in GRID:
                    s = S(split, "HPWREN", m, t)
                    w.writerow([split, "HPWREN", NAMES[m], t, s["fa"], s["R"], s["P"], s["F1"], s["fire_detected"],
                                s["n_fire"], s["delay_mean"], s["delay_median"]])
    with open(out / "video_clips_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "source", "n_frames", "ignition", "method", "tau", "chosen_by", "tp", "fp", "fn", "tn",
                    "delay_min"])
        for m, tau, how in ops:
            sc = {rel: v[m] for rel, v in fs["test"].items()}
            for cid, c in sorted(clips["test"].items()):
                s = clip_stats(c, sc, tau)
                w.writerow([cid, c["source"], len(c["frames"]), c["ignition"] or "", NAMES[m], tau, how, s["tp"],
                            s["fp"], s["fn"], s["tn"], "" if s["delay"] is None else f"{s['delay']:.2f}"])

    def f(x, n=3):
        return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"

    head = ("| method | τ | chosen by | pre-ignition FA rate | pooled P | R | **F1** | repo macro P | R | F1 | "
            "TP/FP/FN/TN | fires detected | delay mean / median, min | repo delay |")
    lines = ["# Video: YOLO alone vs YOLO + CNN-LSTM (PyroNear2025-V)\n",
             f"Detector boxes `{Path(a.dets).name}`, LSTM `{a.lstm}`. Definitions: docstring of eval_video.py. "
             "Thresholds are chosen on the val HPWREN clips.\n"]
    for split in ("test", "val"):
        for g in groups:
            sub = [r for r in rows if r["split"] == split and r["group"] == g]
            lines += [f"## {split}, {g} ({sub[0]['n_clips']} clips, {sub[0]['n_fire']} with fire)\n", head,
                      "|" + "---|" * 14]
            for r in sub:
                lines.append(f"| {r['method']} | {r['tau']} | {r['chosen_by']} | {f(r['fa'])} | {f(r['P'])} | "
                             f"{f(r['R'])} | **{f(r['F1'])}** | {f(r['macro_P'])} | {f(r['macro_R'])} | "
                             f"{f(r['macro_F1'])} | {r['tp']}/{r['fp']}/{r['fn']}/{r['tn']} | "
                             f"{r['fire_detected']}/{r['n_fire']} | {f(r['delay_mean'], 2)} / {f(r['delay_median'], 2)} | "
                             f"{f(r['delay_floor_mean'], 2)} |")
            lines.append("")
    lines.append("Paper (arXiv:2402.05349v3, Tables 4 and 6; 64 test videos, repo macro metric): " +
                 "; ".join(f"{k} P {v['P']} / R {v['R']} / F1 {v['F1']}, mean delay {v['delay']} min"
                           for k, v in PAPER.items()))
    (out / "video_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out / 'video_results.md'}")


if __name__ == "__main__":
    main()
