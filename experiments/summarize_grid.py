"""Summarise a hyper-parameter grid of run_image_experiment.ps1 runs.

Usage: python summarize_grid.py <experiments_dir> <prefix>

Reads every <experiments_dir>/<prefix>*/ folder that holds
  best_conf.csv                 (val-tuned threshold + val P/R/F1, from compute_scores.py)
  results_test.csv              (test P/R/F1 at that threshold)
  results_test_<source>.csv     (the same per camera network)
and writes grid_<prefix>.csv / grid_<prefix>.md next to the runs.

Paper protocol: the configuration (epochs x batch size) is chosen on VALIDATION F1; the test
numbers of that run are the ones to report. Test numbers of the other runs are listed for
completeness only and must not be used for selection.
"""
import re
import sys
from pathlib import Path

import pandas as pd

SOURCES = ["hpwren", "awf", "pyronear", "chile", "adf"]
PAPER = "Paper (YOLOv8s trained on PyroNear2025-I only, its test split): P 0.736 / R 0.637 / F1 0.683 at tau 0.11"


def read_one(path: Path):
    return pd.read_csv(path).iloc[0] if path.exists() and path.stat().st_size else None


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def main():
    exp, prefix = Path(sys.argv[1]), sys.argv[2]
    rows = []
    for d in sorted(p for p in exp.glob(prefix + "*") if p.is_dir()):
        val, test = read_one(d / "best_conf.csv"), read_one(d / "results_test.csv")
        if test is None:
            print(f"skip {d.name}: no results_test.csv (run unfinished?)")
            continue
        m = re.search(r"_e(\d+)_b(\d+)$", d.name)
        row = {
            "run": d.name,
            "epochs": int(m.group(1)) if m else None,
            "batch": int(m.group(2)) if m else None,
            "tau": float(test["Confidence Threshold"]),
            "val_P": float(val["val_precision"]) if val is not None and "val_precision" in val else float("nan"),
            "val_R": float(val["val_recall"]) if val is not None and "val_recall" in val else float("nan"),
            "val_F1": float(val["val_f1"]) if val is not None and "val_f1" in val else float("nan"),
            "test_P": float(test["Precision"]), "test_R": float(test["Recall"]), "test_F1": float(test["F1 Score"]),
            "TP": int(test["TP"]), "FP": int(test["FP"]), "FN": int(test["FN"]),
        }
        for s in SOURCES:
            r = read_one(d / f"results_test_{s}.csv")
            row[f"F1_{s}"] = float(r["F1 Score"]) if r is not None else float("nan")
        rows.append(row)
    if not rows:
        sys.exit(f"No finished runs found for prefix {prefix!r} in {exp}")
    df = pd.DataFrame(rows).sort_values(["batch", "epochs"], na_position="last").reset_index(drop=True)
    best = df["val_F1"].idxmax() if df["val_F1"].notna().any() else None
    df["selected_on_val"] = ["<-- best val F1" if i == best else "" for i in df.index]
    df.to_csv(exp / f"grid_{prefix}.csv", index=False)

    main_cols = ["run", "epochs", "batch", "tau", "val_F1", "test_P", "test_R", "test_F1", "TP", "FP", "FN", "selected_on_val"]
    src_cols = ["run"] + [f"F1_{s}" for s in SOURCES]
    md = ["# Grid summary: " + prefix, "",
          "Selection = best **validation** F1 (paper protocol). Metric = paper's (IoU > 0.1, pooled P/R/F1) at the val-tuned threshold tau.", "",
          md_table(df[main_cols]), "", "Test F1 per camera network:", "", md_table(df[src_cols]), "", PAPER,
          "Caveat: our Drive copy has val/test swapped vs the paper's Table 1 and 471 extra background images, so the test sets are not identical."]
    (exp / f"grid_{prefix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
