"""Predict a list of images (a .txt of image paths) with the repo's paper settings (conf 0.01, NMS IoU 0.01, txt + conf).

Thin wrapper around wildfires2025/src/images/eval/run_predicctions.predict_folder (local-fixes branch), so the
prediction settings are exactly those of run_image_experiment.ps1. Output: <out>/<name>/labels/<stem>.txt
Usage: python -I predict_list.py --weights <best.pt> --source <list.txt> --out <folder> --name heldout [--overwrite]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wildfires2025" / "src" / "images" / "eval"))
from run_predicctions import predict_folder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help=".txt file with one image path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    n = sum(1 for ln in Path(a.source).read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"{n} images listed in {a.source}")
    predict_folder(a.weights, a.source, a.out, a.name, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
