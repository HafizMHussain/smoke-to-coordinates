"""Step 4a: extract the PyroNear2025 video zip into a new, empty folder (Windows-safe).

- strips the zip's top folder (pyronear2025/), so frames land in <out>/data/{train,val,test}/<sequence>/
- ':' is not allowed in Windows file names (7 Chile gupo sequences have clock times like 14:06:54 in their frame names):
  it is replaced by '_' and every rename is listed in <out>/EXTRACT_INFO.json
- the zip's loose helper scripts (*.py) are NOT extracted (untrusted code, not needed)
- refuses absolute paths and '..'; refuses to write into a non-empty folder unless --resume (then files that already
  exist with the right size are kept)
- some Chile frames have paths longer than Windows' 260 characters: files are written through the \\\\?\\ long-path prefix
Usage: python -I experiments/video/extract_video_zip.py --zip ../pyronear2025-001.zip --out Datasets/pyronear2025 [--resume]
"""
import argparse
import json
import os
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath


def longp(p):
    """Windows extended-length path (no 260-character limit)."""
    s = str(p)
    return "\\\\?\\" + s if os.name == "nt" and not s.startswith("\\\\?\\") else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise SystemExit(f"{out} is not empty (use --resume to continue an interrupted extraction)")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    renamed, skipped, n, kept = [], [], 0, 0
    with zipfile.ZipFile(a.zip) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            parts = p.parts
            if not parts or parts[0] != "pyronear2025" or p.is_absolute() or ".." in parts:
                skipped.append(info.filename)
                continue
            rel = parts[1:]
            if not rel:
                continue
            if info.filename.lower().endswith(".py"):
                skipped.append(info.filename)
                continue
            safe = [s.replace(":", "_") for s in rel]
            if safe != list(rel):
                renamed.append(["/".join(rel), "/".join(safe)])
            dest = out.joinpath(*safe)
            if not os.path.normpath(str(dest)).startswith(str(out)):
                skipped.append(info.filename)
                continue
            if info.is_dir():
                os.makedirs(longp(dest), exist_ok=True)
                continue
            os.makedirs(longp(dest.parent), exist_ok=True)
            if a.resume and os.path.isfile(longp(dest)) and os.path.getsize(longp(dest)) == info.file_size:
                kept += 1
                continue
            with z.open(info) as src, open(longp(dest), "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n += 1
            if n % 10000 == 0:
                print(f"{n} files, {time.time() - t0:.0f} s", flush=True)
    info = dict(zip=str(Path(a.zip).resolve()), files_written=n, files_kept_from_earlier_run=kept,
                renamed_colon=len(renamed), skipped=skipped, seconds=round(time.time() - t0), renamed=renamed)
    (out / "EXTRACT_INFO.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"done: {n} files written + {kept} kept in {time.time() - t0:.0f} s; {len(renamed)} renamed (':' -> '_'); "
          f"{len(skipped)} skipped")


if __name__ == "__main__":
    main()
