"""Video inventory: scan a folder of videos -> CSV of technical metadata plus columns to fill in.

    python -m bjjvision.inventory D:/rolls -o data/inventory.csv

Uses ffprobe (part of ffmpeg). Re-running merges into an existing CSV: technical columns are
refreshed, hand-filled columns (athlete, permission, ...) are kept, and files that disappeared
stay in the CSV with missing=True so their notes are not lost.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
TECH_COLS = ["duration_s", "fps", "width", "height", "codec", "size_mb"]
MANUAL_COLS = ["athlete", "opponent", "gi_nogi", "camera_angle", "permission", "notes"]
COLUMNS = ["file", *TECH_COLS, *MANUAL_COLS, "missing"]


def probe(path: Path, ffprobe: str = "ffprobe") -> dict:
    """Technical metadata of one video. Raises RuntimeError if ffprobe cannot read it."""
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate,r_frame_rate:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or f"ffprobe exit code {out.returncode}")
    info = json.loads(out.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        raise RuntimeError("no video stream")
    s = streams[0]
    return {
        "duration_s": round(float(info.get("format", {}).get("duration", "nan")), 2),
        "fps": _rate(s.get("avg_frame_rate")) or _rate(s.get("r_frame_rate")),
        "width": s.get("width"),
        "height": s.get("height"),
        "codec": s.get("codec_name"),
        "size_mb": round(path.stat().st_size / 1e6, 1),
    }


def _rate(text):
    """'30000/1001' -> 29.97; '0/0' or None -> None."""
    try:
        num, den = (float(x) for x in str(text).split("/"))
        return round(num / den, 2) if den else None
    except ValueError:
        return None


def scan(folder: Path, probe_fn=probe) -> pd.DataFrame:
    """One row per readable video under folder (recursive). Unreadable files are skipped."""
    rows = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTS):
        try:
            rows.append({"file": path.relative_to(folder).as_posix(), **probe_fn(path)})
        except (RuntimeError, OSError, ValueError) as e:
            print(f"warning: skipped {path}: {e}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["file", *TECH_COLS])


def merge(scanned: pd.DataFrame, existing: pd.DataFrame | None) -> pd.DataFrame:
    """Fresh technical columns from scanned, hand-filled columns from existing."""
    if existing is None or existing.empty:
        out = scanned.copy()
        for c in MANUAL_COLS:
            out[c] = ""
    else:
        manual = existing.reindex(columns=["file", *MANUAL_COLS])
        out = scanned.merge(manual, on="file", how="left")
        gone = existing[~existing["file"].isin(scanned["file"])]
        out = pd.concat([out, gone.reindex(columns=["file", *TECH_COLS, *MANUAL_COLS])],
                        ignore_index=True)
    out["missing"] = ~out["file"].isin(scanned["file"])
    out[MANUAL_COLS] = out[MANUAL_COLS].fillna("")
    return out[COLUMNS].sort_values("file").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path, help="folder with videos (searched recursively)")
    ap.add_argument("-o", "--out", type=Path, default=Path("data/inventory.csv"))
    ap.add_argument("--ffprobe", default="ffprobe", help="path to ffprobe if not on PATH")
    args = ap.parse_args(argv)

    if shutil.which(args.ffprobe) is None:
        sys.exit(f"ffprobe not found ({args.ffprobe}). Install ffmpeg or pass --ffprobe.")
    if not args.folder.is_dir():
        sys.exit(f"not a folder: {args.folder}")

    scanned = scan(args.folder, lambda p: probe(p, args.ffprobe))
    existing = pd.read_csv(args.out, dtype=str, keep_default_na=False) if args.out.exists() \
        else None
    table = merge(scanned, existing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    hours = pd.to_numeric(table.loc[~table["missing"], "duration_s"]).sum() / 3600
    print(f"{len(scanned)} videos, {hours:.1f} h -> {args.out}"
          f" ({int(table['missing'].sum())} listed but missing)")


if __name__ == "__main__":
    main()
