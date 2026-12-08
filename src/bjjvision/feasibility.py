"""Week 1 go/no-go: is pose + tracking good enough to build on?

    python -m bjjvision.feasibility data/week1/*_keypoints.csv

Reads stitched keypoints CSVs from bjjvision.pose_track (one per clip) and prints one row per
clip plus an overall verdict against the gates below. Interpolated athlete-frames do not count
as detected. "ID swaps" are frames where an athlete takes over a raw tracker ID the other
athlete held before: a proxy, so also watch the review video. RTMO has no tracker IDs, so
swaps are not measured for it (shown as NaN).
"""
import argparse
from pathlib import Path

import pandas as pd

GATES = {"both_detected": 0.85, "id_swaps_per_min": 3.0, "kp_conf": 0.5}


def _sampled_frames(df):
    """Frames sampled by pose_track, including ones where nobody was found."""
    frames = pd.Series(sorted(df["frame"].unique()))
    if len(frames) < 2:
        return len(frames)
    step = int(frames.diff().dropna().mode().iloc[0])
    return int((frames.iloc[-1] - frames.iloc[0]) // step + 1)


def _swaps(df):
    """Times an athlete picks up a raw track ID that belonged to the other athlete."""
    real = df[df["raw_track_id"] >= 0].sort_values("frame")
    if real.empty or real["raw_track_id"].nunique() > 0.5 * real["frame"].nunique():
        return float("nan")  # one ID per detection (RTMO): nothing to measure
    owner, swaps = {}, 0
    for athlete, raw in zip(real["track_id"], real["raw_track_id"]):
        if owner.get(raw, athlete) != athlete:
            swaps += 1
        owner[raw] = athlete
    return swaps


def clip_metrics(df):
    conf_cols = [c for c in df.columns if c.endswith("_c")]
    real = df[~df["interp"].astype(bool)] if "interp" in df else df
    per_frame = real.groupby("frame")["track_id"].nunique()
    sampled = _sampled_frames(df)
    minutes = (df["t"].max() - df["t"].min()) / 60 or float("nan")
    with_interp = df.groupby("frame")["track_id"].nunique()
    return {
        "minutes": round(minutes, 2),
        "both_detected": (per_frame == 2).sum() / sampled if sampled else 0.0,
        "both_incl_interp": (with_interp == 2).sum() / sampled if sampled else 0.0,
        "id_swaps_per_min": _swaps(df) / minutes if "raw_track_id" in df else float("nan"),
        "kp_conf": real[conf_cols].mean().mean(),
    }


def evaluate(paths):
    table = pd.DataFrame({Path(p).name: clip_metrics(pd.read_csv(p)) for p in paths}).T
    passed = pd.DataFrame({
        "both_detected": table["both_detected"] > GATES["both_detected"],
        "id_swaps_per_min": ~(table["id_swaps_per_min"] > GATES["id_swaps_per_min"]),
        "kp_conf": table["kp_conf"] > GATES["kp_conf"],
    })
    table["pass"] = passed.all(axis=1)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("keypoints", nargs="+", help="stitched <clip>_keypoints.csv files")
    args = ap.parse_args(argv)
    table = evaluate(args.keypoints)
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160,
                           "display.max_columns", None):
        print(table)
    print(f"\ngates: both detected > {GATES['both_detected']:.0%}, "
          f"ID swaps <= {GATES['id_swaps_per_min']:g}/min, keypoint conf > {GATES['kp_conf']}")
    verdict = "GO" if table["pass"].all() else "NO-GO"
    print(f"verdict: {verdict} ({int(table['pass'].sum())}/{len(table)} clips pass)")
    return table


if __name__ == "__main__":
    main()
