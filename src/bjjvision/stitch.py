"""Stage 1b: raw tracks -> exactly two athletes. Keypoints DataFrame -> keypoints DataFrame.

    python -m bjjvision.stitch data/clip_keypoints_raw.csv

The tracker gives a new ID whenever it loses someone, and picks up referees and spectators.
Here the two largest people in the first frame with two detections become athletes 1 and 2
(ordered by track ID). Each later frame's detections are matched to the athletes by how far
their keypoints moved (Hungarian assignment); keeping the tracker's ID makes a match cheaper.
Two detections that are one person seen twice (DUPLICATE_DIST) are never both used.
Gaps up to MAX_GAP_S are filled by linear interpolation (`interp` column).
Output keeps the keypoints CSV contract, with track_id in {1, 2} plus `raw_track_id`
(-1 for interpolated rows) and `interp`.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .config import DUPLICATE_DIST, MAX_GAP_S, STITCH_MAX_DIST, STITCH_SAME_ID_DISCOUNT
from .features import _athlete

_NO_MATCH = 1e6


def _scale(box):
    return max(np.sqrt((box[2] - box[0]) * (box[3] - box[1])), 1.0)


def _dist(xy_a, box_a, xy_b, box_b):
    """Mean keypoint distance in body sizes of a; box centres if too few keypoints overlap."""
    d = np.linalg.norm(xy_a - xy_b, axis=1)
    ok = ~np.isnan(d)
    if ok.sum() < 3:
        ca = np.array([box_a[0] + box_a[2], box_a[1] + box_a[3]]) / 2
        cb = np.array([box_b[0] + box_b[2], box_b[1] + box_b[3]]) / 2
        return np.linalg.norm(ca - cb) / _scale(box_a)
    return d[ok].mean() / _scale(box_a)


def _fill_gaps(rows, grid, max_gap):
    """One athlete's rows -> rows on the frame grid, interpolating gaps of <= max_gap steps."""
    df = pd.DataFrame(rows).set_index("frame").reindex(grid)
    missing = df["track_id"].isna()
    run = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run).transform("sum")
    inside = df["track_id"].ffill().notna() & df["track_id"].bfill().notna()
    fill = missing & inside & (run_len <= max_gap)
    num = df.select_dtypes("number").columns
    df.loc[fill, num] = df[num].interpolate(method="index", limit_area="inside").loc[fill]
    df.loc[fill, "raw_track_id"] = -1
    df["interp"] = fill
    return df[~missing | fill].reset_index()


def _is_duplicate(r1, r2, duplicate_dist=DUPLICATE_DIST):
    return _dist(*_athlete(r1), *_athlete(r2)) < duplicate_dist


def duplicate_share(df, duplicate_dist=DUPLICATE_DIST):
    """Share of two-person frames where both detections look like the same person."""
    pairs = [g.to_dict("records") for _, g in df.groupby("frame") if len(g) == 2]
    if not pairs:
        return 0.0
    return sum(_is_duplicate(a, b, duplicate_dist) for a, b in pairs) / len(pairs)


def stitch_athletes(kp, max_dist=STITCH_MAX_DIST, same_id_discount=STITCH_SAME_ID_DISCOUNT,
                    max_gap_s=MAX_GAP_S, duplicate_dist=DUPLICATE_DIST):
    """Raw keypoints DataFrame -> keypoints of exactly two athletes (track_id 1 and 2)."""
    if kp.empty:
        return kp.assign(raw_track_id=pd.Series(dtype=int), interp=pd.Series(dtype=bool))
    frames = np.sort(kp.frame.unique())
    step = int(np.gcd.reduce(np.diff(frames))) if len(frames) > 1 else 1
    span = kp.frame.max() - kp.frame.min()
    sec_per_frame = (kp.t.max() - kp.t.min()) / span if span else 0.0
    max_gap = int(max_gap_s / (sec_per_frame * step)) if sec_per_frame else 0

    athletes = []  # per athlete: dict(xy, box, raw_id, frame, rows)
    for frame, g in kp.groupby("frame", sort=True):
        recs = g.to_dict("records")
        if not athletes:
            if len(recs) < 2:
                continue
            area = lambda r: (r["x2"] - r["x1"]) * (r["y2"] - r["y1"])  # noqa: E731
            pair = sorted(sorted(recs, key=area)[-2:], key=lambda r: r["track_id"])
            if _is_duplicate(*pair, duplicate_dist):
                continue
            athletes = [{"rows": []} for _ in pair]
            matches = list(enumerate(pair))
        else:
            cands = [_athlete(r) for r in recs]
            cost = np.full((len(athletes), len(recs)), _NO_MATCH)
            for i, a in enumerate(athletes):
                lost_s = (frame - a["frame"]) * sec_per_frame
                for j, (xy, box) in enumerate(cands):
                    c = _dist(a["xy"], a["box"], xy, box)
                    if recs[j]["track_id"] == a["raw_id"]:
                        c *= same_id_discount
                    if c <= max_dist or lost_s > max_gap_s:  # long-lost: re-acquire anywhere
                        cost[i, j] = c
            rows, cols = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < _NO_MATCH]
            (_, j1), (_, j2) = pairs if len(pairs) == 2 else ((0, 0), (0, 0))
            if j1 != j2 and _dist(*cands[j1], *cands[j2]) < duplicate_dist:
                pairs = [min(pairs, key=lambda p: cost[p])]  # one person seen twice: keep best
            matches = [(i, recs[j]) for i, j in pairs]
        for i, r in matches:
            a = athletes[i]
            a["xy"], a["box"] = _athlete(r)
            a["raw_id"], a["frame"] = r["track_id"], frame
            a["rows"].append({**r, "track_id": i + 1, "raw_track_id": r["track_id"]})

    if not athletes:
        return kp.iloc[:0].assign(raw_track_id=pd.Series(dtype=int),
                                  interp=pd.Series(dtype=bool))
    grid = pd.Index(np.arange(frames[0], frames[-1] + 1, step), name="frame")
    out = pd.concat([_fill_gaps(a["rows"], grid, max_gap) for a in athletes if a["rows"]],
                    ignore_index=True)
    out = out.sort_values(["frame", "track_id"], ignore_index=True)
    out[["track_id", "raw_track_id"]] = out[["track_id", "raw_track_id"]].astype(int)
    return out[list(kp.columns) + ["raw_track_id", "interp"]]


def main():
    from .pose_track import quality_summary

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("keypoints_csv", help="raw keypoints from bjjvision.pose_track")
    ap.add_argument("--out", help="default: <clip>_keypoints.csv next to the input")
    args = ap.parse_args()
    src = Path(args.keypoints_csv)
    raw = pd.read_csv(src)
    out = Path(args.out) if args.out else src.with_name(
        src.stem.replace("_keypoints_raw", "").replace("_keypoints", "") + "_keypoints.csv")
    if out.resolve() == src.resolve():
        out = src.with_name(src.stem + "_stitched.csv")
    stitched = stitch_athletes(raw)
    stitched.to_csv(out, index=False)
    # frames with no detections at all are not in the CSV, so this count is a lower bound
    sampled = raw.frame.nunique()
    print("raw tracks:\n" + quality_summary(raw, sampled))
    print("\nafter stitching:\n" + quality_summary(stitched, sampled))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
