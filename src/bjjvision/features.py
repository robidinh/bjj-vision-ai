"""Stage 2: keypoints -> one feature row per frame.

    python -m bjjvision.features data/clip_keypoints.csv

The two largest people in a frame are taken as the athletes (drops referee and
spectators) and ordered A/B by track ID. Coordinates are centred on the pair and
scaled by their size, so features do not depend on camera distance or position.
Low-confidence keypoints become NaN; the classifier handles NaN natively.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import KEYPOINTS, KP_MIN_CONF, SIDES, SUB_SIDES

_IDX = {k: i for i, k in enumerate(KEYPOINTS)}
_NAN2 = np.array([np.nan, np.nan])


def _athlete(row):
    xy = np.array([[row[f"{k}_x"], row[f"{k}_y"]] for k in KEYPOINTS], dtype=float)
    conf = np.array([row[f"{k}_c"] for k in KEYPOINTS], dtype=float)
    xy[conf < KP_MIN_CONF] = np.nan  # a missing confidence (NaN) keeps the point
    ok = ~np.isnan(xy[:, 0])
    if ok.sum() < 2:  # too few keypoints: fall back to the detector box
        return xy, np.array([row["x1"], row["y1"], row["x2"], row["y2"]], dtype=float)
    # box = keypoint extent, so features match datasets without detector boxes (ViCoS)
    lo, hi = xy[ok].min(axis=0), xy[ok].max(axis=0)
    return xy, np.array([lo[0], lo[1], hi[0], hi[1]])


def _mid(xy, a, b):
    pts = xy[[_IDX[a], _IDX[b]]]
    ok = ~np.isnan(pts[:, 0])
    return pts[ok].mean(axis=0) if ok.any() else _NAN2


def _iou(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0])
    h = min(p[3], q[3]) - max(p[1], q[1])
    inter = max(w, 0) * max(h, 0)
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / union if union > 0 else 0.0


def _pair_features(a, b):
    (xy_a, box_a), (xy_b, box_b) = a, b
    centre = lambda bx: np.array([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2])  # noqa: E731
    area = lambda bx: (bx[2] - bx[0]) * (bx[3] - bx[1])  # noqa: E731
    origin = (centre(box_a) + centre(box_b)) / 2
    scale = np.sqrt((area(box_a) + area(box_b)) / 2) or 1.0

    f, mids = {}, {}
    for p, xy, box in (("a", xy_a, box_a), ("b", xy_b, box_b)):
        n = (xy - origin) / scale
        for i, k in enumerate(KEYPOINTS):
            f[f"{p}_{k}_x"], f[f"{p}_{k}_y"] = n[i]
        sho, hip = _mid(n, "l_sho", "r_sho"), _mid(n, "l_hip", "r_hip")
        v = hip - sho
        # 0 = upright, pi/2 = horizontal, pi = inverted (image y points down)
        f[f"{p}_torso_angle"] = np.arctan2(abs(v[0]), v[1])
        f[f"{p}_aspect"] = (box[2] - box[0]) / max(box[3] - box[1], 1e-6)
        mids[p] = (sho, hip, n[_IDX["nose"]])

    (sho_a, hip_a, head_a), (sho_b, hip_b, head_b) = mids["a"], mids["b"]
    f["rel_hip_dist"] = np.linalg.norm(hip_a - hip_b)
    f["rel_sho_dist"] = np.linalg.norm(sho_a - sho_b)
    f["rel_hip_dy"] = hip_a[1] - hip_b[1]  # negative: A's hips are higher in the image
    f["rel_a_head_b_hip"] = np.linalg.norm(head_a - hip_b)
    f["rel_b_head_a_hip"] = np.linalg.norm(head_b - hip_a)
    f["rel_iou"] = _iou(box_a, box_b)
    return f


def build_features(kp):
    """Keypoints DataFrame -> feature DataFrame. Frames with fewer than 2 people are skipped."""
    rows = []
    if kp.empty:
        return pd.DataFrame(rows)
    kp = kp.assign(_area=(kp.x2 - kp.x1) * (kp.y2 - kp.y1))
    for frame, g in kp.groupby("frame", sort=True):
        if len(g) < 2:
            continue
        ra, rb = g.nlargest(2, "_area").sort_values("track_id").to_dict("records")
        f = {"frame": frame, "t": ra["t"], "track_a": ra["track_id"], "track_b": rb["track_id"]}
        f.update(_pair_features(_athlete(ra), _athlete(rb)))
        rows.append(f)
    return pd.DataFrame(rows)


def feature_columns(df):
    """Model input columns, in a stable order."""
    return [c for c in df.columns if c.startswith(("a_", "b_", "rel_"))]


def swap_label(label):
    """Label seen from the other athlete: mount_top <-> mount_bottom,
    armbar_attack <-> armbar_defend; standing and none unchanged."""
    for x, y in (SIDES, SUB_SIDES):
        for a, b in ((x, y), (y, x)):
            if label.endswith("_" + a):
                return label[: -len(a)] + b
    return label


def swap_athletes(df):
    """Same frames with A and B exchanged (labels flipped too, if present). Used as training
    augmentation, because which athlete gets called A is arbitrary."""
    ren = {"track_a": "track_b", "track_b": "track_a",
           "rel_a_head_b_hip": "rel_b_head_a_hip", "rel_b_head_a_hip": "rel_a_head_b_hip"}
    for c in df.columns:
        if c.startswith("a_"):
            ren[c] = "b_" + c[2:]
        elif c.startswith("b_"):
            ren[c] = "a_" + c[2:]
    out = df.rename(columns=ren)[list(df.columns)].copy()
    out["rel_hip_dy"] = -out["rel_hip_dy"]
    for col in ("label", "submission"):
        if col in out:
            out[col] = out[col].map(swap_label)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("keypoints_csv")
    args = ap.parse_args()
    src = Path(args.keypoints_csv)
    feats = build_features(pd.read_csv(src))
    out = src.with_name(src.stem.replace("_keypoints", "") + "_features.csv")
    feats.to_csv(out, index=False)
    print(f"{len(feats)} frames, {len(feature_columns(feats))} features -> {out}")


if __name__ == "__main__":
    main()
