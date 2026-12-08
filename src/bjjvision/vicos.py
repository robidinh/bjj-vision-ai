"""ViCoS BJJ dataset -> training features CSV.

    python -m bjjvision.vicos data/vicos/annotations.json

Source: https://www.vicos.si/resources/jiujitsu/ (CC BY-NC-SA 4.0, non-commercial).
Cite: Hudovernik & Skocaj, "Video-Based Detection of Combat Positions and Automatic
Scoring in Jiu-jitsu", MMSports'22.

Each record has an image name (first 2 digits = video), a frame number, a position label
and pose1/pose2 (17 COCO keypoints as [x, y, conf]). pose1 becomes athlete A. Videos are
cameras of 6 sparring sessions; videos whose labels agree on shared frame numbers are
grouped into one session. Each session drills only a few positions (e.g. one is all
back control), so holding out whole sessions would test on positions never trained on.
Instead each session is cut into VICOS_CHUNKS time blocks by frame number, and the block
(across all cameras) is the match_id: a test split never sees the same moment from another
camera, but does see the same two athletes, so scores are optimistic.
Records missing a pose are skipped.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .config import KEYPOINTS, LABELS, VICOS_CHUNKS, VICOS_LABELS, VICOS_SAME_SESSION
from .features import build_features, feature_columns


def sessions(records, min_agreement=VICOS_SAME_SESSION):
    """{video: session index}. Videos are linked when their labels agree on at least
    `min_agreement` of the frame numbers they share."""
    labels = defaultdict(dict)
    for r in records:
        labels[int(r["image"][:2])][r["frame"]] = r["position"]
    videos = sorted(labels)
    parent = {v: v for v in videos}

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for i, a in enumerate(videos):
        for b in videos[i + 1:]:
            shared = labels[a].keys() & labels[b].keys()
            if shared and sum(labels[a][f] == labels[b][f] for f in shared) / len(shared) \
                    >= min_agreement:
                parent[root(b)] = root(a)
    roots = sorted({root(v) for v in videos})
    return {v: roots.index(root(v)) for v in videos}


def _rows(pose, frame, track_id):
    xs, ys = [p[0] for p in pose], [p[1] for p in pose]
    row = {"frame": frame, "t": float("nan"), "track_id": track_id,
           "x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys)}
    for k, (x, y, c) in zip(KEYPOINTS, pose):
        row[f"{k}_x"], row[f"{k}_y"], row[f"{k}_c"] = x, y, c
    return row


def convert(records, chunks=VICOS_CHUNKS):
    """ViCoS records -> features DataFrame with label, match_id, session and video columns."""
    unknown = sorted({r["position"] for r in records} - set(VICOS_LABELS))
    if unknown:
        raise ValueError(f"ViCoS labels missing from config.VICOS_LABELS: {unknown}")
    assert set(VICOS_LABELS.values()) <= set(LABELS)
    session = sessions(records)
    kp, meta = [], []
    for r in records:
        if not r.get("pose1") or not r.get("pose2"):
            continue
        frame = int(r["image"])  # unique per record
        kp += [_rows(r["pose1"], frame, 1), _rows(r["pose2"], frame, 2)]
        video = int(r["image"][:2])
        meta.append({"frame": frame, "label": VICOS_LABELS[r["position"]],
                     "session": session[video], "video": video, "src_frame": r["frame"]})
    meta = pd.DataFrame(meta)
    span = meta.groupby("session").src_frame.agg(["min", "max"])
    lo, hi = meta.session.map(span["min"]), meta.session.map(span["max"])
    chunk = ((meta.src_frame - lo) * chunks // (hi - lo + 1)).astype(int)
    meta["match_id"] = "vicos" + meta.session.astype(str) + "_" + chunk.astype(str)
    feats = build_features(pd.DataFrame(kp))
    return feats.merge(meta, on="frame", validate="one_to_one")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("annotations_json")
    ap.add_argument("--out", help="default: vicos_features.csv next to the input")
    args = ap.parse_args()
    src = Path(args.annotations_json)
    records = json.loads(src.read_text())
    feats = convert(records)
    out = Path(args.out) if args.out else src.with_name("vicos_features.csv")
    feats.to_csv(out, index=False)
    per_session = feats.groupby("session").video.unique().apply(sorted)
    print(f"{len(records)} records, {len(feats)} with both poses, "
          f"{len(feature_columns(feats))} features -> {out}")
    print(f"sessions (videos), each cut into {feats.groupby('session').match_id.nunique().max()}"
          " time blocks = match_id:")
    print(per_session.to_string())
    print("labels:")
    print(feats.label.value_counts().to_string())


if __name__ == "__main__":
    main()
