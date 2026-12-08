"""Stage 5: video -> timeline.

    python -m bjjvision.pipeline data/clip.mp4
    python -m bjjvision.pipeline data/clip_keypoints.csv   # reuse stitched keypoints from pose_track
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_PATH, NO_SUBMISSION, SAMPLE_FPS, STAY_PROB, SUB_STAY_PROB
from .features import build_features, swap_label
from .smooth import seconds_per_label, to_segments, viterbi


def _segments(model, x, t, frame_dt, stay_prob, flip):
    labels = model.classes_[viterbi(model.predict_proba(x), stay_prob)]
    if flip:
        labels = [swap_label(lab) for lab in labels]
    return to_segments(labels, t, frame_dt)


def timeline_from_keypoints(kp, bundle, stay_prob=STAY_PROB, sub_stay_prob=SUB_STAY_PROB,
                            me="A"):
    """Keypoints DataFrame + trained model bundle -> timeline dict.
    Labels are from the point of view of athlete `me` ("A" or "B", as in the review video):
    mount_top means `me` is on top. "submissions" lists only the segments where a submission
    was predicted; it stays empty when the bundle has no submission model."""
    if me not in ("A", "B"):
        raise ValueError(f"me must be 'A' or 'B', got {me!r}")
    feats = build_features(kp)
    if feats.empty:
        return {"athlete_a_track": None, "me": me, "segments": [], "seconds_per_label": {},
                "submissions": []}
    x, t = feats[bundle["features"]], feats.t.to_numpy()
    frame_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    segments = _segments(bundle["model"], x, t, frame_dt, stay_prob, me == "B")
    subs = []
    if "sub_model" in bundle:
        subs = [s for s in _segments(bundle["sub_model"], x, t, frame_dt, sub_stay_prob,
                                        me == "B")
                if s["label"] != NO_SUBMISSION]
    return {"athlete_a_track": int(feats.track_a.mode()[0]), "me": me, "segments": segments,
            "seconds_per_label": seconds_per_label(segments), "submissions": subs}


def run(video, model_path=MODEL_PATH, fps=SAMPLE_FPS, me="A"):
    """Full pipeline on a video file, or on a stitched keypoints CSV from bjjvision.pose_track."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Train one first: python -m bjjvision.train <features.csv>")
    if Path(video).suffix.lower() == ".csv":
        return timeline_from_keypoints(pd.read_csv(video), joblib.load(model_path), me=me)
    from .pose_track import extract_keypoints  # backend from config.POSE_BACKEND
    from .stitch import stitch_athletes

    kp, _ = extract_keypoints(video, fps=fps, annotate=False)
    return timeline_from_keypoints(stitch_athletes(kp), joblib.load(model_path), me=me)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", help="video file, or stitched <clip>_keypoints.csv")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--fps", type=float, default=SAMPLE_FPS)
    ap.add_argument("--me", choices=["A", "B"], default="A",
                    help="which athlete in the review video is you; labels are from your view")
    args = ap.parse_args()
    timeline = run(args.video, args.model, args.fps, args.me)
    stem = Path(args.video).stem.replace("_keypoints", "")
    out = Path(args.video).with_name(stem + "_timeline.json")
    out.write_text(json.dumps(timeline, indent=2))
    print(f"positions from athlete {args.me}'s point of view (_top = {args.me} on top)")
    for s in timeline["segments"]:
        print(f"{s['start']:7.1f} - {s['end']:7.1f}  {s['label']}")
    for s in timeline["submissions"]:
        print(f"{s['start']:7.1f} - {s['end']:7.1f}  submission: {s['label']}")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
