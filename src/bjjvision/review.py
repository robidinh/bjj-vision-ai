"""Review video: stitched athletes and predicted positions drawn on the original video.

    python -m bjjvision.review data/clip.mp4

Reads <clip>_keypoints.csv (bjjvision.pose_track) and <clip>_timeline.json (bjjvision.pipeline) next to
the video and writes <clip>_review.mp4. Athlete A is blue, B is orange; the athlete chosen
with `bjjvision.pipeline --me` is marked "(you)", and labels such as mount_top are from their point
of view. Estimated (interpolated) athletes are drawn thinner.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .config import KEYPOINTS, KP_MIN_CONF, SKELETON

COLOURS = {1: (255, 140, 0), 2: (0, 140, 255)}  # BGR: athlete A blue, B orange
NAMES = {1: "A", 2: "B"}


def _label_at(segments, t):
    for s in segments:
        if s["start"] <= t < s["end"]:
            return s["label"]
    return ""


def _draw_athlete(cv2, img, row, track_id, me):
    colour, thick = COLOURS[track_id], 1 if row.get("interp", False) else 3
    pts = {}
    for k in KEYPOINTS:
        c = row[f"{k}_c"]
        if pd.isna(c) or c >= KP_MIN_CONF:
            pts[k] = (int(row[f"{k}_x"]), int(row[f"{k}_y"]))
    for a, b in SKELETON:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], colour, thick, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, p, thick + 1, colour, -1, cv2.LINE_AA)
    if pts:
        x, y = pts.get("nose", next(iter(pts.values())))
        name = NAMES[track_id] + (" (you)" if NAMES[track_id] == me else "")
        cv2.putText(img, name, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour,
                    2, cv2.LINE_AA)


def render(video, keypoints, timeline, out):
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    by_frame = {f: g.to_dict("records") for f, g in keypoints.groupby("frame")}
    sampled = sorted(by_frame)
    segments = timeline["segments"]

    idx, j, current = -1, -1, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        while j + 1 < len(sampled) and sampled[j + 1] <= idx:  # latest sampled frame so far
            j += 1
            current = by_frame[sampled[j]]
        for row in current:
            _draw_athlete(cv2, img, row, int(row["track_id"]), timeline.get("me", "A"))
        t = idx / fps
        text = f"{t:5.1f}s  {_label_at(segments, t) or '-'}"
        cv2.rectangle(img, (0, 0), (min(size[0], 20 + 18 * len(text)), 44), (0, 0, 0), -1)
        cv2.putText(img, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                    cv2.LINE_AA)
        writer.write(img)
    cap.release()
    writer.release()
    return idx + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    args = ap.parse_args()
    video = Path(args.video)
    kp = pd.read_csv(video.with_name(video.stem + "_keypoints.csv"))
    timeline = json.loads(video.with_name(video.stem + "_timeline.json").read_text())
    out = video.with_name(video.stem + "_review.mp4")
    n = render(video, kp, timeline, out)
    print(f"{n} frames -> {out}")


if __name__ == "__main__":
    main()
