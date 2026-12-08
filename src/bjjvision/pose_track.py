"""Stage 1: pose estimation + tracking. Video -> keypoints DataFrame.

    python -m bjjvision.pose_track data/clip.mp4 --fps 8
    python -m bjjvision.pose_track data/clip.mp4 --backend rtmo

Backends:
    yolo  Ultralytics pose model + ByteTrack IDs (needs ultralytics)
    rtmo  RTMO one-stage pose model, built for crowded scenes (needs rtmlib, onnxruntime).
          It has no tracker: every detection gets its own ID and bjjvision.stitch links them.

Writes next to the video: <clip>_keypoints_raw.csv (all detections), <clip>_keypoints.csv
(stitched to two athletes, see bjjvision.stitch) and <clip>_annotated.mp4 (raw detections).
Prints a short quality summary (paste that into chat, never the video).
"""
import argparse
from pathlib import Path

import pandas as pd

from .config import (DET_CONF, KEYPOINTS, NMS_IOU, POSE_BACKEND, POSE_MODEL, RTMO_MODEL,
                     SAMPLE_FPS)
from .stitch import duplicate_share


def _yolo(model, conf, iou):
    from ultralytics import YOLO

    yolo = YOLO(model or POSE_MODEL)

    def detect(frame, idx):
        r = yolo.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, iou=iou,
                       verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            return [], [], [], None, r.plot()
        kc = r.keypoints.conf.tolist() if r.keypoints.conf is not None else None
        return (r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.keypoints.xy.tolist(), kc,
                r.plot())
    return detect


def _rtmo(model, conf, iou):
    from rtmlib import RTMO, Body, draw_skeleton
    from rtmlib.tools.object_detection.post_processings import multiclass_nms

    model = model or RTMO_MODEL
    rtmo = RTMO(Body.RTMO_MODE[model]["pose"] if model in Body.RTMO_MODE else model,
                model_input_size=(640, 640), backend="onnxruntime", device="cpu")

    def detect(frame, idx):
        # rtmlib's RTMO.__call__ drops the boxes, so run its steps here to keep them
        img, ratio = rtmo.preprocess(frame)
        det_out, pose_out = rtmo.inference(img)
        boxes, scores = det_out[0, :, :4] / ratio, det_out[0, :, 4]
        _, keep = multiclass_nms(boxes, scores[:, None], nms_thr=iou, score_thr=conf)
        if keep is None or len(keep) == 0:
            return [], [], [], None, frame
        xy, kc = pose_out[0, keep, :, :2] / ratio, pose_out[0, keep, :, 2]
        plotted = draw_skeleton(frame.copy(), xy, kc, kpt_thr=0.3)
        ids = [idx * 100 + i for i in range(len(keep))]  # unique per detection
        return ids, boxes[keep].tolist(), xy.tolist(), kc.tolist(), plotted
    return detect


BACKENDS = {"yolo": _yolo, "rtmo": _rtmo}


def extract_keypoints(video, fps=SAMPLE_FPS, model=None, conf=DET_CONF, iou=NMS_IOU,
                      annotate=True, backend=POSE_BACKEND):
    """Return (keypoints DataFrame, number of sampled frames).

    One row per (frame, track_id): frame, t, track_id, box, then <kp>_x/_y/_c.
    `model` defaults to POSE_MODEL (yolo) or RTMO_MODEL (rtmo).
    """
    import cv2  # heavy imports stay local so the rest of the package works without them

    src = Path(video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {src}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(native_fps / fps))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    detect = BACKENDS[backend](model, conf, iou)
    writer = None
    if annotate:
        writer = cv2.VideoWriter(str(src.with_name(src.stem + "_annotated.mp4")),
                                 cv2.VideoWriter_fourcc(*"mp4v"), native_fps / step, size)
    rows, idx, sampled = [], -1, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        sampled += 1
        ids, boxes, xy, kc, plotted = detect(frame, idx)
        if writer:
            writer.write(plotted)
        for i, tid in enumerate(ids):
            row = {"frame": idx, "t": idx / native_fps, "track_id": tid,
                   "x1": boxes[i][0], "y1": boxes[i][1], "x2": boxes[i][2], "y2": boxes[i][3]}
            for k, name in enumerate(KEYPOINTS):
                row[f"{name}_x"], row[f"{name}_y"] = xy[i][k]
                row[f"{name}_c"] = kc[i][k] if kc else None
            rows.append(row)
    cap.release()
    if writer:
        writer.release()
    return pd.DataFrame(rows), sampled


def quality_summary(df, sampled):
    """Short text summary of detection and tracking quality."""
    if df.empty or not sampled:
        return f"sampled frames: {sampled}\nNo tracked people found."
    per_frame = df.groupby("frame").size()
    conf = df[[c for c in df.columns if c.endswith("_c")]]
    return "\n".join([
        f"sampled frames:               {sampled}",
        f"frames with exactly 2 people: {(per_frame == 2).sum() / sampled:.1%}",
        f"frames with <2 people:        {1 - (per_frame >= 2).sum() / sampled:.1%}",
        f"frames with >2 people:        {(per_frame > 2).sum() / sampled:.1%}",
        f"distinct track IDs:           {df.track_id.nunique()}  (ideal: 2)",
        f"mean keypoint confidence:     {conf.mean().mean():.2f}",
        f"keypoints below 0.5 conf:     {(conf < 0.5).mean().mean():.1%}",
        f"likely duplicate detections:  {duplicate_share(df):.1%}  (two-person frames, ideal: 0)",
    ] + ([f"interpolated athlete-frames: {df.interp.mean():.1%}"] if "interp" in df else []))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=SAMPLE_FPS)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default=POSE_BACKEND)
    ap.add_argument("--model", help=f"yolo: weights file (default {POSE_MODEL}); "
                                    f"rtmo: lightweight/balanced/performance or URL "
                                    f"(default {RTMO_MODEL})")
    ap.add_argument("--conf", type=float, default=DET_CONF)
    ap.add_argument("--iou", type=float, default=NMS_IOU)
    args = ap.parse_args()

    from .stitch import stitch_athletes

    df, sampled = extract_keypoints(args.video, args.fps, args.model, args.conf, args.iou,
                                    backend=args.backend)
    stem = Path(args.video).with_name(Path(args.video).stem)
    raw_out, out = Path(f"{stem}_keypoints_raw.csv"), Path(f"{stem}_keypoints.csv")
    df.to_csv(raw_out, index=False)
    stitched = stitch_athletes(df)
    stitched.to_csv(out, index=False)
    if args.backend != "rtmo":  # rtmo has no tracker, so raw IDs mean nothing
        print("\nraw tracks:\n" + quality_summary(df, sampled))
    print("\nafter stitching:\n" + quality_summary(stitched, sampled))
    print(f"saved: {raw_out}, {out}")


if __name__ == "__main__":
    main()
