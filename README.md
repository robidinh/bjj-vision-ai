# bjj-vision-ai

No-gi BJJ video analysis. Upload a roll and get:

- **Positions:** a timeline of which positions you were in, plus time in each position
- **Attacks:** submissions you went for, marked attempted, finished or defended *(planned)*
- **Highlights:** an auto-cut reel of sweeps, passes and back takes *(planned)*

Pose estimation runs once on a GPU (free Colab). Everything after that runs on a CPU from the
cached keypoints.

## How it works

```
video ─► pose + tracking ─► stitch to 2 athletes ─► features ─► classifier ─► smoothing ─► timeline
         (YOLO11-pose /      (Hungarian matching,     (relative     (ViCoS        (HMM-style       JSON +
          RTMO)               gap interpolation)       geometry)     pre-trained)  segments)        review video
```

Details, data contracts and the status log are in [SPEC.md](SPEC.md).

## Setup

```
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -e .[dev]            # core + tests (CPU)
pip install -e .[pose,ui]        # pose models + Gradio UI
pytest -q
```

## Usage

```
# Inventory a footage folder -> data/inventory.csv (fill in athlete, permission, ...)
python -m bjjvision.inventory D:/rolls

# Pose + tracking (GPU recommended; see notebooks/01_week1_check.ipynb for Colab)
python -m bjjvision.pose_track data/clip.mp4 --fps 8
python -m bjjvision.pose_track data/clip.mp4 --backend rtmo

# Week 1 go/no-go on stitched keypoints
python -m bjjvision.feasibility data/week1/*_keypoints.csv

# Train on ViCoS, then run the full pipeline and render a review video
python -m bjjvision.vicos data/vicos/annotations.json
python -m bjjvision.train data/vicos/vicos_features.csv
python -m bjjvision.pipeline data/clip_keypoints.csv --me A
python -m bjjvision.review data/clip.mp4

# Upload UI
python app.py
```

## Roadmap

- [x] Pose + tracking, stitching to two athletes
- [x] Baseline position classifier on ViCoS (macro F1 0.80 over 18 labels, cross-validated)
- [ ] Week 1 gate: 5 varied clips. Both athletes detected > 85%, ≤ 3 ID swaps/min, keypoint conf > 0.5
- [ ] Track "me" (click to select), smoothed timeline, time-in-position stats
- [ ] Transitions, event scoring and an ffmpeg highlight reel
- [ ] Attack detection with a sequence model on 1–3 s keypoint windows

## Data policy

- Raw video, frames and model weights are never committed (`data/` and `models/` are gitignored).
- Only keypoints and labels get published, and only with every athlete's permission.
- ViCoS BJJ dataset: Hudovernik & Skočaj, MMSports '22, CC BY-NC-SA 4.0. Models trained on it
  are for non-commercial use only.
