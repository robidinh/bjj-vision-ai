# bjj-vision-ai — Project Spec

Single source of truth. Start every new session by pointing Claude at this file.

## Goal
Upload a no-gi roll, get back: which positions I was in and for how long, which attacks I did
(attempt / finished / defended), and an auto-cut highlight reel. Also a portfolio project:
code quality, README and demos matter.

## Pipeline (module per stage)
| Stage | Module | In -> Out |
|---|---|---|
| 1. Pose + tracking | `src/bjjvision/pose_track.py` | video -> keypoints DataFrame (row per frame x athlete) |
| 1b. Stitching | `src/bjjvision/stitch.py` | raw keypoints -> keypoints of exactly 2 athletes (IDs 1, 2), short gaps interpolated |
| 2. Features | `src/bjjvision/features.py` | keypoints -> feature DataFrame (row per frame) |
| 3. Classifier | `src/bjjvision/train.py` | labelled features -> `models/classifier.joblib` |
| 4. Smoothing | `src/bjjvision/smooth.py` | per-frame probabilities -> segments |
| 5. End to end | `src/bjjvision/pipeline.py` | video -> timeline dict/JSON |
| 5b. Review | `src/bjjvision/review.py` | video + stitched keypoints + timeline -> `<clip>_review.mp4` (A blue, B orange, label overlay) |
| 6. UI | `app.py` | Gradio upload page around the pipeline |
| Tools | `src/bjjvision/inventory.py` | video folder -> `data/inventory.csv` (ffprobe metadata + columns to fill in) |
| Tools | `src/bjjvision/feasibility.py` | stitched keypoints CSVs -> Week 1 go/no-go table |

Shared constants (labels, keypoint names, thresholds) live in `src/bjjvision/config.py` only.

## Label set (v3)
Full lists live in `src/bjjvision/config.py`. Two labels per frame:

**Position** (`label`, 57 values): 5 neutral (standing, clinch, fifty_fifty, double_guard,
scramble) + 26 sided positions, each as `<position>_top` / `<position>_bottom`: takedown;
guards (closed, half, deep half, butterfly, DLR, RDLR, X, SLX, open); leg entanglements
(ashi_garami, outside_ashi, saddle); passing (headquarters, leg_drag); pins (side_control,
kesa_gatame, north_south, knee_on_belly, mount, s_mount, technical_mount); back_control,
crucifix, turtle, front_headlock. Grip-defined guards (spider, lasso) fold into open_guard
because grips are not visible in keypoints.

**Submission** (`submission`, 45 values): `none` + 22 submissions (arm locks, chokes, leg
locks), each as `<submission>_attack` / `<submission>_defend`. Separate from the position
because the same submission happens from many positions; it gets its own classifier
(`sub_model` in the bundle) and its own smoothing (`SUB_STAY_PROB`).

Both are from athlete A's point of view (A = lower track ID of the two athletes).
`_top` = A is the upper athlete (passing, pinning, has the back, attacking the turtle,
finishing the takedown); `_bottom` = A plays guard / entanglement, is pinned or turtled.
`_attack` = A applies the submission. Swap augmentation flips both.

Mapping from ViCoS: its `<position>1` / `<position>2` mark which athlete is dominant, so with
pose1 as A, `mount1` -> `mount_top`, `mount2` -> `mount_bottom`. ViCoS covers only 10
positions and no submissions; everything else needs our own labelled footage.

Known limitations:
- If the tracker swaps or re-assigns IDs mid-clip, A changes and top/bottom flips. Check in
  M1. Later the UI should let the user say which athlete they are.
- Many fine-grained classes (DLR vs RDLR, submissions) may not be separable from single-frame
  keypoints. Expect to need temporal features (motion over a window), and possibly to merge
  classes that the confusion matrix shows are always confused.

## Data contracts
- keypoints CSV: `frame, t, track_id, x1, y1, x2, y2, <kp>_x, <kp>_y, <kp>_c` (17 COCO keypoints).
  pose_track writes the raw tracks to `<clip>_keypoints_raw.csv` and the stitched athletes to
  `<clip>_keypoints.csv`, which adds `raw_track_id` (-1 if interpolated) and `interp`
- features CSV: `frame, t, track_a, track_b, <features...>`; for training add `label, match_id`, optionally `submission`
- timeline JSON: `{"athlete_a_track", "me", "segments": [{"label", "start", "end"}], "seconds_per_label": {...}, "submissions": [{"label", "start", "end"}]}` (submissions excludes `none`)

## Milestones
- [x] M1: pose + tracking on one clip, review quality summary
- [x] M2: baseline classifier on public dataset (ViCoS BJJ: public download, CC BY-NC-SA 4.0)
- [ ] Week 1 gate: 5 varied clips (incl. a scramble) through `notebooks/01_week1_check.ipynb`.
  Go if every clip has both athletes detected > 85% (real detections, not interpolated),
  <= 3 ID swaps/min, mean keypoint conf > 0.5 (`python -m bjjvision.feasibility`)
- [ ] M3: track "me" (click on first frame + appearance check against ID swaps), smoothing,
  timeline + time-in-position stats on real predictions
- [ ] M4: Gradio upload UI
- [ ] M5: transitions (sweeps, passes, back takes) -> event scoring -> ffmpeg highlight reel
  with text overlays
- [ ] M6: attack detection: sequence model (ST-GCN or small transformer) on 1-3 s keypoint
  windows, trained on own labelled rolls

## Rules
- Train/test split by match (`match_id`), never by frame. train.py cross-validates
  (StratifiedGroupKFold, 4 folds) and saves a model fit on all data
- Metrics: per-class F1 + confusion matrix
- Never paste video or frames into chat; share metrics and small samples only
- `data/` and `models/` are gitignored

- Never commit raw video, frames or weights. Publish only keypoints and labels, and only with
  the athletes' permission (tracked in the `permission` column of `data/inventory.csv`)

## Decisions
- No-gi first.
- GPU work (pose estimation) runs in free Colab; everything else runs on CPU from cached
  keypoints.
- Position classifier is pre-trained on ViCoS, then fine-tuned on own footage.
- Labelling: pre-label positions with the ViCoS model and correct low-confidence segments
  (active learning); label attacks as time segments in Label Studio.
- Footage: own rolls plus teammates' and comp footage, no labels yet. 107 hand-labelled
  frames from an older 7-min roll (9 coarse classes, Label Studio export) are kept locally in
  `data/legacy_roll1/` (not the same clip as `data/roll1.mp4`).

## Open decisions
- Footage scope for the app: own fixed-camera footage only, or arbitrary uploads?

## Status log
- 2026-10-07: scaffold created. features, smooth, train and the keypoints->timeline path
  pass 15 unit tests on synthetic keypoints (no real footage yet).
  pose_track and app are written but never run: they need ultralytics/opencv/gradio and a video.
  Smoothing floors class probabilities (config.PROB_FLOOR) because the tree classifier is
  overconfident; retune STAY_PROB and PROB_FLOOR on real predictions in M3.
- 2026-10-07: labels v2: top/bottom per position (A's point of view), added takedown,
  fifty_fifty, knee_on_belly, north_south (22 labels). Swap augmentation flips labels;
  timeline reports athlete_a_track. 17 tests pass (run with `.venv/Scripts/python -m pytest -q`;
  .venv has only the core + pytest packages, not ultralytics/opencv/gradio).
- 2026-10-08: labels v3: 57 position labels (guards, leg entanglements, passing, pins, back)
  and a second per-frame target for submissions (45 labels incl. none, attack/defend).
  train.py trains a submission model when the CSV has a `submission` column and now returns
  {target: (report, cm)}; timeline JSON gains `submissions`; UI shows them. 18 tests pass.
  Submission tests use toy labels tied to clip type (plumbing only).
- 2026-10-08: M1 first run (roll1, 157 sampled frames, default settings): exactly 2 people
  in 47.8% of frames, <2 in 51.0%, 5 track IDs, mean kp conf 0.75. Athletes are lost when
  entangled. Added NMS_IOU / --iou (YOLO merges heavily overlapping boxes); next: compare
  --iou 0.9, lower --conf, larger pose model. If IDs still churn, stitch tracks to 2 athletes.
- 2026-10-10: prior-art check. No drop-in pretrained model. ErayAmath/Bjj-Position (MIT code,
  ViCoS-derived models NC, no weights shipped) is the closest: YOLOX+RTMPose+RTMO ensemble
  found both athletes in 74.6% of frames vs 61.7% single model; Hungarian pose tracking with
  gap filling; MLP with +-2 s temporal context, 84.5% on 10 base positions on ViCoS but 32.5%
  on own footage, 44.2% after fine-tuning on 60 s of labelled own footage. tk1475 ships weights
  but MediaPipe + undocumented split/licence. Plan: stitch tracks to 2 athletes, try RTMO via
  rtmlib, train on ViCoS keypoints (M2), add temporal features, fine-tune on own labels.
- 2026-10-10: added src/bjjvision/stitch.py: two largest people become athletes 1/2, later detections
  matched by keypoint distance (Hungarian, tracker ID as tie-breaker, STITCH_MAX_DIST), gaps
  <= MAX_GAP_S interpolated, re-acquired anywhere after longer gaps. pose_track saves raw +
  stitched CSVs and prints both summaries; pipeline.run stitches. 23 tests pass.
  Next: rerun roll1 with --iou 0.9 and compare summaries.
- 2026-10-10: roll1 after stitching: exactly 2 athletes in 75.2% of frames (was 47.8% raw at
  default settings), 2 IDs, 8.7% interpolated, mean kp conf 0.74. Remaining 24.8% are gaps
  > MAX_GAP_S. Next: --conf 0.15 / larger model / RTMO to shrink the long gaps.
- 2026-10-10: roll1 with --iou 0.9 --conf 0.15: 76.4% two athletes (barely better). Added RTMO
  backend (`--backend rtmo`, rtmlib + onnxruntime, CPU): no tracker, each detection gets a
  unique ID and stitching links them. Smoke-tested both backends on Ultralytics' bus.jpg
  (4 people found by both). 23 tests pass. Next: run roll1 with --backend rtmo and compare.
- 2026-10-10: roll1 with --backend rtmo --iou 0.9 --conf 0.15: 100% two athletes, 2 IDs,
  3.5% interpolated, mean kp conf 0.72. Suspiciously perfect, so added a duplicate guard
  (DUPLICATE_DIST: one person detected twice is never used as both athletes) and a
  "likely duplicate detections" line in the summary. 24 tests pass. Next: re-stitch roll1 to
  confirm, then tick M1 and make rtmo the default backend.
- 2026-10-10: re-stitched rtmo run with the duplicate guard: raw had ~4 detections/frame and
  34.6% duplicate pairs at --iou 0.9, so the 100% was inflated. Real result 76.4% two athletes,
  1.7% duplicates, 10.5% interpolated: same as yolo, above ErayAmath's 74.6% ensemble. M1 done.
  Open: rtmo at --iou 0.6 may cut duplicates; default backend stays yolo until compared.
  Next: M2 (ViCoS converter + training).
- 2026-10-10: ViCoS needs no request: annotations.json (209 MB, keypoints + labels) downloaded
  from http://data.vicos.si/datasets/JuiJuitsu/annotations.json to data/vicos/. images.zip
  (10 GB) not needed for keypoint training. Cite Hudovernik & Skocaj, MMSports'22.
  Next: converter annotations.json -> features CSV with label + match_id.
- 2026-10-15: M2 done. src/bjjvision/vicos.py converts ViCoS (76,343 of 120,279 records have both poses).
  Label direction checked on the data (whose hips are higher): for guards the number is the
  guard player (closed_guard1 -> closed_guard_bottom); for mount/side/turtle/back it is the
  upper or controlling athlete; takedown1 = the one shooting. back is least certain (73%).
  ViCoS = 6 sessions (2-3 cameras each), each drilling only a few positions, so match_id is
  one of 10 time blocks per session (all cameras together). Scores are therefore optimistic:
  same two athletes in train and test. Features now take boxes from keypoint extent so
  ViCoS (no boxes) and live detections match. train.py now cross-validates (4 folds).
  Result: accuracy 0.86, macro F1 0.80 over 18 labels. Weak: half_guard_bottom 0.39,
  takedown_bottom 0.56, mount vs side control (~20% confused). top/bottom rarely confused.
  27 tests pass. Next: run the model on roll1 (M3) and label some own footage to measure
  real accuracy.
- 2026-10-16: first real timeline on roll1 (rtmo keypoints, ViCoS model): 11 segments in 20 s,
  mostly guard/half guard/side control/turtle, A flips top -> bottom at 7.5 s. Unverified.
  pipeline now also accepts a stitched keypoints CSV. Added src/bjjvision/review.py to render a review
  video so the user can check predictions and see who A is. 29 tests pass.
  Next: user labels roll1 (start,end,label CSV) -> evaluation on own footage.
- 2026-10-16: user asked to track only one person. Kept both (positions are relations between
  two bodies; one skeleton cannot tell mount from kneeling) and added a point of view instead:
  `bjjvision.pipeline --me A|B` flips labels with swap_label so they read from the user's side;
  timeline gains "me"; review video marks that athlete "(you)". Model unchanged. 29 tests pass.
  For M4: let the user click themselves on the first frame instead of choosing A/B.
- 2026-12-08: prototype moved into the bjj-vision-ai repo as package `bjjvision` (src layout;
  was `bjj/`), old `*_v` folders and the ResNet frame classifier removed. Added
  `bjjvision.inventory` (ffprobe -> CSV, merges with hand-filled columns) and
  `bjjvision.feasibility` (Week 1 gate) + `notebooks/01_week1_check.ipynb` (Colab GPU).
  roll1 (20 s) against the gate: both athletes 58% from real detections (76% incl.
  interpolation), kp conf 0.71 -> NO-GO on that clip alone. 37 tests pass.
  Next: run the 5-clip Week 1 check in Colab with yolo and rtmo.
