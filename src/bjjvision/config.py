"""Shared constants. Define labels, keypoint names and thresholds here only."""

# 17 COCO keypoints, in the order pose models output them.
KEYPOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb",
             "l_wri", "r_wri", "l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank"]

# Keypoint pairs drawn as bones in review videos.
SKELETON = [("l_sho", "r_sho"), ("l_sho", "l_elb"), ("l_elb", "l_wri"), ("r_sho", "r_elb"),
            ("r_elb", "r_wri"), ("l_sho", "l_hip"), ("r_sho", "r_hip"), ("l_hip", "r_hip"),
            ("l_hip", "l_knee"), ("l_knee", "l_ank"), ("r_hip", "r_knee"), ("r_knee", "r_ank"),
            ("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear")]

# Positions where neither athlete is on top.
NEUTRAL_POSITIONS = ["standing", "clinch", "fifty_fifty", "double_guard", "scramble"]
# Positions with an upper and a lower athlete. Each becomes two labels, from athlete A's
# point of view:
# <position>_top    A is the upper athlete: passing the guard, pinning, has the back,
#                   attacking the turtle, finishing the takedown
# <position>_bottom A is the lower athlete: plays the guard or leg entanglement, is pinned,
#                   is turtled, is being taken down
# Grip-defined guards (spider, lasso, collar-sleeve) are folded into open_guard: grips are
# not visible in 17 body keypoints.
SIDED_POSITIONS = [
    "takedown",
    # guards
    "closed_guard", "half_guard", "deep_half_guard", "butterfly_guard", "de_la_riva",
    "reverse_de_la_riva", "x_guard", "single_leg_x", "open_guard",
    # leg entanglements
    "ashi_garami", "outside_ashi", "saddle",
    # guard passing
    "headquarters", "leg_drag",
    # pins
    "side_control", "kesa_gatame", "north_south", "knee_on_belly", "mount", "s_mount",
    "technical_mount",
    # back and turtle
    "back_control", "crucifix", "turtle", "front_headlock",
]
SIDES = ("top", "bottom")
LABELS = NEUTRAL_POSITIONS + [f"{p}_{s}" for p in SIDED_POSITIONS for s in SIDES]

# Submissions are a second label per frame, independent of the position (an armbar can come
# from mount, guard or the back). From athlete A's point of view:
# <submission>_attack  A is applying it;  <submission>_defend  B is applying it to A
SUBMISSIONS = [
    # arm locks
    "armbar", "kimura", "americana", "omoplata", "wrist_lock",
    # chokes
    "rear_naked_choke", "triangle", "arm_triangle", "guillotine", "darce", "anaconda",
    "north_south_choke", "ezekiel", "cross_collar_choke", "bow_and_arrow", "loop_choke",
    "baseball_bat_choke",
    # leg locks
    "straight_ankle_lock", "heel_hook", "kneebar", "toe_hold", "calf_slicer",
]
SUB_SIDES = ("attack", "defend")
NO_SUBMISSION = "none"
SUBMISSION_LABELS = [NO_SUBMISSION] + [f"{s}_{side}" for s in SUBMISSIONS for side in SUB_SIDES]

# ViCoS dataset label -> our label, with pose1 as athlete A. The number names an athlete but
# means different things per position (checked on the data via whose hips are higher):
# mount/side control/turtle: 1 = upper athlete; takedown: 1 = the one shooting;
# back: 1 = has the back (73% have higher hips, least certain); guards: 1 = the guard player.
VICOS_LABELS = {
    "standing": "standing", "5050_guard": "fifty_fifty",
    "takedown1": "takedown_top", "takedown2": "takedown_bottom",
    "mount1": "mount_top", "mount2": "mount_bottom",
    "side_control1": "side_control_top", "side_control2": "side_control_bottom",
    "back1": "back_control_top", "back2": "back_control_bottom",
    "turtle1": "turtle_top", "turtle2": "turtle_bottom",
    "closed_guard1": "closed_guard_bottom", "closed_guard2": "closed_guard_top",
    "half_guard1": "half_guard_bottom", "half_guard2": "half_guard_top",
    "open_guard1": "open_guard_bottom", "open_guard2": "open_guard_top",
}
VICOS_CHUNKS = 10                # each ViCoS session drills only a few positions, so match_id
                                 # is a time block of a session (all cameras), not the session
VICOS_SAME_SESSION = 0.8         # two ViCoS videos are cameras of one session when their
                                 # labels agree on at least this share of shared frame numbers

SAMPLE_FPS = 8                  # frames per second sampled from the video
POSE_BACKEND = "yolo"            # "yolo" or "rtmo", see bjjvision.pose_track
POSE_MODEL = "yolo11m-pose.pt"   # any Ultralytics pose model; downloaded on first use
RTMO_MODEL = "balanced"          # rtmlib RTMO size: lightweight / balanced / performance
DET_CONF = 0.3                   # minimum person detection confidence
NMS_IOU = 0.7                    # boxes overlapping more than this are merged as duplicates;
                                 # grapplers overlap a lot, so raising it keeps both athletes
KP_MIN_CONF = 0.3                # keypoints below this are treated as missing
STITCH_MAX_DIST = 1.0            # stitching: max mean keypoint shift between two sightings of
                                 # an athlete, in body sizes; farther detections are ignored
DUPLICATE_DIST = 0.2             # stitching: two detections whose keypoints are closer than
                                 # this (body sizes) are one person detected twice
STITCH_SAME_ID_DISCOUNT = 0.5    # stitching: cost multiplier when the tracker kept the same ID
MAX_GAP_S = 1.0                  # stitching: missing athletes are interpolated over gaps up to
                                 # this long; after a longer gap they are re-acquired anywhere
STAY_PROB = 0.95                 # smoothing: chance the position is unchanged next frame
PROB_FLOOR = 0.05                # smoothing: floor on class probabilities, so one confidently
                                 # wrong frame cannot force a position change
SUB_STAY_PROB = 0.9              # smoothing for submissions, which last seconds, not minutes
MODEL_PATH = "models/classifier.joblib"
