"""Synthetic keypoints so tests need no video, GPU or pose model."""
import numpy as np
import pandas as pd
import pytest

from bjjvision.config import KEYPOINTS

# Offsets from the hip centre for an upright person (image y points down).
_UPRIGHT = {
    "nose": (0, -80), "l_eye": (-4, -84), "r_eye": (4, -84), "l_ear": (-8, -82), "r_ear": (8, -82),
    "l_sho": (-15, -60), "r_sho": (15, -60), "l_elb": (-20, -35), "r_elb": (20, -35),
    "l_wri": (-22, -10), "r_wri": (22, -10), "l_hip": (-10, 0), "r_hip": (10, 0),
    "l_knee": (-10, 40), "r_knee": (10, 40), "l_ank": (-10, 80), "r_ank": (10, 80),
}


def person(frame, t, track_id, cx, cy, upright=True, rng=None, conf=0.9):
    """One keypoints row. upright=False lays the person on their side."""
    row = {"frame": frame, "t": t, "track_id": track_id}
    xs, ys = [], []
    for k in KEYPOINTS:
        ox, oy = _UPRIGHT[k] if upright else (-_UPRIGHT[k][1], _UPRIGHT[k][0])
        nx, ny = rng.normal(0, 2, 2) if rng is not None else (0, 0)
        row[f"{k}_x"], row[f"{k}_y"], row[f"{k}_c"] = cx + ox + nx, cy + oy + ny, conf
        xs.append(row[f"{k}_x"])
        ys.append(row[f"{k}_y"])
    row.update(x1=min(xs) - 5, y1=min(ys) - 5, x2=max(xs) + 5, y2=max(ys) + 5)
    return row


def clip(label, n_frames, seed, start_frame=0, fps=8):
    """Keypoints for a fake clip: 'standing' = two upright people side by side,
    'mount_bottom' / 'mount_top' = one lying down with the other upright on top, where
    athlete A (track 1) is the one underneath / on top."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_frames):
        f = start_frame + i
        t = f / fps
        if label == "standing":
            rows += [person(f, t, 1, 300, 300, True, rng), person(f, t, 2, 400, 300, True, rng)]
        else:
            under, over = (2, 1) if label == "mount_top" else (1, 2)
            rows += [person(f, t, under, 350, 400, False, rng),
                     person(f, t, over, 350, 340, True, rng)]
    return pd.DataFrame(rows)


@pytest.fixture
def make_person():
    return person


@pytest.fixture
def make_clip():
    return clip
