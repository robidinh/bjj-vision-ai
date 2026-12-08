import numpy as np
import pandas as pd

from bjjvision.config import KEYPOINTS
from bjjvision.feasibility import clip_metrics, evaluate


def stitched(n_frames=120, step=4, fps=30, missing=(), swap_at=None, conf=0.8):
    """Two athletes (IDs 1, 2) with raw tracker IDs 10 / 20; optional swap and gaps."""
    rows = []
    for i in range(n_frames):
        frame = i * step
        for athlete in (1, 2):
            if (frame, athlete) in missing:
                continue
            raw = 10 if athlete == 1 else 20
            if swap_at is not None and frame >= swap_at:
                raw = 20 if athlete == 1 else 10
            row = {"frame": frame, "t": frame / fps, "track_id": athlete,
                   "raw_track_id": raw, "interp": False}
            row.update({f"{k}_c": conf for k in KEYPOINTS})
            rows.append(row)
    return pd.DataFrame(rows)


def test_clean_clip_passes():
    m = clip_metrics(stitched())
    assert m["both_detected"] == 1.0
    assert m["id_swaps_per_min"] == 0
    assert np.isclose(m["kp_conf"], 0.8)


def test_gaps_and_interpolation_lower_detection():
    df = stitched(missing={(f, 2) for f in range(0, 160, 4)})  # athlete 2 gone for 40 frames
    df.loc[df.index[:10], "interp"] = True
    assert clip_metrics(df)["both_detected"] < 0.7


def test_swap_is_counted():
    m = clip_metrics(stitched(swap_at=200))
    assert m["id_swaps_per_min"] > 0


def test_evaluate_verdict(tmp_path):
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    stitched().to_csv(good, index=False)
    stitched(conf=0.3).to_csv(bad, index=False)
    table = evaluate([good, bad])
    assert table["pass"].tolist() == [True, False]
