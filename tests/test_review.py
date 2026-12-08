import numpy as np
import pytest

from bjjvision.review import _label_at, render

cv2 = pytest.importorskip("cv2")


def test_label_at():
    segs = [{"label": "standing", "start": 0.0, "end": 1.0},
            {"label": "mount_top", "start": 1.0, "end": 2.0}]
    assert [_label_at(segs, t) for t in (0.0, 0.99, 1.0, 2.5)] == \
        ["standing", "standing", "mount_top", ""]


def test_render_writes_every_frame(make_clip, tmp_path):
    video, out = tmp_path / "clip.mp4", tmp_path / "clip_review.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 8, (640, 480))
    for _ in range(12):
        w.write(np.zeros((480, 640, 3), np.uint8))
    w.release()
    kp = make_clip("mount_top", 12, seed=0)
    n = render(video, kp, {"segments": [{"label": "mount_top", "start": 0.0, "end": 1.5}]}, out)
    assert n == 12
    assert int(cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FRAME_COUNT)) == 12
