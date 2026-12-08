from bjjvision.config import KEYPOINTS, LABELS, VICOS_LABELS
from bjjvision.vicos import convert, sessions


def _pose(make_person, cx, cy, upright):
    p = make_person(0, 0.0, 1, cx, cy, upright)
    return [[p[f"{k}_x"], p[f"{k}_y"], p[f"{k}_c"]] for k in KEYPOINTS]


def _record(video, frame, position, pose1, pose2):
    return {"image": f"{video:02d}{frame:05d}", "frame": frame, "position": position,
            "pose1": pose1, "pose2": pose2}


def test_cameras_of_one_session_are_grouped():
    recs = []
    for f in range(10):
        lab = "standing" if f < 5 else "mount1"
        recs += [_record(v, f, lab, None, None) for v in (0, 1)]       # session 0, 2 cameras
        recs.append(_record(2, f, "turtle2" if f < 5 else "back1", None, None))  # session 1
    assert sessions(recs) == {0: 0, 1: 0, 2: 1}


def test_convert_maps_labels_and_skips_missing_poses(make_person):
    lying, on_top = _pose(make_person, 350, 400, False), _pose(make_person, 350, 340, True)
    recs = [_record(0, 1, "mount1", on_top, lying),         # athlete 1 = A is on top
            _record(0, 2, "closed_guard1", lying, on_top),  # athlete 1 = A plays guard
            _record(1, 1, "mount1", on_top, lying),
            _record(1, 2, "closed_guard1", lying, None)]   # missing pose: skipped
    feats = convert(recs).set_index("frame")
    assert list(feats.label) == ["mount_top", "closed_guard_bottom", "mount_top"]
    assert feats.session.nunique() == 1  # videos 0 and 1 agree: same session
    # frames 1 and 2 of a 2-frame session fall in different time blocks, shared by both cameras
    assert feats.groupby("src_frame").match_id.nunique().eq(1).all()
    assert feats.match_id.nunique() == 2
    assert feats.loc[1, "rel_hip_dy"] < 0  # A's hips higher in the image
    assert feats.loc[2, "rel_hip_dy"] > 0


def test_mapping_covers_all_vicos_labels():
    assert len(VICOS_LABELS) == 18 and set(VICOS_LABELS.values()) <= set(LABELS)
