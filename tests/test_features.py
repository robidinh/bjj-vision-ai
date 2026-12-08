import numpy as np
import pandas as pd

from bjjvision.config import LABELS, SUBMISSION_LABELS
from bjjvision.features import build_features, feature_columns, swap_athletes, swap_label


def test_one_row_per_frame_with_expected_columns(make_clip):
    feats = build_features(make_clip("standing", 5, seed=0))
    assert len(feats) == 5
    assert len(feature_columns(feats)) == 2 * 17 * 2 + 4 + 6
    assert not feats[feature_columns(feats)].isna().any().any()


def test_frames_with_one_person_are_skipped(make_person):
    kp = pd.DataFrame([make_person(0, 0.0, 1, 300, 300),
                       make_person(1, 0.1, 1, 300, 300), make_person(1, 0.1, 2, 400, 300)])
    assert list(build_features(kp).frame) == [1]
    assert build_features(pd.DataFrame()).empty


def test_two_largest_people_are_used(make_person):
    far = make_person(0, 0.0, 9, 900, 300)
    for k in ("x1", "y1", "x2", "y2"):  # shrink the bystander's box
        far[k] = 900 + (far[k] - 900) * 0.2
    kp = pd.DataFrame([make_person(0, 0.0, 1, 300, 300), make_person(0, 0.0, 2, 400, 300), far])
    row = build_features(kp).iloc[0]
    assert (row.track_a, row.track_b) == (1, 2)


def test_invariant_to_camera_shift_and_zoom(make_clip):
    kp = make_clip("mount_bottom", 3, seed=1)
    moved = kp.copy()
    xy = [c for c in kp.columns if c.endswith(("_x", "_y")) or c in ("x1", "y1", "x2", "y2")]
    moved[xy] = kp[xy] * 2.5 + 100
    a, b = build_features(kp), build_features(moved)
    np.testing.assert_allclose(a[feature_columns(a)], b[feature_columns(b)], atol=1e-9)


def test_torso_angle_separates_upright_from_lying(make_clip):
    row = build_features(make_clip("mount_bottom", 1, seed=None)).iloc[0]
    assert row.a_torso_angle > 1.2   # A lies on the mat
    assert row.b_torso_angle < 0.3   # B is upright on top
    assert row.rel_hip_dy > 0        # A's hips are lower in the image


def test_low_confidence_keypoints_become_nan(make_person):
    a, b = make_person(0, 0.0, 1, 300, 300), make_person(0, 0.0, 2, 400, 300)
    a["l_wri_c"] = 0.05
    row = build_features(pd.DataFrame([a, b])).iloc[0]
    assert np.isnan(row.a_l_wri_x) and not np.isnan(row.a_r_wri_x)


def test_swap_matches_relabelled_tracks(make_clip):
    kp = make_clip("mount_bottom", 4, seed=2)
    relabelled = kp.assign(track_id=kp.track_id.map({1: 2, 2: 1}))
    a, b = swap_athletes(build_features(kp)), build_features(relabelled)
    np.testing.assert_allclose(a[feature_columns(a)], b[feature_columns(b)], atol=1e-9)


def test_labels_have_top_and_bottom():
    assert {"standing", "mount_top", "mount_bottom", "closed_guard_top"} <= set(LABELS)
    assert {"none", "armbar_attack", "armbar_defend"} <= set(SUBMISSION_LABELS)
    assert swap_label("triangle_attack") == "triangle_defend"
    for labels in (LABELS, SUBMISSION_LABELS):
        assert len(labels) == len(set(labels))
        assert all(swap_label(swap_label(lab)) == lab for lab in labels)
        assert {swap_label(lab) for lab in labels} == set(labels)


def test_swap_flips_top_and_bottom_labels(make_clip):
    top = build_features(make_clip("mount_top", 3, seed=3)).assign(label="mount_top")
    bottom = build_features(make_clip("mount_bottom", 3, seed=3)).assign(label="mount_bottom")
    swapped = swap_athletes(top)
    assert list(swapped.label) == ["mount_bottom"] * 3
    np.testing.assert_allclose(swapped[feature_columns(top)], bottom[feature_columns(bottom)],
                               atol=1e-9)
    assert list(swap_athletes(top.assign(label="standing")).label) == ["standing"] * 3
