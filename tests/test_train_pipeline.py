import joblib
import pandas as pd
import pytest

from bjjvision.features import build_features
from bjjvision.pipeline import timeline_from_keypoints
from bjjvision.train import train


# Toy submission labels tied to the clip type, so the plumbing can be tested on
# synthetic data: A mounting = A attacks an armbar, A mounted = A defends one.
_TOY_SUBS = {"standing": "none", "mount_top": "armbar_attack", "mount_bottom": "armbar_defend"}


def _training_csv(make_clip, path, submissions=False):
    parts = []
    for match in range(4):
        for i, label in enumerate(("standing", "mount_top", "mount_bottom")):
            f = build_features(make_clip(label, 30, seed=match * 10 + i))
            f = f.assign(label=label, match_id=f"m{match}")
            if submissions:
                f = f.assign(submission=_TOY_SUBS[label])
            parts.append(f)
    pd.concat(parts, ignore_index=True).to_csv(path, index=False)


def test_train_then_timeline(make_clip, tmp_path):
    csv, model = tmp_path / "train.csv", tmp_path / "clf.joblib"
    _training_csv(make_clip, csv)
    results = train(csv, out=model)
    assert list(results) == ["label"]  # no submission column, no submission model
    report, cm = results["label"]
    assert cm.to_numpy().trace() == cm.to_numpy().sum()  # separable toy data: no errors
    assert "mount_top" in report and "mount_bottom" in report

    # unseen clip: 5 s standing, 5 s with A mounted, 5 s with A mounting
    kp = pd.concat([make_clip("standing", 40, seed=99),
                    make_clip("mount_bottom", 40, seed=98, start_frame=40),
                    make_clip("mount_top", 40, seed=97, start_frame=80)])
    timeline = timeline_from_keypoints(kp, joblib.load(model))
    assert timeline["athlete_a_track"] == 1
    assert [s["label"] for s in timeline["segments"]] == ["standing", "mount_bottom", "mount_top"]
    assert timeline["segments"][0]["end"] == timeline["segments"][1]["start"] == 5.0
    assert timeline["seconds_per_label"] == {"standing": 5.0, "mount_bottom": 5.0,
                                             "mount_top": 5.0}
    assert timeline["submissions"] == []

    # same clip seen from athlete B: top and bottom swap, the rest is unchanged
    as_b = timeline_from_keypoints(kp, joblib.load(model), me="B")
    assert as_b["me"] == "B"
    assert [s["label"] for s in as_b["segments"]] == ["standing", "mount_top", "mount_bottom"]
    with pytest.raises(ValueError, match="me must be"):
        timeline_from_keypoints(kp, joblib.load(model), me="C")


def test_submission_model(make_clip, tmp_path):
    csv, model = tmp_path / "train.csv", tmp_path / "clf.joblib"
    _training_csv(make_clip, csv, submissions=True)
    results = train(csv, out=model)
    report, cm = results["submission"]
    assert cm.to_numpy().trace() == cm.to_numpy().sum()
    assert "armbar_attack" in report and "armbar_defend" in report

    kp = pd.concat([make_clip("standing", 40, seed=99),
                    make_clip("mount_top", 40, seed=97, start_frame=40)])
    timeline = timeline_from_keypoints(kp, joblib.load(model))
    assert timeline["submissions"] == [{"label": "armbar_attack", "start": 5.0, "end": 10.0}]


def test_train_rejects_bad_input(make_clip, tmp_path):
    feats = build_features(make_clip("standing", 5, seed=0))
    cases = {
        "missing columns": feats,
        "label values not in": feats.assign(label="berimbolo", match_id="m0"),
        "submission values not in": feats.assign(label="standing", submission="berimbolo",
                                                 match_id="m0"),
        "at least 2": feats.assign(label="standing", match_id="m0"),
    }
    for message, df in cases.items():
        csv = tmp_path / "bad.csv"
        df.to_csv(csv, index=False)
        with pytest.raises(ValueError, match=message):
            train(csv, out=tmp_path / "x.joblib")


def test_timeline_of_empty_keypoints():
    assert timeline_from_keypoints(pd.DataFrame(), {}) == {
        "athlete_a_track": None, "me": "A", "segments": [], "seconds_per_label": {},
        "submissions": []}
