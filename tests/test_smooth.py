import numpy as np

from bjjvision.smooth import seconds_per_label, to_segments, viterbi


def test_viterbi_removes_single_frame_flicker():
    probs = np.tile([0.8, 0.2], (20, 1))
    probs[10] = [0.3, 0.7]  # one noisy frame
    assert viterbi(probs, stay_prob=0.95).tolist() == [0] * 20


def test_viterbi_survives_overconfident_wrong_frame():
    probs = np.tile([1.0, 0.0], (20, 1))
    probs[10] = [0.0, 1.0]  # classifier is certain and wrong for one frame
    assert viterbi(probs, stay_prob=0.95).tolist() == [0] * 20


def test_viterbi_keeps_real_transition():
    probs = np.vstack([np.tile([0.9, 0.1], (10, 1)), np.tile([0.1, 0.9], (10, 1))])
    assert viterbi(probs, stay_prob=0.95).tolist() == [0] * 10 + [1] * 10


def test_viterbi_edge_cases():
    assert viterbi(np.empty((0, 3))).size == 0
    assert viterbi(np.ones((4, 1))).tolist() == [0, 0, 0, 0]


def test_segments_are_merged_and_contiguous():
    segs = to_segments(["mount", "mount", "turtle", "turtle", "mount"],
                       [0.0, 0.5, 1.0, 1.5, 2.0], frame_dt=0.5)
    assert segs == [{"label": "mount", "start": 0.0, "end": 1.0},
                    {"label": "turtle", "start": 1.0, "end": 2.0},
                    {"label": "mount", "start": 2.0, "end": 2.5}]
    assert seconds_per_label(segs) == {"mount": 1.5, "turtle": 1.0}
    assert to_segments([], [], 0.5) == []
