import numpy as np
import pandas as pd

from bjjvision.stitch import duplicate_share, stitch_athletes

# make_clip("standing") = athlete on the left with track 1, on the right with track 2, 8 fps


def _left_is_athlete_1(out):
    a1 = out[out.track_id == 1].set_index("frame").nose_x
    a2 = out[out.track_id == 2].set_index("frame").nose_x
    a1, a2 = a1.align(a2, join="inner")
    return len(a1) > 0 and bool((a1 < a2).all())


def test_new_ids_after_loss_are_merged(make_clip):
    kp = make_clip("standing", 20, seed=0)
    late = kp.frame >= 10  # tracker hands out new IDs halfway through
    kp.loc[late, "track_id"] = kp.loc[late, "track_id"].map({1: 5, 2: 7})
    out = stitch_athletes(kp)
    assert set(out.track_id) == {1, 2}
    assert out.groupby("frame").size().eq(2).all() and len(out) == 40
    assert _left_is_athlete_1(out)
    assert set(out[out.track_id == 1].raw_track_id) == {1, 5}


def test_swapped_ids_follow_the_body(make_clip):
    kp = make_clip("standing", 20, seed=1)
    late = kp.frame >= 10  # tracker swaps the two IDs
    kp.loc[late, "track_id"] = kp.loc[late, "track_id"].map({1: 2, 2: 1})
    assert _left_is_athlete_1(stitch_athletes(kp))


def test_short_gaps_filled_long_gaps_not(make_clip):
    kp = make_clip("standing", 40, seed=2)
    short = (kp.track_id == 2) & kp.frame.between(5, 7)   # 3 frames = 0.375 s
    long = (kp.track_id == 2) & kp.frame.between(15, 29)  # 15 frames = 1.9 s
    out = stitch_athletes(kp[~(short | long)])
    a2 = out[out.track_id == 2].set_index("frame")
    assert a2.loc[5:7].interp.all() and (a2.loc[5:7].raw_track_id == -1).all()
    assert not a2.drop(range(5, 8)).interp.any()
    np.testing.assert_allclose(a2.loc[6, "nose_x"], (a2.loc[4, "nose_x"] + a2.loc[8, "nose_x"]) / 2)
    assert not set(range(15, 30)) & set(a2.index)
    assert set(range(30, 40)) <= set(a2.index)  # re-acquired after the long gap
    assert _left_is_athlete_1(out)


def test_bystander_is_ignored(make_clip, make_person):
    kp = make_clip("standing", 10, seed=3)
    kp = kp[~((kp.track_id == 2) & (kp.frame == 5))]  # athlete 2 missed for one frame...
    far = make_person(5, 5 / 8, 9, 900, 300)            # ...while someone else walks by
    out = stitch_athletes(pd.concat([kp, pd.DataFrame([far])], ignore_index=True))
    assert 9 not in set(out.raw_track_id)
    assert out[out.frame == 5].interp.tolist() == [False, True]


def test_empty_and_single_person(make_person):
    assert stitch_athletes(pd.DataFrame()).empty
    one = pd.DataFrame([make_person(f, f / 8, 1, 300, 300) for f in range(3)])
    assert stitch_athletes(one).empty


def test_one_person_detected_twice_is_not_both_athletes(make_person):
    rows = []
    for f in range(10):  # athletes close together, as when tangled
        rows += [make_person(f, f / 8, 1, 300, 300), make_person(f, f / 8, 2, 330, 300)]
    rows = [r for r in rows if not (r["track_id"] == 2 and r["frame"] == 5)]
    rows.append(make_person(5, 5 / 8, 9, 301, 300))  # athlete 1 detected a second time
    out = stitch_athletes(pd.DataFrame(rows))
    assert 9 not in set(out.raw_track_id)
    assert out[(out.frame == 5) & (out.track_id == 2)].interp.all()
    assert duplicate_share(pd.DataFrame(rows)) == 0.1  # 1 of 10 two-person frames
