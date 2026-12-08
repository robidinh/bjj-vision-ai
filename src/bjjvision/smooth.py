"""Stage 4: per-frame probabilities -> clean segments."""
import numpy as np

from .config import PROB_FLOOR, STAY_PROB


def viterbi(probs, stay_prob=STAY_PROB, floor=PROB_FLOOR):
    """Most likely label sequence given per-frame class probabilities (n_frames x n_classes),
    assuming the position stays the same between frames with probability `stay_prob`.
    Probabilities are floored at `floor`: tree models output near-0/1 values, and without
    the floor a single misclassified frame would outweigh the cost of switching.
    Returns class indices."""
    probs = np.asarray(probs, dtype=float)
    n, k = probs.shape if probs.ndim == 2 else (0, 0)
    if n == 0:
        return np.array([], dtype=int)
    if k == 1:
        return np.zeros(n, dtype=int)
    logp = np.log(np.clip(probs, floor, None))
    trans = np.full((k, k), np.log((1 - stay_prob) / (k - 1)))
    np.fill_diagonal(trans, np.log(stay_prob))

    score = logp[0].copy()
    back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        cand = score[:, None] + trans  # cand[from, to]
        back[i] = cand.argmax(axis=0)
        score = cand.max(axis=0) + logp[i]
    path = np.empty(n, dtype=int)
    path[-1] = score.argmax()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def to_segments(labels, times, frame_dt):
    """Merge runs of equal labels into [{"label", "start", "end"}] (seconds).
    Segments are contiguous: each one ends where the next starts."""
    segs = []
    for label, t in zip(labels, times):
        t = float(t)
        if segs and segs[-1]["label"] == label:
            segs[-1]["end"] = t + frame_dt
        else:
            segs.append({"label": str(label), "start": t, "end": t + frame_dt})
    for cur, nxt in zip(segs, segs[1:]):
        cur["end"] = nxt["start"]
    for s in segs:
        s["start"], s["end"] = round(s["start"], 2), round(s["end"], 2)
    return segs


def seconds_per_label(segments):
    out = {}
    for s in segments:
        out[s["label"]] = round(out.get(s["label"], 0.0) + s["end"] - s["start"], 2)
    return out
