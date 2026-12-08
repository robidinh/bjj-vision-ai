"""Stage 3: train the per-frame classifiers.

    python -m bjjvision.train data/train_features.csv

The CSV is the output of bjjvision.features plus these columns:
    label       one of config.LABELS (the position)
    match_id    which match/roll the frame came from (cross-validation holds out whole matches)
    submission  optional: one of config.SUBMISSION_LABELS ("none" when no submission).
                When present, a second classifier is trained for submissions.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .config import LABELS, MODEL_PATH, SUBMISSION_LABELS
from .features import feature_columns, swap_athletes

# target column -> (allowed values, name of that list in config)
TARGETS = {"label": (LABELS, "LABELS"), "submission": (SUBMISSION_LABELS, "SUBMISSION_LABELS")}


def _fit(train_df, cols, target, augment, seed):
    if augment:
        train_df = pd.concat([train_df, swap_athletes(train_df)], ignore_index=True)
    clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    return clf.fit(train_df[cols], train_df[target])


def _cross_val(df, cols, target, folds, augment, seed):
    """Out-of-fold predictions: each frame is predicted by a model that never saw its match.
    Folds hold out whole matches, chosen so each fold has a similar label mix."""
    n_splits = max(2, min(folds, df.match_id.nunique()))
    split = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = pd.Series(index=df.index, dtype=object)
    for tr, te in split.split(df, df[target], groups=df.match_id):
        train_df = df.iloc[tr]
        if train_df[target].nunique() < 2:
            pred.iloc[te] = train_df[target].iloc[0]
        else:
            pred.iloc[te] = _fit(train_df, cols, target, augment, seed).predict(df.iloc[te][cols])
    return pred


def train(features_csv, out=MODEL_PATH, folds=4, augment=True, seed=0):
    """Cross-validate by match, then train on all data and save the models.
    Returns {target: (report text, confusion df)} for "label" and, if trained, "submission"."""
    df = pd.read_csv(features_csv)
    missing = {"label", "match_id"} - set(df.columns)
    if missing:
        raise ValueError(f"features CSV is missing columns: {sorted(missing)}")
    targets = [t for t in TARGETS if t in df.columns]
    for t in targets:
        allowed, name = TARGETS[t]
        unknown = sorted(set(df[t]) - set(allowed))
        if unknown:
            raise ValueError(f"{t} values not in config.{name}: {unknown}")
    if df.match_id.nunique() < 2:
        raise ValueError("need at least 2 different match_id values to split by match")
    if df.label.nunique() < 2:
        raise ValueError("need at least 2 different position labels")

    cols = feature_columns(df)
    bundle, results = {"features": cols}, {}
    for t in targets:
        if df[t].nunique() < 2:  # e.g. no submissions labelled
            continue
        pred = _cross_val(df, cols, t, folds, augment, seed)
        classes = sorted(set(df[t]) | set(pred))
        report = classification_report(df[t], pred, zero_division=0)
        cm = pd.DataFrame(confusion_matrix(df[t], pred, labels=classes),
                          index=classes, columns=classes)
        bundle["model" if t == "label" else "sub_model"] = _fit(df, cols, t, augment, seed)
        results[t] = (report, cm)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return results


def top_confusions(cm, n=10):
    """Most frequent (true, predicted) mistakes as text lines."""
    pairs = [(cm.loc[a, b], a, b) for a in cm.index for b in cm.columns if a != b and cm.loc[a, b]]
    return [f"{c:6d}  {a} -> {b}  ({c / cm.loc[a].sum():.0%} of {a})"
            for c, a, b in sorted(pairs, reverse=True)[:n]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("features_csv")
    ap.add_argument("--out", default=MODEL_PATH)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--no-augment", action="store_true")
    args = ap.parse_args()
    results = train(args.features_csv, args.out, args.folds, not args.no_augment)
    for target, (report, cm) in results.items():
        cm_out = Path(args.out).with_name(f"confusion_{target}.csv")
        cm.to_csv(cm_out)
        print(f"=== {target} (cross-validated by match) ===")
        print(report)
        print("most common mistakes (true -> predicted):")
        print("\n".join(top_confusions(cm)))
        print(f"full confusion matrix: {cm_out}\n")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
