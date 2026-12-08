"""
train_rf.py  -  trains and evaluates the random forest fault classifier from scikit-learn

Gets its data from dataset.py (which reads the CSVs saved by motor_logger.py).

    python train_rf.py                    # all features (time domain + FFT + spectrum bands)
    python train_rf.py --features base    # only the original 7 features

It first cross-validates the smaller feature sets on the same rows, so you can see whether the
FFT features actually help on your data, then trains the final model on the chosen set.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict

from Dataset import load_dataset
from Features import DEFAULT_SET, FEATURE_SETS

# Trained model is saved next to this script
MODEL_PATH = Path(__file__).resolve().parent / "motor_rf.joblib"


# Random forest settings
def make_model():
    return RandomForestClassifier(
        n_estimators=300,         # number of trees
        min_samples_leaf=2,       # stops trees memorizing single rows
        class_weight="balanced",  # treats labels fairly even if one has more data
        random_state=0,           # same results every time
        n_jobs=-1,                # use all CPU cores
    )


def main():
    ap = argparse.ArgumentParser(description="Train the random forest fault classifier.")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default=DEFAULT_SET,
                    help=f"feature set for the saved model (default {DEFAULT_SET})")
    ap.add_argument("--no-compare", action="store_true", help="skip the feature-set comparison")
    args = ap.parse_args()
    features = FEATURE_SETS[args.features]

    # Load all logged runs
    X, y, groups = load_dataset(features=features)

    # Make sure there are enough runs to test on
    runs_per_class = groups.groupby(y).nunique()
    n_runs = groups.nunique()
    if n_runs < 2:
        print("Need at least 2 recorded runs to test the model. Log more data first.")
        return
    too_few = runs_per_class[runs_per_class < 2]
    if len(too_few):
        print("Warning: these classes have only 1 run, so they can't be tested on an unseen run:",
              ", ".join(too_few.index), "\n")

    # Split by run so the model is always tested on runs it never trained on
    k = int(min(5, max(2, runs_per_class.min())))
    if runs_per_class.min() >= 2:
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    else:
        cv = GroupKFold(n_splits=min(k, n_runs))

    # Does adding the FFT features help? Same rows and same folds for every set.
    if not args.no_compare:
        print(f"=== Feature-set comparison ({cv.get_n_splits()} folds, split by run) ===")
        print(f"  {'set':10s} {'features':>8s} {'accuracy':>9s} {'macro F1':>9s}")
        for name, cols in FEATURE_SETS.items():
            if not set(cols) <= set(X.columns):
                continue
            p = cross_val_predict(make_model(), X[cols], y, groups=groups, cv=cv)
            mark = "  <- saved model" if name == args.features else ""
            print(f"  {name:10s} {len(cols):8d} {accuracy_score(y, p):9.3f} "
                  f"{f1_score(y, p, average='macro', zero_division=0):9.3f}{mark}")
        print("  (if a bigger set is not better here, record more runs before trusting it)\n")

    # Train and test once per fold, collecting a prediction for every row
    pred = cross_val_predict(make_model(), X, y, groups=groups, cv=cv)

    # Accuracy for each label
    print(f"=== Cross-validated results, '{args.features}' features ({cv.get_n_splits()} folds, "
          f"split by run) ===")
    print(classification_report(y, pred, zero_division=0))

    # Table of which labels get confused with which
    labels = sorted(y.unique())
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels),
                      index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(cm.to_string(), "\n")

    # Train the final model on all the data
    model = make_model().fit(X, y)

    # Show which features the model relies on most
    importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print("Feature importance (how much the forest relies on each feature):")
    for name, val in importance.items():
        print(f"  {name:10s} {val:.3f}  {'#' * int(val * 50)}")

    # Save the model for later use (LivePredict.py reads the feature list from here)
    joblib.dump({"model": model, "features": features, "feature_set": args.features}, MODEL_PATH)
    print(f"\nSaved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
