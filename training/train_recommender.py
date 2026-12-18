"""Recommender: logistic regression on the 12 clinical fields -> restoration type.

Trains on data/dataset.csv (1,000 AI-labelled photos + 20 real cases).
Usage:  python training/train_recommender.py
Output: recommender.pkl
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import APP, DATA

DATASET_PATH = DATA / "data" / "dataset.csv"
OUT_PATH = APP / "recommender.pkl"
CLINICAL = ["Arch", "Tooth_Type", "Tooth_Status", "Missing_Span", "Adjacent_Teeth",
            "Cusp_Involvement", "Remaining_Structure", "Crack_Lines", "Esthetic_Concern",
            "Caries_Depth", "Pulp_Status", "Occlusal_Load"]
TARGET = "Restoration_Type"


def main():
    df = pd.read_csv(DATASET_PATH, dtype=str, keep_default_na=False)
    X_df = pd.get_dummies(df[CLINICAL], dtype=float)
    X, y = X_df.to_numpy(), df[TARGET].to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    candidates = []
    for class_weight in (None, "balanced"):
        for c in (0.1, 1, 10):
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, class_weight=class_weight, max_iter=5000),
            )
            predicted = cross_val_predict(pipeline, X, y, cv=cv)
            score = {
                "class_weight": class_weight,
                "C": c,
                "accuracy": float(accuracy_score(y, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
                "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
            }
            candidates.append(score)
            print(f"class_weight={class_weight!s:8s} C={c:<4g} "
                  f"accuracy={score['accuracy']:.3f} "
                  f"balanced_accuracy={score['balanced_accuracy']:.3f} "
                  f"macro_f1={score['macro_f1']:.3f}")

    baseline = next(s for s in candidates if s["class_weight"] is None and s["C"] == 1)
    eligible = [s for s in candidates if s["accuracy"] >= baseline["accuracy"] - 0.02]
    best = max(eligible, key=lambda s: (s["macro_f1"], s["accuracy"]))
    print(f"Selected class_weight={best['class_weight']}, C={best['C']} "
          f"(baseline accuracy={baseline['accuracy']:.3f})")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best["C"], class_weight=best["class_weight"], max_iter=5000),
    ).fit(X, y)
    material_map = df.groupby(TARGET)["Material"].agg(lambda s: s.mode().iloc[0]).to_dict()
    options = {c: sorted(df[c].unique().tolist()) for c in CLINICAL}

    joblib.dump({
        "model": model,
        "onehot_columns": list(X_df.columns),
        "clinical_columns": CLINICAL,
        "category_options": options,
        "material_map": material_map,
    }, OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
