"""Which statistical recommender generalises best to dentist-planned cases?

Each candidate is scored two ways:
  - 5-fold cross-validation on the 1,000 computer-labelled cases (labels not dentist-verified);
  - leave-one-out on the 20 dentist cases: trained on everything except one dentist case, tested on it.
The clinical rules are scored on the same cases for reference. The rules were written with the 20
dentist cases in view, so their score on those is a consistency check, not a validation.

Usage: python training/recommender_study.py  ->  training_runs/recommender_study.json
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import DATA, OUT
from treatment_rules import recommend

warnings.filterwarnings("ignore")
CLINICAL = ["Arch", "Tooth_Type", "Tooth_Status", "Missing_Span", "Adjacent_Teeth", "Cusp_Involvement",
            "Remaining_Structure", "Crack_Lines", "Esthetic_Concern", "Caries_Depth", "Pulp_Status", "Occlusal_Load"]
CANDIDATES = {
    "logistic regression (as before)": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)), 1),
    "logistic regression, dentist cases x25": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)), 25),
    "decision tree, dentist cases x25": (lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=0), 25),
    "random forest": (lambda: RandomForestClassifier(400, random_state=0), 1),
    "random forest, dentist cases x25": (lambda: RandomForestClassifier(400, random_state=0), 25),
    "gradient boosting, dentist cases x25": (lambda: GradientBoostingClassifier(random_state=0), 25),
}


def fit(make, X, y, weight):
    model = make()
    if hasattr(model, "steps"):
        model.fit(X, y, **{model.steps[-1][0] + "__sample_weight": weight})
    else:
        model.fit(X, y, sample_weight=weight)
    return model


def main():
    df = pd.read_csv(DATA / "data" / "dataset.csv", dtype=str, keep_default_na=False)
    X = pd.get_dummies(df[CLINICAL], dtype=float).to_numpy()
    y = df.Restoration_Type.to_numpy()
    ai = (df.source == "ai").to_numpy()
    doctor_rows = np.flatnonzero(~ai)
    report = {}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X[ai], y[ai]))
    ai_rows = np.flatnonzero(ai)
    for name, (make, doctor_weight) in CANDIDATES.items():
        weight = np.where(ai, 1.0, float(doctor_weight))
        predicted = np.empty(ai.sum(), dtype=object)
        for train, test in folds:   # dentist cases are always in training here; AI cases are held out
            rows = np.concatenate([ai_rows[train], doctor_rows])
            predicted[test] = fit(make, X[rows], y[rows], weight[rows]).predict(X[ai_rows[test]])
        leave_one_out = []
        for row in doctor_rows:
            rows = np.array([i for i in range(len(df)) if i != row])
            leave_one_out.append(fit(make, X[rows], y[rows], weight[rows]).predict(X[[row]])[0] == y[row])
        report[name] = dict(computer_labelled_5fold_accuracy=round(float((predicted == y[ai]).mean()), 3),
                            dentist_cases_leave_one_out=f"{int(sum(leave_one_out))}/{len(leave_one_out)}")
        print(name, report[name], flush=True)
    rules = np.array([recommend(r)[0] for r in df[CLINICAL].to_dict("records")])
    report["clinical rules"] = dict(
        computer_labelled_agreement=round(float((rules[ai] == y[ai]).mean()), 3),
        dentist_cases_agreement=f"{int((rules[~ai] == y[~ai]).sum())}/{int((~ai).sum())}",
        note="Rules were written with the dentist cases in view: 20/20 is consistency, not independent validation. "
             "Agreement with the computer-made labels is independent of the rules but those labels are not dentist-verified.")
    print("clinical rules", report["clinical rules"])
    disagreements = pd.DataFrame({"label": y[ai], "rules": rules[ai]})
    disagreements = disagreements[disagreements.label != disagreements.rules]
    report["rules_vs_computer_labels_disagreements"] = {f"{a} -> rules say {b}": int(n) for (a, b), n in disagreements.value_counts().items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recommender_study.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
