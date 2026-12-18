"""Write the per-tooth finding rules the app loads (models/lesion_stacker.pkl) and score the
findings against the labelled case photos, before and after.

Run after training/evaluate_lesion.py:  python training/build_findings.py

  - Cut-offs come from evaluate_lesion.py (chosen on the dev patients for a retrained model).
  - Remaining structure comes from the lesion model's own grade when the retrained model is in use.
  - Cusp involvement keeps its small logistic model on the tooth's scores, trained on the case labels.

The case labels are computer-made except 20 dentist cases, and 324 of the case photos are also in
the lesion model's training data, so the case-level scores below are indicative only.
"""
import json
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, MODELS, OUT, RUNS, describe
import tooth_pipeline as tp

warnings.filterwarnings("ignore")
STATUS_KEYS = ("caries", "cavity", "filling", "crown")
FIELDS = ("Tooth_Status", "Remaining_Structure", "Cusp_Involvement", "Crack_Lines", "Arch", "Tooth_Type", "Esthetic_Concern")


def tooth_type(fdi):
    return "Anterior" if fdi % 10 <= 3 else "Premolar" if fdi % 10 <= 5 else "Molar"


def score_photos(detector_path, lesion_paths, ids):
    """lesion_paths: one model, or two to average (as the app does when the rules say "ensemble")."""
    from ultralytics import YOLO
    detector = YOLO(str(detector_path))
    members = [tp.load_lesion_model(path) for path in lesion_paths]
    cache = {}
    for number, pid in enumerate(ids):
        with Image.open(DATA / "data" / "selected" / f"{pid}.jpg") as source:
            image = source.convert("RGB")
        detections = tp.detector_detections(detector, image)
        cache[pid] = [dict(fdi=t.fdi, **p) for t, p in
                      zip(detections, tp.ensemble_probabilities(members, image, detections))]
        if number % 250 == 0:
            print(f"  case photos scored: {number}/{len(ids)}", flush=True)
    return cache


def case_report(photos, labels, ids, n_ai, folds, rules, train_cusp):
    """Findings of the labelled tooth of every case, against the case labels."""
    cutoffs = rules["cutoffs"]

    def pick(pid):   # the labelled tooth: the most affected detected tooth of the labelled arch and type
        row = labels.loc[pid]
        group = [t for t in photos[pid]
                 if (t["fdi"] < 30) == (row.Arch == "Maxillary")
                 and (row.Tooth_Type == "Multiple" or tooth_type(t["fdi"]) == row.Tooth_Type)]
        return max(group, key=lambda t: tp.finding_margin(t, cutoffs)) if group else None

    chosen = {pid: pick(pid) for pid in ids}
    use = np.array([chosen[p] is not None and labels.loc[p, "Tooth_Status"] != "Missing" for p in ids])
    X = np.array([tp.tooth_features(chosen[p]) if chosen[p] else np.zeros(13) for p in ids], dtype=float)
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=3000, class_weight="balanced"))
    stackers = dict(rules["stackers"])
    out_of_fold_cusp = None
    if train_cusp:
        y = labels.loc[ids, "Cusp_Involvement"].to_numpy()
        out_of_fold_cusp = np.empty(len(ids), dtype=object)
        for train_rows, test_rows in folds:   # 5-fold on the computer-labelled cases
            train_rows = [i for i in train_rows if use[i]]
            out_of_fold_cusp[test_rows] = make().fit(X[train_rows], y[train_rows]).predict(X[test_rows])
        out_of_fold_cusp[n_ai:] = make().fit(X[:n_ai][use[:n_ai]], y[:n_ai][use[:n_ai]]).predict(X[n_ai:])   # dentist cases unseen
        stackers["Cusp_Involvement"] = make().fit(X[use], y[use])
    found = {}
    for index, pid in enumerate(ids):
        if not use[index]:
            continue
        f = tp.tooth_findings(chosen[pid], stackers, cutoffs, rules["crack_cutoff"],
                              grade_from_model=rules.get("grade_from_model", False))
        if out_of_fold_cusp is not None and f["Tooth_Status"] != "Sound" and f["Tooth_Type"] != "Anterior" and f["Tooth_Status"] != "Root remnant":
            f["Cusp_Involvement"] = str(out_of_fold_cusp[index])   # scored without having seen this case
        found[pid] = f
    report = {"cases_scored_computer_labelled": int(use[:n_ai].sum()), "cases_scored_dentist": int(use[n_ai:].sum())}
    for field in FIELDS:
        truth = labels.loc[ids, field].to_numpy()
        if field == "Remaining_Structure" and not rules.get("grade_from_model", False):
            truth = np.where(truth == "Very low", "Low", truth)   # the older model was trained without "Very low"
        ai = [i for i in range(n_ai) if use[i]]
        doctor = [i for i in range(n_ai, len(ids)) if use[i]]
        predicted = lambda rows: np.array([found[ids[i]][field] for i in rows])
        report[field] = {
            "computer_labelled_balanced_accuracy": round(float(balanced_accuracy_score(truth[ai], predicted(ai))), 3),
            "computer_labelled_exact": round(float((truth[ai] == predicted(ai)).mean()), 3),
            "dentist_exact": f"{int((truth[doctor] == predicted(doctor)).sum())}/{len(doctor)}",
        }
    values = [found[p]["Remaining_Structure"] for p in found] + [found[p]["Tooth_Status"] for p in found]
    statuses = [found[p]["Tooth_Status"] for p in found]
    report["status_given_to_the_labelled_tooth"] = {name: statuses.count(name) for name in sorted(set(statuses))}
    truth = labels.loc[list(found), "Tooth_Status"].tolist()
    report["status_in_the_case_labels"] = {name: truth.count(name) for name in sorted(set(truth))}
    report["times_set_automatically"] = {name: values.count(name) for name in ("Very low", "Root remnant", "Low", "Medium")}
    return report, stackers


def main():
    print(describe(), flush=True)
    evaluation = json.loads((OUT / "lesion_evaluation.json").read_text())
    using = evaluation["decision"]["using"]
    using_new = using in ("new", "average")
    original_rules = joblib.load(DATA / "models" / "lesion_stacker_original.pkl")
    labels = pd.read_csv(DATA / "data" / "dataset.csv", dtype=str, keep_default_na=False).set_index("photo_id")
    details = json.loads((RUNS / "benchmark_details.json").read_text())
    ai, doctor, folds = details["ai_ids"], details["doctor_ids"], details["folds"]
    ids, n_ai = ai + doctor, len(ai)
    report = {"lesion_model_in_use": evaluation["decision"]["using"]}

    print("scoring case photos with the original models", flush=True)
    before_photos = score_photos(DATA / "models" / "tooth_detector_original.pt",
                                 [DATA / "models" / "tooth_lesion_model_original.pt"], ids)
    report["before"], _ = case_report(before_photos, labels, ids, n_ai, folds, original_rules, train_cusp=False)

    if using_new:
        cutoffs = dict(evaluation[using]["cutoffs"])
        refit = OUT / "crown_refit.json"   # written by refit_crown_head.py
        if refit.is_file() and json.loads(refit.read_text())["decision"]["kept"]:
            cutoffs["crown"] = json.loads(refit.read_text())["decision"]["crown_cutoff"]
        rules = {"stackers": dict(original_rules["stackers"]), "cutoffs": {k: cutoffs[k] for k in STATUS_KEYS},
                 "crack_cutoff": cutoffs["crack"], "grade_from_model": True, "ensemble": using == "average"}
        print("scoring case photos with the models now in the app", flush=True)
        lesion_models = [MODELS / "tooth_lesion_model.pt"] + ([MODELS / "tooth_lesion_model_2.pt"] if using == "average" else [])
        after_photos = score_photos(MODELS / "tooth_detector.pt", lesion_models, ids)
        (OUT / "lesion_probs.json").write_text(json.dumps(after_photos))
        report["after"], stackers = case_report(after_photos, labels, ids, n_ai, folds, rules, train_cusp=True)
        rules["stackers"] = stackers
        joblib.dump(rules, MODELS / "lesion_stacker.pkl")
    else:   # the original lesion model stays, with the rules that were tuned for it
        shutil.copy2(DATA / "models" / "lesion_stacker_original.pkl", MODELS / "lesion_stacker.pkl")
        print("scoring case photos with the detector now in the app and the original lesion model", flush=True)
        after_photos = score_photos(MODELS / "tooth_detector.pt", [MODELS / "tooth_lesion_model.pt"], ids)
        report["after"], _ = case_report(after_photos, labels, ids, n_ai, folds, original_rules, train_cusp=False)
    report["note"] = ("Case labels are computer-made except 20 dentist cases; 324 case photos are also lesion-model "
                      "training photos. Use these numbers as an indication, not as validation.")
    (OUT / "findings_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print("FINISHED findings ->", MODELS / "lesion_stacker.pkl", flush=True)


if __name__ == "__main__":
    main()
