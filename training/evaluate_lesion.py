"""Compare the original lesion model with a retrained one and keep the better.

Usage: python training/evaluate_lesion.py [run_name]      (default: lesion_final)

  1. Both models score the dev, select and test crops through tooth_pipeline (the app's own code).
  2. The new model's cut-offs are chosen on the dev patients. The original keeps its own cut-offs.
  3. The new model replaces the original only if it does better on the "select" patients.
  4. Scores on the "test" patients are reported for both; nothing was chosen on them.

Writes training_runs/lesion_evaluation.json and, if the new model wins, copies it into models/.
"""
import json
import shutil
import sys

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

from common import DATA, MODELS, OUT, describe
import lesion_data
from lesion_data import FINDINGS, GRADES, SET
import tooth_pipeline as tp

RUN = sys.argv[1] if len(sys.argv) > 1 else "lesion_final"
STATUS_KEYS = ("caries", "cavity", "filling", "crown")
MIN_SPECIFICITY = 0.97   # a cut-off may flag at most 3% of teeth known to be free of that finding


def score_crops(weights, frame, flip=None):
    model, transform, ckpt = tp.load_lesion_model(weights)
    if flip is not None:
        ckpt = dict(ckpt, flip_average=flip)
    binary_parts, multi_parts = [], []
    for start in range(0, len(frame), 256):
        part = frame.iloc[start:start + 256]
        images = []
        for path in part.crop_path:
            with Image.open(SET / path) as image:
                images.append(transform(image.convert("RGB")))
        fdis = [int(v) if str(v).isdigit() else 0 for v in part.fdi]
        binary, multi = tp.lesion_scores(model, ckpt, torch.stack(images), tp.tooth_type_onehot(fdis))
        binary_parts.append(binary); multi_parts.append(multi)
    scores = {name: torch.cat([b[name] for b in binary_parts]).numpy() for name in binary_parts[0]}
    grades = torch.cat(multi_parts).numpy() if multi_parts[0] is not None else None
    del model
    torch.cuda.empty_cache()
    return scores, grades, list(ckpt["multiclass_classes"])


def choose_cutoff(scores, labels):
    """Best F1 on the dev teeth among cut-offs that keep specificity at or above the minimum."""
    known = labels >= 0
    s, y = scores[known], labels[known]
    if y.sum() < 3:
        return 0.5
    best = (-1.0, 0.5)
    for cutoff in np.round(np.arange(0.05, 0.96, 0.01), 2):
        flagged = s >= cutoff
        tp_, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
        fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
        if tn / max(1, tn + fp) < MIN_SPECIFICITY or tp_ == 0:
            continue
        f1 = 2 * tp_ / (2 * tp_ + fp + fn)
        if f1 > best[0]:
            best = (f1, float(cutoff))
    return best[1]


def cutoff_for_specificity(scores, labels, specificity):
    """The cut-off that flags the same share of finding-free teeth as the original model does, so any
    gain shows up as more true findings caught, not as a different trade-off."""
    known = labels >= 0
    negatives = scores[known][labels[known] == 0]
    if len(negatives) == 0 or specificity is None:
        return 0.5
    return round(float(min(0.99, max(0.05, np.quantile(negatives, specificity)))), 3)


def finding_metrics(scores, labels, cutoff):
    known = labels >= 0
    s, y = scores[known], labels[known].astype(int)
    flagged = s >= cutoff
    tp_, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    ratio = lambda a, b: round(a / b, 3) if b else None
    out = dict(positives=tp_ + fn, negatives=tn + fp, cutoff=cutoff, TP=tp_, FP=fp, FN=fn, TN=tn,
               sensitivity_recall=ratio(tp_, tp_ + fn), specificity=ratio(tn, tn + fp),
               precision=ratio(tp_, tp_ + fp), F1=ratio(2 * tp_, 2 * tp_ + fp + fn))
    if 0 < y.sum() < len(y):
        out["AUROC"] = round(float(roc_auc_score(y, s)), 3)
        out["average_precision"] = round(float(average_precision_score(y, s)), 3)
    return out


def sensitivity_at(scores, labels, specificity):
    """Share of positives found when the cut-off is set to give exactly this specificity."""
    known = labels >= 0
    s, y = scores[known], labels[known]
    if y.sum() == 0 or (y == 0).sum() == 0 or specificity is None:
        return None
    cutoff = np.quantile(s[y == 0], specificity)
    return round(float((s[y == 1] > cutoff).mean()), 3)


def status_summary(frame, scores, cutoffs):
    status = np.array([tp.tooth_status({k: scores[k][i] for k in STATUS_KEYS}, cutoffs) for i in range(len(frame))])
    clean = (((frame.source == "alphadent") & (frame[["caries", "filling", "crown"]] == 0).all(1))
             | ((frame.source == "dentalai") & (frame[["caries", "cavity"]] == 0).all(1))).to_numpy()
    rate = lambda mask, hit: (round(float(hit[mask].mean()), 3), int(mask.sum())) if mask.any() else (None, 0)
    return {
        "sound teeth read as Sound": rate(clean, status == "Sound"),
        "carious teeth flagged (any finding)": rate((frame.caries == 1).to_numpy(), status != "Sound"),
        "cavities flagged (any finding)": rate((frame.cavity == 1).to_numpy(), status != "Sound"),
        "fillings named Restored": rate((frame.filling == 1).to_numpy(), status == "Restored"),
        "crowns named Crowned": rate((frame.crown == 1).to_numpy(), status == "Crowned"),
    }


def grade_metrics(frame, grades, classes):
    out = {}
    if grades is None:
        return out
    truth = frame.remaining_structure.map({g: i for i, g in enumerate(classes)})
    for source in ("hand", "computed"):
        rows = ((frame.remaining_source == source) & truth.notna()).to_numpy()
        if rows.sum() < 5:
            continue
        y, p = truth[rows].astype(int).to_numpy(), grades[rows].argmax(1)
        out[source + "_graded_teeth"] = dict(
            teeth=int(rows.sum()), balanced_accuracy=round(float(balanced_accuracy_score(y, p)), 3),
            exact=round(float((y == p).mean()), 3), classes=classes,
            confusion_rows_true_cols_predicted=confusion_matrix(y, p, labels=list(range(len(classes)))).tolist())
    return out


def evaluate(name, weights, frame, cutoffs, crack_cutoff, flip, given=None, tune_role="dev", match=None):
    """given: ready-made {role: (scores, grades, classes)} instead of scoring `weights` (used for the average)."""
    report = {}
    roles = ("dev", "select", "test")
    for role in (tune_role,) + tuple(r for r in roles if r != tune_role):
        part = frame[frame.role == role].reset_index(drop=True)
        scores, grades, classes = given[role] if given else score_crops(weights, part, flip)
        if cutoffs is None and match:   # same false-alarm rate as the original on the tuning patients
            cutoffs = {k: cutoff_for_specificity(scores[k], part[k].to_numpy(), match[k]) for k in STATUS_KEYS}
            crack_cutoff = cutoff_for_specificity(scores["crack"], part["crack"].to_numpy(), match["crack"])
        elif cutoffs is None:   # choose on the tuning patients, then reuse everywhere
            cutoffs = {k: choose_cutoff(scores[k], part[k].to_numpy()) for k in STATUS_KEYS}
            crack_cutoff = choose_cutoff(scores["crack"], part["crack"].to_numpy())
        each = {k: finding_metrics(scores[k], part[k].to_numpy(), crack_cutoff if k == "crack" else cutoffs[k]) for k in FINDINGS}
        report[role] = dict(teeth=len(part), findings=each, tooth_status=status_summary(part, scores, cutoffs),
                            remaining_structure=grade_metrics(part, grades, classes),
                            mean_average_precision=round(float(np.mean([m["average_precision"] for m in each.values() if "average_precision" in m])), 4),
                            mean_AUROC=round(float(np.mean([m["AUROC"] for m in each.values() if "AUROC" in m])), 4))
        report[role]["_scores"] = scores
        report[role]["_grades"] = (grades, classes)
        report[role]["_frame"] = part
    report["cutoffs"] = dict(cutoffs, crack=crack_cutoff)
    return report


def main():
    print(describe(), flush=True)
    frame = lesion_data.load(verbose=False)
    original_rules = joblib.load(DATA / "models" / "lesion_stacker_original.pkl")
    original = evaluate("original", DATA / "models" / "tooth_lesion_model_original.pt", frame,
                        dict(original_rules["cutoffs"]), original_rules["crack_cutoff"], flip=False)
    new = evaluate("new", OUT / RUN / "tooth_lesion_model.pt", frame, None, None, flip=None)
    # Third candidate: the average of both models' scores (grades from the new model). The original
    # trained on the dev patients, so the average takes its cut-offs from the select patients instead:
    # each is set to flag the same share of finding-free select teeth as the original does.
    averaged = {
        role: ({k: (original[role]["_scores"][k] + new[role]["_scores"][k]) / 2 for k in new[role]["_scores"]},
               *new[role]["_grades"])
        for role in ("dev", "select", "test")
    }
    match = {k: original["select"]["findings"][k]["specificity"] for k in FINDINGS}
    both = evaluate("average", None, frame, None, None, None, given=averaged, tune_role="select", match=match)
    candidates = {"original": original, "new": new, "average": both}
    for role in ("select", "test"):   # how many positives each finds at the SAME specificity as the original
        for k in FINDINGS:
            spec = original[role]["findings"][k]["specificity"]
            y = original[role]["_frame"][k].to_numpy()
            for report in candidates.values():
                report[role]["findings"][k]["sensitivity_at_original_specificity"] = sensitivity_at(report[role]["_scores"][k], y, spec)
    for report in candidates.values():
        for role in ("dev", "select", "test"):
            report[role].pop("_scores"); report[role].pop("_frame"); report[role].pop("_grades")
    ap = {name: report["select"]["mean_average_precision"] for name, report in candidates.items()}
    auroc = {name: report["select"]["mean_AUROC"] for name, report in candidates.items()}
    using = "original"
    if ap["new"] > ap["original"] and auroc["new"] >= auroc["original"] - 0.002:
        using = "new"
    if ap["average"] >= max(ap["original"], ap["new"]) + 0.01:   # two models cost twice the time: demand a clear gain
        using = "average"
    decision = dict(
        rule="On the select patients: the new model replaces the original if its mean average precision over the five "
             "findings is higher and its mean AUROC is not more than 0.002 lower; the average of both models is used "
             "only if its mean average precision beats the better single model by at least 0.01.",
        select_mean_average_precision=ap, select_mean_AUROC=auroc, using=using,
        note="The original model had trained on the dev patients, so its dev scores are not comparable. "
             "Scores on the test patients played no part in this decision.",
    )
    result = dict(run=RUN, decision=decision, **candidates)
    (OUT / "lesion_evaluation.json").write_text(json.dumps(result, indent=1))
    second = MODELS / "tooth_lesion_model_2.pt"
    second.unlink(missing_ok=True)
    if using == "original":
        shutil.copy2(DATA / "models" / "tooth_lesion_model_original.pt", MODELS / "tooth_lesion_model.pt")
    else:
        shutil.copy2(OUT / RUN / "tooth_lesion_model.pt", MODELS / "tooth_lesion_model.pt")
        if using == "average":
            shutil.copy2(DATA / "models" / "tooth_lesion_model_original.pt", second)
    print(json.dumps(decision, indent=1))
    for role in ("select", "test"):
        print(f"--- {role} patients")
        for k in FINDINGS:
            for label, report in candidates.items():
                m = report[role]["findings"][k]
                print(f"{k:8s} {label:8s} n+={m['positives']:4d} AP={m.get('average_precision')} AUROC={m.get('AUROC')} "
                      f"recall={m['sensitivity_recall']} spec={m['specificity']} prec={m['precision']} F1={m['F1']} "
                      f"recall@orig-spec={m['sensitivity_at_original_specificity']}")
        for label, report in candidates.items():
            print(f"status {label:8s}:", report[role]["tooth_status"])
        print("remaining new:", {k: (v["teeth"], v["balanced_accuracy"]) for k, v in new[role]["remaining_structure"].items()},
              "| original:", {k: (v["teeth"], v["balanced_accuracy"]) for k, v in original[role]["remaining_structure"].items()})


if __name__ == "__main__":
    main()
