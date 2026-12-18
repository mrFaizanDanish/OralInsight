"""Refit the crown score so it stops firing on ordinary teeth in photos unlike its training photos.

Why: crowns are marked in AlphaDent only. The lesion models therefore learned "crown" against
AlphaDent teeth alone, and on Zenodo and DentalAI photos they flag 6-14% of all teeth as crowned
(1% on AlphaDent teeth known to have no crown). Looking at the flagged teeth shows ordinary, often
bright or blurred, teeth. The usual crown table cannot see this, because it only has AlphaDent teeth.

What this does: keeps both models' backbones untouched and refits only the last layer of the crown
score, on the training patients, with
  - AlphaDent teeth with and without a crown (true labels), and
  - the teeth of the other sources as *assumed* crown-free teeth. A few of them may really be
    crowned; that costs a little sensitivity and is the price of not calling sound teeth crowned.
The cut-off is set on the select patients: at least the original model's specificity on AlphaDent
teeth, and at most 1% of the other sources' teeth flagged. Test patients are only reported.
The refit is kept only if, on the select patients, it at least halves the share of other-source
teeth flagged and its average precision on AlphaDent teeth is not more than 0.02 lower.

Run after evaluate_lesion.py and crown_features.py:  python training/refit_crown_head.py
"""
import json
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import evaluate_lesion as ev
from common import DATA, DEVICE, MODELS, OUT, describe

C = 0.1               # strength of the weight penalty; best on the dev patients among 0.03 / 0.1 / 0.3 / 1
MAX_OTHER_FLAGGED = 0.01


def fit_head(features, labels):
    """Class-balanced logistic regression on standardised features; returns weight and bias for the raw features."""
    mean, std = features.mean(0), features.std(0) + 1e-6
    x = torch.tensor((features - mean) / std).to(DEVICE)
    y = torch.tensor(labels, dtype=torch.float32).to(DEVICE)
    weight = torch.where(y == 1, (1 - y).sum() / y.sum(), torch.ones_like(y))
    head = torch.nn.Linear(x.shape[1], 1).to(DEVICE)
    optimiser = torch.optim.LBFGS(head.parameters(), max_iter=400, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x).squeeze(1), y, weight=weight, reduction="sum") / weight.sum()
        loss = loss + (head.weight ** 2).sum() / (2 * C * len(y))
        loss.backward()
        return loss

    optimiser.step(closure)
    w = head.weight.detach().cpu().numpy()[0] / std
    return w.astype("float32"), float(head.bias.item() - (w * mean).sum())


def summary(scores, frame, cutoff):
    """Crown result on one group of patients: AlphaDent teeth (true labels) and the other sources (share flagged)."""
    y = frame.crown.to_numpy()
    known, other = y >= 0, (frame.source != "alphadent").to_numpy()
    flagged = scores >= cutoff
    tp_, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    return {
        "cutoff": cutoff, "crowns": tp_ + fn, "TP": tp_, "FP": fp, "FN": fn, "TN": tn,
        "sensitivity_recall": round(tp_ / max(1, tp_ + fn), 3), "specificity": round(tn / max(1, tn + fp), 3),
        "precision": round(tp_ / max(1, tp_ + fp), 3),
        "average_precision": round(float(average_precision_score(y[known], scores[known])), 3),
        "AUROC": round(float(roc_auc_score(y[known], scores[known])), 3),
        "other_source_teeth": int(other.sum()), "other_source_teeth_flagged_%": round(100 * float(flagged[other].mean()), 2),
    }


def main():
    print(describe(), flush=True)
    frame = pd.read_pickle(OUT / "crown_frame.pkl")
    evaluation = json.loads((OUT / "lesion_evaluation.json").read_text())
    using = evaluation["decision"]["using"]
    members = {"original": [("original", MODELS / "tooth_lesion_model.pt")],
               "new": [("new", MODELS / "tooth_lesion_model.pt")],
               "average": [("new", MODELS / "tooth_lesion_model.pt"), ("original", MODELS / "tooth_lesion_model_2.pt")]}[using]
    sources = {"new": OUT / evaluation["run"] / "tooth_lesion_model.pt", "original": DATA / "models" / "tooth_lesion_model_original.pt"}
    for name, path in members:   # start from the unpatched weights, so the script can be run again
        shutil.copy2(sources[name], path)

    train = (frame.role == "train").to_numpy()
    crown = frame.crown.to_numpy()
    other = (frame.source != "alphadent").to_numpy()
    use = train & ((crown >= 0) | other)
    labels = (crown[use] == 1).astype("float32")
    print(f"fitting on {int(labels.sum())} crowned teeth, {int((crown[use] == 0).sum())} AlphaDent teeth without a crown, "
          f"{int((crown[use] < 0).sum())} teeth of other sources assumed crown-free", flush=True)

    held = {role: frame[frame.role == role].reset_index(drop=True) for role in ("select", "test")}
    before = {role: np.mean([ev.score_crops(path, held[role])[0]["crown"] for _, path in members], axis=0) for role in held}
    for name, path in members:
        weight, bias = fit_head(np.load(OUT / f"crown_features_{name}.npy")[use], labels)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["state_dict"]["binary_heads.crown.weight"] = torch.tensor(weight).unsqueeze(0)
        ckpt["state_dict"]["binary_heads.crown.bias"] = torch.tensor([bias])
        ckpt["crown_head_refit"] = True
        torch.save(ckpt, str(path) + ".refit")
    after = {role: np.mean([ev.score_crops(str(path) + ".refit", held[role])[0]["crown"] for _, path in members], axis=0) for role in held}

    # cut-off on the select patients
    part, scores = held["select"], after["select"]
    y, far = part.crown.to_numpy(), (part.source != "alphadent").to_numpy()
    old_cutoff = evaluation[using]["cutoffs"]["crown"]
    wanted = evaluation["original"]["select"]["findings"]["crown"]["specificity"]
    cutoff = max(float(np.quantile(scores[y == 0], wanted)), float(np.quantile(scores[far], 1 - MAX_OTHER_FLAGGED)))
    cutoff = round(min(0.99, max(0.05, cutoff)), 3)

    original_rules = joblib.load(DATA / "models" / "lesion_stacker_original.pkl")
    original_scores = {role: ev.score_crops(sources["original"], held[role], flip=False)[0]["crown"] for role in held}
    report = {
        "original_model": {role: summary(original_scores[role], held[role], original_rules["cutoffs"]["crown"]) for role in held},
        "before_refit": {role: summary(before[role], held[role], old_cutoff) for role in held},
        "after_refit": {role: summary(after[role], held[role], cutoff) for role in held},
    }
    b, a = report["before_refit"]["select"], report["after_refit"]["select"]
    keep = (a["other_source_teeth_flagged_%"] <= b["other_source_teeth_flagged_%"] / 2
            and a["average_precision"] >= b["average_precision"] - 0.02)
    report["decision"] = {
        "rule": "Keep the refit if, on the select patients, it at least halves the share of other-source teeth flagged "
                "as crowned and its average precision on AlphaDent teeth is not more than 0.02 lower.",
        "kept": bool(keep), "crown_cutoff": cutoff if keep else old_cutoff,
        "note": "Teeth of the other sources carry no crown labels; they were assumed crown-free for the refit. "
                "Their flagged share is therefore not a measured false-alarm rate, only an upper indication.",
    }
    for name, path in members:
        if keep:
            shutil.move(str(path) + ".refit", path)
        else:
            (path.parent / (path.name + ".refit")).unlink()
    (OUT / "crown_refit.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
