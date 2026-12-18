"""Puts the findings model chosen by compare_lesion_models.py into the app, with its cut-offs and rules.

Usage: python training/use_lesion_model.py ../results/lesion_comparison.json [--model "RUN" or "RUN + RUN"] [--limit N]
Run it after the new tooth detector is in models/, because the cusp rule reads the teeth that the app finds.

  1. The crown score is refitted as in refit_crown_head.py. Crowns are labelled in one source only, so a model
     trained on that alone calls ordinary teeth of other photos crowned. The refit is kept under the same rule.
  2. Cut-offs come from compare_lesion_models.py (dev patients); the crown cut-off from the select patients.
  3. The small cusp model is fitted on the case photos with the new scores.
  4. Weights are stored as 16-bit numbers, which halves the files. The script checks that the scores stay the same.
Test patients are only reported. --limit N tries the script on a few close-ups and writes nothing into the app.
"""
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import build_findings as cases
import crown_features
import lesion_bench as bench
import refit_crown_head as crown
import tooth_pipeline as tp
from common import DATA, MODELS, OUT, RUNS, describe

FILES = ("tooth_lesion_model.pt", "tooth_lesion_model_2.pt")


def crown_scores(paths, rows):
    fdis = [int(v) if str(v).isdigit() else 0 for v in rows.fdi]
    return bench.score(tp, [tp.load_lesion_model(p) for p in paths], bench.crops(rows, "clean"), fdis)[0]["crown"]


def refit(runs, paths, frame, cutoff, folder, limit):
    """New last layer of the crown score for each model. Returns the files to use, the cut-off and a report."""
    other = (frame.source != "alphadent").to_numpy()
    use = ((frame.role == "train") & ((frame.crown >= 0) | other)).to_numpy()
    rows = frame[use].reset_index(drop=True)
    if limit:
        rows = pd.concat([rows[rows.crown == 1].head(40), rows[rows.crown == 0].head(limit), rows[rows.crown < 0].head(limit)]).reset_index(drop=True)
    labels = (rows.crown == 1).to_numpy("float32")
    print(f"crown refit on {int(labels.sum())} crowned, {int((rows.crown == 0).sum())} crown-free and "
          f"{int((rows.crown < 0).sum())} teeth assumed crown-free", flush=True)
    changed = []
    for run, path in zip(runs, paths):
        cache = OUT / run / f"crown_features_{len(rows)}.npy"
        if not cache.is_file() or cache.stat().st_mtime < path.stat().st_mtime:
            np.save(cache, crown_features.features(path, rows))
        weight, bias = crown.fit_head(np.load(cache), labels)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["state_dict"]["binary_heads.crown.weight"] = torch.tensor(weight).unsqueeze(0)
        ckpt["state_dict"]["binary_heads.crown.bias"] = torch.tensor([bias])
        ckpt["crown_head_refit"] = True
        changed.append(folder / f"{run}.pt")
        torch.save(ckpt, changed[-1])
    held = {role: frame[frame.role == role].reset_index(drop=True) for role in ("select", "test")}
    before = {role: crown_scores(paths, part) for role, part in held.items()}
    after = {role: crown_scores(changed, part) for role, part in held.items()}
    part = held["select"]
    y, far = part.crown.to_numpy(), (part.source != "alphadent").to_numpy()
    wanted = crown.summary(before["select"], part, cutoff)["specificity"]
    new = max(float(np.quantile(after["select"][y == 0], wanted)), float(np.quantile(after["select"][far], 1 - crown.MAX_OTHER_FLAGGED)))
    new = round(min(0.99, max(0.05, new)), 3)
    report = {"before_refit": {role: crown.summary(before[role], held[role], cutoff) for role in held},
              "after_refit": {role: crown.summary(after[role], held[role], new) for role in held}}
    b, a = report["before_refit"]["select"], report["after_refit"]["select"]
    keep = (a["other_source_teeth_flagged_%"] <= b["other_source_teeth_flagged_%"] / 2
            and a["average_precision"] >= b["average_precision"] - 0.02)
    report["kept"] = bool(keep)
    return (changed, new, report) if keep else (paths, cutoff, report)


def store(source, target, rows):
    """16-bit copy without anything the app does not need. Returns the largest change of any score."""
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    ckpt["state_dict"] = {k: v.half() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
    torch.save(ckpt, target)
    fdis = [int(v) if str(v).isdigit() else 0 for v in rows.fdi]
    images = bench.crops(rows, "clean")
    old, new = (bench.score(tp, [tp.load_lesion_model(p)], images, fdis)[0] for p in (source, target))
    return max(float(np.abs(old[k] - new[k]).max()) for k in old)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    print(describe(), flush=True)
    comparison = json.loads(args.comparison.read_text())
    name = args.model or comparison["chosen"]
    if name in (None, "before"):
        raise SystemExit("The comparison kept the models that are in the app already. Nothing to do.")
    runs, cutoffs = name.split(" + "), dict(comparison["models"][name]["cutoffs"])
    frame = bench.load_frame()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        paths, cutoffs["crown"], crown_report = refit(runs, [OUT / run / "tooth_lesion_model.pt" for run in runs], frame, cutoffs["crown"], folder, args.limit)
        target = folder if args.limit else MODELS
        sample = frame[frame.role == "select"].sample(400, random_state=0)
        change = [store(path, target / file, sample) for path, file in zip(paths, FILES)]
        print("largest change of a score by 16-bit storage:", [round(c, 4) for c in change], flush=True)
        files = [target / file for file in FILES[:len(runs)]]

        labels = pd.read_csv(DATA / "data" / "dataset.csv", dtype=str, keep_default_na=False).set_index("photo_id")
        details = json.loads((RUNS / "benchmark_details.json").read_text())
        ai, doctor, folds = details["ai_ids"], details["doctor_ids"], details["folds"]
        rules = {"stackers": dict(joblib.load(DATA / "models" / "lesion_stacker_original.pkl")["stackers"]),
                 "cutoffs": {k: cutoffs[k] for k in cases.STATUS_KEYS}, "crack_cutoff": cutoffs["crack"],
                 "grade_from_model": True, "ensemble": len(runs) == 2}
        photos = (json.loads((OUT / "lesion_probs.json").read_text()) if args.limit   # scores of an earlier model, only for a trial
                  else cases.score_photos(MODELS / "tooth_detector.pt", files, ai + doctor))
        case_report, rules["stackers"] = cases.case_report(photos, labels, ai + doctor, len(ai), folds, rules, train_cusp=True)
        joblib.dump(rules, target / "lesion_stacker.pkl")
        if not args.limit and len(runs) == 1:
            (MODELS / FILES[1]).unlink(missing_ok=True)
    report = {"model": name, "cutoffs": cutoffs, "crown": crown_report, "score_change_by_16_bit": change, "case_photos": case_report,
              "note": "Case labels are computer-made except 20 dentist cases; they are an indication, not a validation."}
    print(json.dumps(report, indent=1))
    if not args.limit:
        (OUT / "lesion_in_use.json").write_text(json.dumps(report, indent=1))
        print("FINISHED: the app now uses", name)


if __name__ == "__main__":
    main()
