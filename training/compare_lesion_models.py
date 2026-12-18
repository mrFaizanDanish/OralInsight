"""Compares the findings models (decay, cavity, filling, crown, crack) and the averages of two of them.

Usage: python training/compare_lesion_models.py RUN [RUN ...] [--out ../results/lesion_comparison.json] [--max-mb 100] [--limit N]
  e.g. python training/compare_lesion_models.py lesion_robust_vits lesion_robust_vitb lesion_student_convnext_nano

  1. Every model scores the close-ups of the dev, select and test patients, on clean and on damaged photos.
     The pair the app had before ("before") takes part under the same rules.
  2. Cut-offs come from the dev patients: the best F1 that flags at most 3% of teeth free of the finding, and
     for decay also at most 3% of worn teeth without decay (worn teeth were the old model's typical mistake).
  3. The select patients decide: 70% clean and 30% damaged mean average precision. A pair must beat the best
     single model by 0.01, because it costs twice the time. With --max-mb, models whose file is larger in the app
     (stored as 16-bit numbers) are listed, but cannot be chosen.
  4. The test patients are only reported. Nothing is copied into the app: see use_lesion_model.py.
"""
import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import torch

import evaluate_lesion as ev
import lesion_bench as bench
import tooth_pipeline as tp
from common import APP, OUT
from lesion_data import FINDINGS

PARTS = ("dev", "select", "test")
CACHE = OUT / "lesion_compare"
OLD_APP = APP.parent / "OralInsight_v2"            # the version before; only read
BEFORE = (OLD_APP if OLD_APP.is_dir() else APP) / "models"


def scores_of(name, weights, frame, part, damage, limit):
    """{finding: scores}, "grades", from the cache when the same weights file was scored before."""
    stamp = f"{weights.stat().st_size}_{int(weights.stat().st_mtime)}_{limit}"
    path = CACHE / f"{name}_{part}_{damage}_{stamp}.npz"
    if not path.is_file():
        rows = frame[part]
        member = [tp.load_lesion_model(weights)]
        fdis = [int(v) if str(v).isdigit() else 0 for v in rows.fdi]
        scores, grades = bench.score(tp, member, bench.crops(rows, damage), fdis)
        if grades is not None:
            scores = dict(scores, grades=grades[0], grade_names=np.array(grades[1]))
        np.savez(path, **scores)
        del member
        torch.cuda.empty_cache()
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def average(parts):
    out = {k: np.mean([p[k] for p in parts], 0) for k in parts[0] if k in FINDINGS or k == "crack_visual"}
    for p in parts:   # the grades come from the first model that has them, as in the app
        if "grades" in p:
            return dict(out, grades=p["grades"], grade_names=p["grade_names"])
    return out


def choose_cutoffs(scores, rows):
    """On the dev patients."""
    cutoffs = {k: ev.choose_cutoff(scores[k], rows[k].to_numpy()) for k in FINDINGS}
    worn = ((rows.abrasion == 1) & (rows.caries == 0)).to_numpy()
    if worn.sum() >= 20:
        cutoffs["caries"] = max(cutoffs["caries"], round(float(np.quantile(scores["caries"][worn], 0.97)), 3))
    return cutoffs


def mean_ap(scores, rows):
    values = [ev.finding_metrics(scores[k], rows[k].to_numpy(), 0.5).get("average_precision") for k in FINDINGS]
    return float(np.mean([v for v in values if v is not None]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="only the first N close-ups of each part, to try the script")
    parser.add_argument("--max-mb", type=float, help="largest file allowed in the app, in MB")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    table = bench.load_frame()
    frame = {part: table[table.role == part].reset_index(drop=True) for part in PARTS}
    if args.limit:
        frame = {part: rows.sample(min(args.limit, len(rows)), random_state=0).reset_index(drop=True) for part, rows in frame.items()}
    before = [BEFORE / "tooth_lesion_model.pt", BEFORE / "tooth_lesion_model_2.pt"]
    weights = {"before_1": before[0], "before_2": before[1], **{run: OUT / run / "tooth_lesion_model.pt" for run in args.runs}}
    single = {}
    for name, path in weights.items():
        single[name] = {(part, damage): scores_of(name, path, frame, part, damage, args.limit) for part in PARTS for damage in bench.DAMAGE}
        print("scored", name, flush=True)
    sets = [(name,) for name in args.runs] + list(itertools.combinations(args.runs, 2))
    old_rules = joblib.load(BEFORE / "lesion_stacker.pkl")
    result = {}
    for members in [("before_1", "before_2"), *sets]:
        mixed = {key: average([single[m][key] for m in members]) for key in single[members[0]]}
        was = members[0] == "before_1"
        cutoffs = dict(old_rules["cutoffs"], crack=old_rules["crack_cutoff"]) if was else choose_cutoffs(mixed["dev", "clean"], frame["dev"])
        rules = {"cutoffs": {k: v for k, v in cutoffs.items() if k != "crack"}, "crack_cutoff": cutoffs["crack"]}
        entry = {"cutoffs": cutoffs, "megabytes": round(sum(weights[m].stat().st_size for m in members) / 1e6, 1)}
        for part in ("select", "test"):
            for damage in bench.DAMAGE:
                scores = mixed[part, damage]
                grades = (scores["grades"], list(scores["grade_names"])) if "grades" in scores else None
                entry.setdefault(part, {})[damage] = bench.report(
                    tp, frame[part], {k: v for k, v in scores.items() if not k.startswith("grade")}, grades, rules)
        ap = {damage: mean_ap(mixed["select", damage], frame["select"]) for damage in bench.DAMAGE}
        entry["select_score"] = round(0.7 * ap["clean"] + 0.3 * float(np.mean([v for k, v in ap.items() if k != "clean"])), 4)
        result["before" if was else " + ".join(members)] = entry
    fits = lambda name: not args.max_mb or weights[name].stat().st_size / 2e6 <= args.max_mb
    singles = {name: result[name]["select_score"] for name in args.runs if fits(name)}
    pairs = {" + ".join(p): result[" + ".join(p)]["select_score"] for p in sets if len(p) == 2 and all(map(fits, p))}
    chosen = None
    if singles:
        chosen = max(singles, key=singles.get)
        if pairs and max(pairs.values()) >= singles[chosen] + 0.01:
            chosen = max(pairs, key=pairs.get)
        if result[chosen]["select_score"] <= result["before"]["select_score"]:
            chosen = "before"
    for part in ("select", "test"):
        print(f"\n{part} patients, clean photos" + ("  (only reported, nothing was chosen on them)" if part == "test" else ""))
        for name, entry in result.items():
            r = entry[part]["clean"]
            decay = r["findings"]["caries"]
            print(f"{name:58s} {entry['megabytes']:6.1f} MB  score {entry['select_score']:.3f} | AUROC {r['mean_AUROC']:.3f} AP {r['mean_average_precision']:.3f}"
                  f" | decay sens {decay['sensitivity_recall']} spec {decay['specificity']} prec {decay['precision']}"
                  f" | false decay worn {r['false_decay']['worn teeth without decay']['share']} all {r['false_decay']['all teeth known to be free of decay']['share']}"
                  f" | status right {r['tooth_status']['all teeth with a known status']['share']}")
    print("\nchosen on the select patients:", chosen)
    if args.out:
        args.out.write_text(json.dumps(dict(chosen=chosen, max_mb=args.max_mb, models=result), indent=1))


if __name__ == "__main__":
    main()
