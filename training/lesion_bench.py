"""Tooth-finding scores of an app folder on the held-out close-ups: normal, worn and damaged photos.

Usage: python training/lesion_bench.py APP_FOLDER [--out results/lesion.json] [--parts select,test]
  e.g. python training/lesion_bench.py ../OralInsight_v2 --out ../results/baseline_lesion.json

Uses the app's own models, cut-offs and rules. "select" patients may be used for choices; "test" patients
are only reported. Worn teeth are AlphaDent teeth with an outlined worn area (labels_wear.csv); calling one
of them decayed when the dentists outlined no decay there is a false decay reading.
No dataset used here labels stains, so staining can only be judged through worn teeth and by eye.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import DATA
import lesion_data
from lesion_data import FINDINGS, SET
from evaluate_lesion import finding_metrics, grade_metrics


def _jpeg(image, quality):
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def _scale(image, factor):
    return np.clip(image * np.asarray(factor, np.float32), 0, 255).astype(np.uint8)


def _small(image, side):
    h, w = image.shape[:2]
    f = side / max(h, w)
    return cv2.resize(cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)


DAMAGE = {   # close-ups are 256 pixels long; images are RGB
    "clean": lambda im, rng: im,
    "jpeg": lambda im, rng: _jpeg(im, 12),
    "blur": lambda im, rng: cv2.GaussianBlur(im, (0, 0), 3.0),
    "noise": lambda im, rng: np.clip(im + rng.normal(0, 25, im.shape), 0, 255).astype(np.uint8),
    "dark": lambda im, rng: _scale(im, (0.4,) * 3),
    "yellow": lambda im, rng: _scale(im, (1.1, 0.95, 0.6)),
    "low_resolution": lambda im, rng: _small(im, 64),
}


def crops(frame, damage):
    def load(path):
        with Image.open(SET / path) as source:
            image = np.asarray(source.convert("RGB"))
        rng = np.random.default_rng(int(hashlib.sha256(path.encode()).hexdigest()[:8], 16))
        return Image.fromarray(DAMAGE[damage](image, rng))
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(load, frame.crop_path))


def score(tp, members, images, fdis):
    """Averaged finding scores, and the grades of the first model that has them."""
    total, grades = {}, None
    for model, transform, ckpt in members:
        parts, grade_parts = [], []
        for start in range(0, len(images), 256):
            x = torch.stack([transform(image) for image in images[start:start + 256]])
            binary, multi = tp.lesion_scores(model, ckpt, x, tp.tooth_type_onehot(fdis[start:start + 256]))
            parts.append(binary); grade_parts.append(multi)
        for name in parts[0]:
            total.setdefault(name, []).append(torch.cat([p[name] for p in parts]).numpy())
        if grades is None and grade_parts[0] is not None:
            grades = (torch.cat(grade_parts).numpy(), list(ckpt["multiclass_classes"]))
    return {name: np.mean(values, 0) for name, values in total.items()}, grades


def report(tp, frame, scores, grades, rules):
    cutoffs = dict(rules["cutoffs"], crack=rules["crack_cutoff"])
    out = {"teeth": len(frame), "findings": {k: finding_metrics(scores[k], frame[k].to_numpy(), cutoffs[k]) for k in FINDINGS}}
    each = out["findings"].values()
    out["mean_AUROC"] = round(float(np.mean([m["AUROC"] for m in each if "AUROC" in m])), 4)
    out["mean_average_precision"] = round(float(np.mean([m["average_precision"] for m in each if "average_precision" in m])), 4)
    rows = [{k: float(scores[k][i]) for k in scores} for i in range(len(frame))]
    extra = {"rules": rules} if "wear_rule" in rules else {}
    status = np.array([tp.tooth_status(row, rules["cutoffs"], **extra) for row in rows])
    alpha, denta = (frame.source == "alphadent").to_numpy(), (frame.source == "dentalai").to_numpy()
    none = lambda keys: (frame[list(keys)] == 0).all(axis=1).to_numpy()
    clean = (alpha & none(("caries", "filling", "crown"))) | (denta & none(("caries", "cavity")))
    worn = (frame.abrasion == 1).to_numpy()
    share = lambda mask, hit: {"share": round(float(hit[mask].mean()), 4) if mask.any() else None, "teeth": int(mask.sum())}
    caries = (frame.caries == 1).to_numpy()
    out["tooth_status"] = {
        "sound teeth read as Sound": share(clean, status == "Sound"),
        "decayed teeth flagged (any finding)": share(caries, status != "Sound"),
        "decayed teeth named Carious": share(caries, status == "Carious"),
        "fillings named Restored": share((frame.filling == 1).to_numpy(), status == "Restored"),
        "crowns named Crowned": share((frame.crown == 1).to_numpy(), status == "Crowned"),
        "all teeth with a known status": share(*_known(frame, alpha, status)),
    }
    out["false_decay"] = {
        "worn teeth without decay": share(worn & (frame.caries == 0).to_numpy(), status == "Carious"),
        "strongly worn teeth without decay (a quarter of the close-up or more)":
            share((frame.abrasion_share >= 0.25).to_numpy() & (frame.caries == 0).to_numpy(), status == "Carious"),
        "other AlphaDent teeth without decay": share(alpha & ~worn & (frame.caries == 0).to_numpy(), status == "Carious"),
        "all teeth known to be free of decay": share((frame.caries == 0).to_numpy(), status == "Carious"),
    }
    if grades is not None:
        out["remaining_structure"] = grade_metrics(frame, grades[0], grades[1])
    return out


def _known(frame, alpha, status):
    """AlphaDent teeth carry all of decay, filling and crown, so their full status is known."""
    truth = np.where(frame.crown == 1, "Crowned", np.where((frame.caries == 1) & (frame.filling == 1), "Both",
            np.where(frame.filling == 1, "Restored", np.where(frame.caries == 1, "Carious", "Sound"))))
    hit = (status == truth) | ((truth == "Both") & np.isin(status, ("Carious", "Restored")))
    return alpha, hit


def load_frame():
    frame = lesion_data.load(verbose=False)
    wear = pd.read_csv(SET / "labels_wear.csv").drop_duplicates("crop_path").set_index("crop_path")
    frame["abrasion"] = frame.crop_path.map(wear.abrasion).fillna(-1).astype("float32")
    frame["abrasion_share"] = frame.crop_path.map(wear.abrasion_share).fillna(0.0)
    return frame


def load_app(folder):
    spec = importlib.util.spec_from_file_location("app_tooth_pipeline", folder / "tooth_pipeline.py")
    tp = importlib.util.module_from_spec(spec)
    sys.modules["app_tooth_pipeline"] = tp
    spec.loader.exec_module(tp)
    rules = joblib.load(folder / "models" / "lesion_stacker.pkl")
    members = [tp.load_lesion_model(folder / "models" / "tooth_lesion_model.pt")]
    if rules.get("ensemble"):
        members.append(tp.load_lesion_model(folder / "models" / "tooth_lesion_model_2.pt"))
    return tp, members, rules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parts", default="select,test")
    args = parser.parse_args()
    tp, members, rules = load_app(args.app.resolve())
    frame = load_frame()
    result = {"app": args.app.resolve().name, "cutoffs": dict(rules["cutoffs"], crack=rules["crack_cutoff"])}
    for part in args.parts.split(","):
        rows = frame[frame.role == part].reset_index(drop=True)
        fdis = [int(v) if str(v).isdigit() else 0 for v in rows.fdi]
        result[part] = {}
        for name in DAMAGE:
            scores, grades = score(tp, members, crops(rows, name), fdis)
            result[part][name] = r = report(tp, rows, scores, grades, rules)
            print(f"{part:6s} {name:14s} AUROC {r['mean_AUROC']:.3f} AP {r['mean_average_precision']:.3f} | decay: sens "
                  f"{r['findings']['caries']['sensitivity_recall']} spec {r['findings']['caries']['specificity']} prec {r['findings']['caries']['precision']}"
                  f" | false decay: worn {r['false_decay']['worn teeth without decay']} all {r['false_decay']['all teeth known to be free of decay']['share']}"
                  f" | status right {r['tooth_status']['all teeth with a known status']['share']}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
