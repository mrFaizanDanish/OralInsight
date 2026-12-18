"""Check the training data: unreadable files, exact duplicates, patients on both sides of a split,
and label problems. Usage: python training/data_audit.py   ->  training_runs/data_audit.json
"""
import collections
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from common import DATA, OUT, WORKERS, held_out_part
import tooth_pipeline as tp

SET = DATA / "datasets" / "teeth_lesions"
IOP = DATA / "datasets" / "teeth_iop_full"
FINDINGS = ("caries", "cavity", "crack", "filling", "crown")


def fingerprint(path):
    """md5 of the file, or None when the image cannot be read."""
    try:
        with Image.open(path) as image:
            image.load()
        return hashlib.md5(Path(path).read_bytes()).hexdigest()
    except Exception:
        return None


def main():
    report = {}
    frames = [pd.read_csv(SET / n, dtype=str, keep_default_na=False)
              for n in ("labels.csv", "labels_extra.csv", "labels_zenodo_neg.csv") if (SET / n).is_file()]
    f = pd.concat(frames, ignore_index=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        f["md5"] = list(pool.map(fingerprint, [str(SET / p) for p in f.crop_path]))
    groups = [g for _, g in f[f.md5.duplicated(keep=False) & f.md5.notna()].groupby("md5")]
    train, val = set(f[f.split == "train"].group), set(f[f.split == "val"].group)
    v = f[f.split == "val"]
    parts = v.group.map(held_out_part)
    report["lesion_crops"] = {
        "rows": len(f), "by_source": f.source.value_counts().to_dict(),
        "unreadable_images": int(f.md5.isna().sum()),
        "repeated_file_paths": int(f.crop_path.duplicated().sum()),
        "exact_duplicate_images": int(f.md5.duplicated().sum()),
        "duplicate_sets_on_both_sides_of_the_split": sum(g.split.nunique() > 1 for g in groups),
        "duplicate_sets_with_conflicting_caries_label": sum(g.caries.nunique() > 1 for g in groups),
        "patients_in_both_train_and_held_out": len(train & val),
        "train_positives": {c: int(((f[c] == "1") & (f.split == "train")).sum()) for c in FINDINGS},
        "train_known_negatives": {c: int(((f[c] == "0") & (f.split == "train")).sum()) for c in FINDINGS},
    }
    report["lesion_held_out_split"] = {
        part: dict(crops=int((parts == part).sum()), patients=int(v.group[parts == part].nunique()),
                   **{c: int(((v[c] == "1") & (parts == part)).sum()) for c in FINDINGS})
        for part in ("tune", "test")
    }
    images = sorted((IOP / "images" / "train").iterdir()) + sorted((IOP / "images" / "val").iterdir())
    with ThreadPoolExecutor(WORKERS) as pool:
        hashes = list(pool.map(fingerprint, [str(p) for p in images]))
    per_tooth, no_label, out_of_range = collections.Counter(), 0, 0
    for path in images:
        label = IOP / "labels" / path.parent.name / (path.stem + ".txt")
        if not label.is_file():
            no_label += 1
            continue
        for line in label.read_text().split("\n"):
            if line.strip():
                c, x, y, w, h = line.split()[:5]
                per_tooth[tp.FDI_CLASSES[int(c)]] += 1
                x, y, w, h = map(float, (x, y, w, h))
                out_of_range += not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1)
    patient = lambda p: p.stem.rsplit("_", 1)[1]
    train_p = {patient(p) for p in (IOP / "images" / "train").iterdir()}
    val_p = {patient(p) for p in (IOP / "images" / "val").iterdir()}
    report["detector_photos"] = {
        "photos": len(images), "unreadable_images": sum(h is None for h in hashes),
        "exact_duplicate_images": len(hashes) - len(set(hashes)), "photos_without_labels": no_label,
        "boxes_out_of_range": out_of_range, "train_patients": len(train_p), "held_out_patients": len(val_p),
        "patients_in_both_train_and_held_out": len(train_p & val_p),
        "held_out_tune_test_patients": dict(collections.Counter(held_out_part(p) for p in val_p)),
        "boxes_of_rarest_teeth": dict(sorted(per_tooth.items(), key=lambda kv: kv[1])[:4]),
        "boxes_of_most_common_teeth": dict(sorted(per_tooth.items(), key=lambda kv: -kv[1])[:2]),
    }
    cases = pd.read_csv(DATA / "data" / "dataset.csv", dtype=str, keep_default_na=False)
    manifest = pd.read_csv(DATA / "data" / "selected" / "manifest.csv", dtype=str)
    stem = lambda s: Path(str(s).replace("\\", "/")).stem
    used = dict(zip(f[f.source == "zenodo"].image.map(stem), f[f.source == "zenodo"].split))
    overlap = manifest.source.map(stem).map(used)
    report["case_photos"] = {
        "cases": len(cases), "by_source": cases.source.value_counts().to_dict(),
        "case_photos_also_in_lesion_training_data": int((overlap == "train").sum()),
        "case_photos_in_lesion_held_out_data": int((overlap == "val").sum()),
        "note": "Case-level scores of the lesion-based findings are optimistic for the overlapping photos.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_audit.json").write_text(json.dumps(report, indent=1, default=int))
    print(json.dumps(report, indent=1, default=int))


if __name__ == "__main__":
    main()
