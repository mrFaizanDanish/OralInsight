"""Add tooth crops from the Zenodo photos that carry no caries marks.

The official Zenodo record holds 6,265 photos; dentists marked caries on 2,245 of them and the
first build used only those. The other ~4,000 photos (mostly front and side views of the same
patients) show no marked caries, so their teeth are extra "no visible caries" examples in exactly
the views the first build had least of.

This is an experiment: the paper could not be read to confirm every unmarked photo was reviewed,
so a model trained with these crops is kept only if it scores better on the unchanged held-out teeth.
Only training patients are used.  Usage: python training/build_zenodo_negatives.py
Writes datasets/teeth_lesions/crops/zenodo_neg/ and labels_zenodo_neg.csv.
"""
import hashlib
from collections import Counter

import pandas as pd
from PIL import Image

from common import DATA, MODELS, describe
import tooth_pipeline as tp

SET = DATA / "datasets" / "teeth_lesions"
ROOT = DATA / "external_data" / "zenodo_full" / "Dataset"
COLUMNS = ["crop_path", "source", "image", "group", "fdi", "arch", "tooth_type", "det_conf",
           "caries", "cavity", "crack", "filling", "crown", "split", "remaining_structure", "crack_visual"]


def group_split(group):
    value = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") / 2**64
    return "train" if value < 0.9 else "val"


def main():
    print(describe(), flush=True)
    from ultralytics import YOLO
    detector = YOLO(str(MODELS / "tooth_detector.pt"))
    marked = {p.stem for p in (ROOT / "Annotations" / "Labelme").rglob("*.json")}
    out_dir = SET / "crops" / "zenodo_neg"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, count, seen = [], Counter(), set()
    for image_path in sorted((ROOT / "Images").rglob("*.jpg")):
        stem = image_path.stem
        if stem in marked or stem in seen:
            continue
        seen.add(stem)
        parts = stem.split("_")
        group = "_".join(parts[:2]) if len(parts) > 1 else stem
        if group_split(group) != "train":
            count["held_out_patient_skipped"] += 1
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if max(image.size) > 1600:   # same working size as the first build
            scale = 1600 / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        detections = tp.detector_detections(detector, image)
        count["photos"] += 1
        count["view_" + image_path.parent.name] += 1
        for tooth in detections:
            crop_path = f"crops/zenodo_neg/{stem}_{tooth.fdi}.jpg"
            tp.tooth_crop(image, tooth.xyxy).save(SET / crop_path, format="JPEG", quality=92)
            quadrant, position = divmod(tooth.fdi, 10)
            rows.append(dict(
                crop_path=crop_path, source="zenodo_neg", image=image_path.name, group=group, fdi=tooth.fdi,
                arch="Maxillary" if quadrant in (1, 2) else "Mandibular",
                tooth_type="Anterior" if position <= 3 else "Premolar" if position <= 5 else "Molar",
                det_conf=tooth.confidence, caries=0, cavity=-1, crack=-1, filling=-1, crown=-1,
                split="train", remaining_structure="", crack_visual=""))
        count["crops"] += len(detections)
        if count["photos"] % 500 == 0:
            print(dict(count), flush=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(SET / "labels_zenodo_neg.csv", index=False)
    print("FINISHED", dict(count), flush=True)


if __name__ == "__main__":
    main()
