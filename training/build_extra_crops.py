"""Add tooth crops the first build could not make: DentalAI teeth the detector did not find.

DentalAI comes with every tooth outlined by its annotators. The first build cut crops only where
the detector found a tooth, which dropped 688 close-up photos entirely, and with them most of the
cavity and crack examples. This script cuts those teeth from the annotators' own outlines.

It also computes a remaining-structure grade for every outlined DentalAI tooth: the share of the
tooth outline covered by outlined caries or cavity (GRADES below). The grades are computed from the
annotators' outlines, not given by a dentist; on the 201 hand-graded DentalAI teeth the share has
a median of 0% for High, 7% for Medium and 33% for Low.

New crops are cut for training patients only; the held-out crops stay exactly as they were, so
scores before and after remain comparable.  Usage: python training/build_extra_crops.py
Writes crops/dentalai_gt/, labels_extra.csv and labels_remaining_computed.csv.
"""
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATA, MODELS, describe
import tooth_pipeline as tp

SET = DATA / "datasets" / "teeth_lesions"
SOURCE = DATA / "external_data" / "dentalai"
CLASSES = {"caries": "caries", "cavity": "cavity", "crack": "crack"}
COLUMNS = ["crop_path", "source", "image", "group", "fdi", "arch", "tooth_type", "det_conf",
           "caries", "cavity", "crack", "filling", "crown", "split", "remaining_structure", "crack_visual"]


GRADES = ((0.04, "High"), (0.22, "Medium"), (0.50, "Low"), (2.0, "Very low"))   # upper limits of lost share


def grade(lost_share):
    return next(name for limit, name in GRADES if lost_share < limit)


def group_split(group):   # same rule as the first build: 90% of patients train, 10% held out
    value = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") / 2**64
    return "train" if value < 0.9 else "val"


def polygon_mask(points, size):
    mask = Image.new("1", size, 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in points], fill=1)
    return np.asarray(mask)


def main():
    print(describe(), flush=True)
    from ultralytics import YOLO
    detector = YOLO(str(MODELS / "tooth_detector.pt"))
    out_dir = SET / "crops" / "dentalai_gt"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, computed, count = [], [], Counter()
    for split in ("train", "valid", "test"):
        for image_path in sorted((SOURCE / split / "img").glob("*.jpg")):
            stem = image_path.stem
            group = stem.split("_jpg", 1)[0]
            if group == stem:
                group = stem.split("_", 1)[0]
            training = group_split(group) == "train"
            data = json.loads((SOURCE / split / "ann" / f"{image_path.name}.json").read_text())
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            teeth, lesions, outlines = [], [], []
            for item in data.get("objects", []):
                points = item.get("points", {}).get("exterior", [])
                title = str(item.get("classTitle", "")).lower()
                if len(points) < 3:
                    continue
                if title == "tooth":
                    xs, ys = [p[0] for p in points], [p[1] for p in points]
                    box = (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
                    if box[2] - box[0] >= 12 and box[3] - box[1] >= 12:
                        teeth.append(box)
                        outlines.append(polygon_mask(points, image.size))
                elif title in CLASSES:
                    mask = polygon_mask(points, image.size)
                    if mask.any():
                        lesions.append((CLASSES[title], mask, int(mask.sum())))
            if not teeth:
                continue
            count["photos"] += 1
            detections = tp.detector_detections(detector, image)
            labels = [dict(caries=0, cavity=0, crack=0) for _ in teeth]
            for name, mask, area in lesions:   # same rule as the first build: a lesion belongs to the
                shares = []                    # tooth holding most of it (>=30%), or any holding >=50%
                for x1, y1, x2, y2 in teeth:
                    inside = mask[max(0, int(y1)):int(np.ceil(y2)), max(0, int(x1)):int(np.ceil(x2))]
                    shares.append(inside.sum() / area)
                for index, share in enumerate(shares):
                    if share >= 0.3 and (share == max(shares) or share >= 0.5):
                        labels[index][name] = 1
            decay = np.zeros(image.size[::-1], dtype=bool)
            for name, mask, _ in lesions:
                if name in ("caries", "cavity"):
                    decay |= mask
            for index, (box, label) in enumerate(zip(teeth, labels)):
                outline = outlines[index]
                lost = float((outline & decay).sum()) / max(1, int(outline.sum()))
                match = max(detections, key=lambda t: tp._iou(box, t.xyxy), default=None)
                matched = match is not None and tp._iou(box, match.xyxy) >= 0.5
                if matched:   # the first build already has this tooth: only its grade is new
                    count["already_found_by_detector"] += 1
                    computed.append(dict(crop_path=f"crops/dentalai/{stem}_{match.fdi}.jpg",
                                         remaining_computed=grade(lost), lost_share=round(lost, 4)))
                    continue
                if not training:
                    continue
                crop_path = f"crops/dentalai_gt/{stem}_t{index}.jpg"
                tp.tooth_crop(image, box).save(SET / crop_path, format="JPEG", quality=92)
                rows.append(dict(crop_path=crop_path, source="dentalai_gt", image=f"{split}/{image_path.name}",
                                 group=group, fdi="", arch="", tooth_type="", det_conf="",
                                 **label, filling=-1, crown=-1, split="train",
                                 remaining_structure=grade(lost), crack_visual=""))
                count["grade_" + grade(lost)] += 1
                count["added"] += 1
                for name, value in label.items():
                    count["added_" + name] += value
            if count["photos"] % 300 == 0:
                print(dict(count), flush=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(SET / "labels_extra.csv", index=False)
    known = set(pd.read_csv(SET / "labels.csv", usecols=["crop_path"], dtype=str).crop_path)
    computed = pd.DataFrame(computed).drop_duplicates("crop_path")
    computed = computed[computed.crop_path.isin(known)]
    computed.to_csv(SET / "labels_remaining_computed.csv", index=False)
    print("computed grades for existing crops:", computed.remaining_computed.value_counts().to_dict(), flush=True)
    print("FINISHED", dict(count), flush=True)


if __name__ == "__main__":
    main()
