"""Mark which AlphaDent tooth close-ups show wear (abrasion), so the lesion model can learn that a worn or
stained tooth is not a decayed one.

AlphaDent's dentists outlined 6,366 worn areas, but the first build of the close-ups skipped that label.
The close-ups' positions were not stored either, so this finds each close-up again in its photo: the same
detector proposes the boxes and the stored picture confirms the right one.
Writes datasets/teeth_lesions/labels_wear.csv (crop_path, abrasion, abrasion_share, match_error).

Usage: python training/build_wear_labels.py
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import DATA, DEVICE, describe
import tooth_pipeline as tp

SET = DATA / "datasets" / "teeth_lesions"
ALPHA = DATA / "external_data" / "alphadent"
MAX_ERROR = 9.0        # mean grey-level difference between the stored close-up and the one cut again
INSIDE = 0.5           # a worn area belongs to a tooth when at least half of it lies in the tooth's box


def small(image):
    return np.asarray(image.convert("L").resize((48, 48), Image.Resampling.BILINEAR), np.float32)


def load(name):
    with Image.open(ALPHA / "images" / name) as source:
        image = source.convert("RGB")
    if max(image.size) > 1600:      # as in the first build
        scale = 1600 / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    return name, image


def worn_areas(name, size):
    areas = []
    for line in (ALPHA / "labels" / name).with_suffix(".txt").read_text().splitlines():
        values = line.split()
        if len(values) >= 7 and values[0] == "0":
            points = np.array(values[1:], float).reshape(-1, 2) * size
            mask = Image.new("1", size, 0)
            ImageDraw.Draw(mask).polygon([tuple(p) for p in points], fill=1)
            areas.append(np.asarray(mask))
    return areas


def main():
    from ultralytics import YOLO
    print(describe(), flush=True)
    labels = pd.read_csv(SET / "labels.csv", dtype=str, keep_default_na=False)
    labels = labels[labels.source == "alphadent"]
    detector = YOLO(str(DATA / "models" / "tooth_detector_original.pt"))
    rows = []
    photos = list(labels.groupby("image"))
    with ThreadPoolExecutor(6) as pool:
        for number, ((_, part), (name, image)) in enumerate(zip(photos, pool.map(load, [n for n, _ in photos]))):
            result = detector.predict(image, conf=0.1, iou=0.9, imgsz=640, device=DEVICE, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            looks = [small(tp.crop_with_margin(image, tuple(box))) for box in boxes]
            areas = worn_areas(name, image.size)
            for crop_path in part.crop_path:
                with Image.open(SET / crop_path) as crop:
                    wanted = small(crop)
                errors = [float(np.abs(look - wanted).mean()) for look in looks] or [999.0]
                best = int(np.argmin(errors))
                if errors[best] > MAX_ERROR:
                    rows.append((crop_path, -1, 0.0, round(errors[best], 2)))
                    continue
                x1, y1, x2, y2 = boxes[best]
                left, top, right, bottom = max(0, math.floor(x1)), max(0, math.floor(y1)), math.ceil(x2), math.ceil(y2)
                covered, worn = 0, 0
                for area in areas:
                    inside = int(area[top:bottom, left:right].sum())
                    if inside >= INSIDE * max(1, int(area.sum())):
                        worn, covered = 1, covered + inside
                rows.append((crop_path, worn, round(covered / max(1, (bottom - top) * (right - left)), 4), round(errors[best], 2)))
            if number % 200 == 0:
                print(f"  {number}/{len(photos)} photos", flush=True)
    table = pd.DataFrame(rows, columns=["crop_path", "abrasion", "abrasion_share", "match_error"])
    table.to_csv(SET / "labels_wear.csv", index=False)
    joined = table.merge(labels[["crop_path", "caries"]], on="crop_path")
    print("close-ups:", len(table), "| not matched:", int((table.abrasion < 0).sum()), "| worn:", int((table.abrasion == 1).sum()),
          "| worn and not decayed:", int(((joined.abrasion == 1) & (joined.caries == "0")).sum()), flush=True)


if __name__ == "__main__":
    main()
