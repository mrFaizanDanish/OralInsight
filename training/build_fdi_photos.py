"""Prepare the second set of numbered-tooth photos ("Intraoral Tooth Numbering FDI", Roboflow user dentalmate6v,
CC BY 4.0): 1,213 clinic photos with mirrors, retractors, whole-mouth views and many missing teeth.

  - The download holds up to three altered copies of each photo, squeezed to a square. The copies of one
    photo, and photos with neighbouring camera numbers (often the same patient), always stay together.
    80% of these groups are for training, 10% "tune", 10% "test". The held-out parts use one copy per photo.
  - Photos are stretched back to 4:3.
  - The set has loose boxes but no outlines. For the training photos, outlines come from the app's present
    detector where it sees the same tooth, otherwise an oval in the box is used. The tooth NUMBER always
    comes from the dentists' label. Held-out photos keep their original boxes untouched.

Usage: python training/build_fdi_photos.py      writes datasets/teeth_fdi_photos/
"""
import hashlib
import re
import shutil
from collections import Counter

import cv2
import numpy as np
import yaml

from common import DATA, DEVICE, describe
import tooth_pipeline as tp

SOURCE = DATA / "external_data" / "fdi_frallex" / "x"
SET = DATA / "datasets" / "teeth_fdi_photos"
SIZE = (1024, 768)


def part_of(group):
    value = int.from_bytes(hashlib.sha256(("fdi-photos:" + group).encode()).digest()[:8], "big") / 2**64
    return "train" if value < 0.8 else "tune" if value < 0.9 else "test"


def group_of(stem):
    number = re.search(r"IMG_(\d+)", stem)
    return f"IMG{int(number[1]) // 20}" if number else re.sub(r"_(upper|lower).*", "", stem)


def read(label_path, names):
    teeth = []
    for line in label_path.read_text().splitlines():
        values = list(map(float, line.split()))
        name = names[int(values[0])]
        if name not in map(str, tp.FDI_CLASSES):      # two typing errors in the set ("327" and "56")
            return None
        if len(values) == 5:
            x, y, w, h = values[1:]
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        else:
            points = np.array(values[1:]).reshape(-1, 2)
            box = (*points.min(0), *points.max(0))
        teeth.append((tp.FDI_CLASSES.index(int(name)), np.clip(box, 0, 1) * (SIZE * 2)))
    numbers = [t[0] for t in teeth]
    return teeth if teeth and len(set(numbers)) == len(numbers) else None   # a number used twice = unclear labels


def oval(box):
    x1, y1, x2, y2 = box
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return np.stack([(x1 + x2) / 2 + np.cos(angle) * (x2 - x1) / 2 * 0.95, (y1 + y2) / 2 + np.sin(angle) * (y2 - y1) / 2 * 0.95], 1)


def corners(box):
    x1, y1, x2, y2 = box
    return np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


def main():
    from ultralytics import YOLO
    print(describe(), flush=True)
    names = yaml.safe_load((SOURCE / "data.yaml").read_text())["names"]
    detector = YOLO(str(DATA.parent / "OralInsight_web_task" / "OralInsight_v2" / "models" / "tooth_detector.pt"))
    shutil.rmtree(SET, ignore_errors=True)
    seen, count = set(), Counter()
    for path in sorted(p for p in SOURCE.rglob("*.jpg") if p.parent.name == "images"):
        stem = path.name.split(".rf.")[0]
        part = part_of(group_of(stem))
        if part != "train" and stem in seen:
            continue
        teeth = read(path.parent.parent / "labels" / (path.stem + ".txt"), names)
        if teeth is None:
            count["left out: unclear numbers"] += 1
            continue
        seen.add(stem)
        image = cv2.resize(cv2.imread(str(path)), SIZE, interpolation=cv2.INTER_CUBIC)
        outlines = {}
        if part == "train":
            result = detector.predict(image, conf=0.15, iou=0.6, agnostic_nms=True, imgsz=960, retina_masks=True, device=DEVICE, verbose=False)[0]
            found = [(box, xy) for box, xy in zip(result.boxes.xyxy.cpu().numpy(), result.masks.xy if result.masks else []) if len(xy) >= 6]
            pairs = sorted(((tp._iou(box, f[0]), i, j) for i, (_, box) in enumerate(teeth) for j, f in enumerate(found)), reverse=True)
            used = set()
            for overlap, i, j in pairs:
                if overlap >= 0.45 and i not in outlines and j not in used:
                    outlines[i] = found[j][1]; used.add(j)
        name = f"{stem}__{path.stem[-6:]}"
        (SET / "images" / part).mkdir(parents=True, exist_ok=True); (SET / "labels" / part).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(SET / "images" / part / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = []
        for i, (cls, box) in enumerate(teeth):
            points = outlines.get(i, oval(box) if part == "train" else corners(box))
            points = points[::max(1, len(points) // 60)] / SIZE
            lines.append(f"{cls} " + " ".join(f"{v:.5f}" for v in np.clip(points, 0, 1).ravel()))
            count[f"{part}: teeth"] += 1; count[f"{part}: outline from the detector"] += i in outlines
        (SET / "labels" / part / f"{name}.txt").write_text("\n".join(lines) + "\n")
        count[f"{part}: photos"] += 1
    print(dict(count), flush=True)


if __name__ == "__main__":
    main()
