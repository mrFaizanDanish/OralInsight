"""Score tooth detectors on the 455 photos of the 91 held-out IOP patients, with the app's own clean-up.

Usage: python training/compare_detectors.py NAME=weights.pt[@imgsz] [NAME=weights.pt ...] [--device cpu]
Each detector is scored on the tune half (used to choose) and the test half (reported only).
Reports: teeth found, teeth numbered correctly, wrong arch, false boxes.
"""
import json
import sys
from collections import Counter

from PIL import Image

from common import DATA, DEVICE, OUT, held_out_part
import tooth_pipeline as tp

# Prefer the set built from the official release: it holds all 455 photos of the held-out patients
# (the earlier set had 195 of them), with boxes taken from the expert outlines.
VAL = DATA / "datasets" / "teeth_iop_seg"
if not (VAL / "images" / "val").is_dir():
    VAL = DATA / "datasets" / "teeth_iop_full"


def iou(a, b):
    return tp._iou(a, b)


def score(weights, device, part=None, imgsz=640):
    """part: None = all held-out photos, "tune" or "test" = that half of the held-out patients."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    total = Counter()
    for image_path in sorted((VAL / "images" / "val").iterdir()):
        if part and held_out_part(image_path.stem.rsplit("_", 1)[1]) != part:
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        truth = []
        for line in (VAL / "labels" / "val" / (image_path.stem + ".txt")).read_text().split("\n"):
            values = line.split()
            if len(values) > 5:   # an outline: its box is the outline's extent
                xs, ys = [float(v) for v in values[1::2]], [float(v) for v in values[2::2]]
                truth.append((tp.FDI_CLASSES[int(values[0])],
                              (min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height)))
            elif len(values) == 5:
                c, x, y, w, h = map(float, values)
                truth.append((tp.FDI_CLASSES[int(c)], ((x - w / 2) * width, (y - h / 2) * height,
                                                      (x + w / 2) * width, (y + h / 2) * height)))
        found = tp.detector_detections(model, image, device=device, imgsz=imgsz)
        used = set()
        total["teeth"] += len(truth)
        for fdi, box in truth:
            best = max(((iou(box, t.xyxy), n) for n, t in enumerate(found)), default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1]); total["found"] += 1
                predicted = found[best[1]].fdi
                total["numbered_right"] += predicted == fdi
                if predicted != fdi:
                    total["wrong_arch" if (predicted < 30) != (fdi < 30) else
                          "off_by_one" if abs(tp._arch_slot(predicted) - tp._arch_slot(fdi)) == 1 else "other_wrong"] += 1
        total["false_boxes"] += len(found) - len(used)
    return {
        "teeth": total["teeth"], "numbered_right": total["numbered_right"], "found": total["found"],
        "found_%": round(100 * total["found"] / total["teeth"], 2),
        "missed_%": round(100 - 100 * total["found"] / total["teeth"], 2),
        "numbered_right_of_found_%": round(100 * total["numbered_right"] / total["found"], 2),
        "found_and_numbered_right_%": round(100 * total["numbered_right"] / total["teeth"], 2),
        "wrong_arch": total["wrong_arch"], "off_by_one": total["off_by_one"],
        "other_wrong": total["other_wrong"], "false_boxes": total["false_boxes"],
    }


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if "=" in a]
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else DEVICE
    results = {}
    for item in args:   # NAME=weights.pt or NAME=weights.pt@960 for a detector that runs at 960 pixels
        name, weights = item.split("=", 1)
        weights, _, size = weights.partition("@")
        size = int(size or 640)
        results[name] = {part: score(weights, device, part, size) for part in ("tune", "test")}
        results[name]["imgsz"] = size
        for part in ("tune", "test"):
            print(name, part, json.dumps(results[name][part]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    previous = json.loads((OUT / "detector_comparison.json").read_text()) if (OUT / "detector_comparison.json").is_file() else {}
    previous.update(results)
    (OUT / "detector_comparison.json").write_text(json.dumps(previous, indent=1))
