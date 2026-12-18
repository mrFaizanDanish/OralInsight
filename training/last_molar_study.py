"""How much free space is in front of a last molar that stands behind missing teeth, when it is a 7 and when it is an 8?
Labels of the training patients only. Source of EIGHT_SPACE in tooth_pipeline.py.

Usage: python training/last_molar_study.py BENCH_FOLDER
"""
import math
import sys
from collections import defaultdict

from PIL import Image

from common import DATA

sys.path.insert(0, sys.argv[1])
import bench  # noqa: E402

LIMITS = (float("-inf"), 0.5, 1, 1.5, 2, 2.5, float("inf"))


def size(box):
    return math.sqrt((box[2] - box[0]) * (box[3] - box[1]))


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


spaces, photos = defaultdict(list), 0
for name in ("teeth_iop_seg", "teeth_fdi_photos"):
    images = {path.stem: path for path in (DATA / "datasets" / name / "images" / "train").iterdir()}
    for labels in sorted((DATA / "datasets" / name / "labels" / "train").glob("*.txt")):
        if labels.stem not in images:
            continue
        teeth = {fdi: box for fdi, box, _ in bench.read_truth(labels, *Image.open(images[labels.stem]).size)}
        photos += 1
        for quadrant in (10, 20, 30, 40):
            last = next((n for n in (7, 8) if quadrant + n in teeth), None)
            before = next((n for n in range(6, 0, -1) if quadrant + n in teeth), None)
            if last is None or before is None or before == last - 1:
                continue
            molar, other = teeth[quadrant + last], teeth[quadrant + before]
            spaces[before, last].append((math.dist(centre(molar), centre(other)) - (size(molar) + size(other)) / 2) / size(molar))

print(f"{photos} photos of training patients. Quarters by free space in widths of the last molar (it is a 7 / it is an 8):")
for before in range(6, 0, -1):
    counts = [[sum(low <= s < high for s in spaces[before, last]) for last in (7, 8)] for low, high in zip(LIMITS, LIMITS[1:])]
    print(f"behind a {before}: " + "  ".join(f"{low} to {high}: {a}/{b}" for (a, b), low, high in zip(counts, LIMITS, LIMITS[1:])))
