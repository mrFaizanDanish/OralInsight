"""Training photos that all follow one rule: the patient's right side is on the left of the picture.

Front views, direct views of one jaw and mouth-mirror views taken from the front all follow that rule. The
IOP-Compass side views do not: they were photographed in a mirror and stored reversed (front teeth of the
left side at the right edge). A detector trained on both learns two opposite rules, numbers ordinary side
photos with the wrong side (54 of 80 photos whose side the publisher states) and mixes sides in
three-quarter views. Here those side views are turned back left-to-right. The tooth numbers stay as the
dentists gave them, because turning a mirror picture back shows the same teeth as they really stand.
Photos of one jaw that were stored upside down (about 25) are left out. Whether a new photo is reversed is
decided afterwards by the app, for the photo as a whole.

Usage: python training/build_one_direction.py      writes datasets/teeth_one_direction
"""
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2

from common import DATA

SOURCES = {"iop": (DATA / "datasets" / "teeth_iop_seg", {"train": "train", "val": "val"}),
           "fdi": (DATA / "datasets" / "teeth_fdi_photos", {"train": "train", "tune": "val_fdi"})}
OUT = DATA / "datasets" / "teeth_one_direction"


def direction(rows):
    """+1 patient's right on the picture's left, -1 reversed, 0 cannot be told."""
    right = [r[1] for r in rows if r[0] // 8 in (0, 3)]
    left = [r[1] for r in rows if r[0] // 8 in (1, 2)]
    if right and left:
        return 1 if sum(right) / len(right) < sum(left) / len(left) else -1
    front = [r[1] for r in rows if r[0] % 8 <= 2]
    back = [r[1] for r in rows if r[0] % 8 >= 4]
    if not front or not back:
        return 0
    front_is_left = sum(front) / len(front) < sum(back) / len(back)
    return 1 if front_is_left == bool(left) else -1


def one(job):
    name, image, label, folder = job
    lines = [line.split() for line in label.read_text().splitlines() if line.strip()]
    rows = [(int(v[0]), sum(map(float, v[1::2])) / (len(v) // 2)) for v in lines]
    jaws = {r[0] // 8 < 2 for r in rows}
    way = direction(rows)
    if way < 0 and len(jaws) == 1 and len(rows) >= 6:
        return f"{name} {folder}: left out (one jaw, upside down)"
    target, text = OUT / "images" / folder / f"{name}_{image.name}", OUT / "labels" / folder / f"{name}_{label.name}"
    if way < 0:
        picture = cv2.imread(str(image), cv2.IMREAD_COLOR)
        cv2.imwrite(str(target.with_suffix(".jpg")), picture[:, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
        lines = [[v[0], *(f"{1 - float(x):.6f}" if i % 2 == 0 else x for i, x in enumerate(v[1:]))] for v in lines]
    else:
        target.symlink_to(image.resolve())
    text.write_text("\n".join(" ".join(v) for v in lines) + "\n")
    return f"{name} {folder}: {'turned back' if way < 0 else 'as it was'}"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    jobs = []
    for name, (source, parts) in SOURCES.items():
        for part, folder in parts.items():
            (OUT / "images" / folder).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / folder).mkdir(parents=True, exist_ok=True)
            for image in sorted((source / "images" / part).iterdir()):
                jobs.append((name, image, source / "labels" / part / (image.stem + ".txt"), folder))
    with ThreadPoolExecutor(8) as pool:
        done = Counter(pool.map(one, jobs))
    for line, count in sorted(done.items()):
        print(f"{count:6d}  {line}")
    (OUT / "build_summary.json").write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
