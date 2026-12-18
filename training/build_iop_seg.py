"""Build the detector training set from the official IOP-Compass v4 release, with tooth outlines.

The earlier set (datasets/teeth_iop_full) kept only a box per tooth, shrank photos to 1,024 pixels and
used 195 of the 455 photos of the held-out patients. This build keeps:
  - the expert outline of every tooth (YOLO segmentation labels), which also gives exact boxes;
  - photos up to 1,280 pixels on the long side;
  - every photo of every patient: 4,510 for training, all 455 of the 91 held-out patients for scoring.
The held-out patients are the same as before, so no patient moves between training and scoring.

Usage: python training/build_iop_seg.py   ->  datasets/teeth_iop_seg/
"""
import io
import json
import zipfile
from collections import Counter
from multiprocessing import Pool

from PIL import Image

from common import DATA, held_out_part
import tooth_pipeline as tp

ZIP = DATA / "external_data" / "iop_compass" / "IOP-Compass-v4.zip"
OLD = DATA / "datasets" / "teeth_iop_full"
NEW = DATA / "datasets" / "teeth_iop_seg"
LONG_SIDE = 1280


def convert(stems):
    archive = zipfile.ZipFile(ZIP)
    held_out = {p.stem.rsplit("_", 1)[1] for p in (OLD / "images" / "val").iterdir()}
    count = Counter()
    for stem in stems:
        patient = stem.rsplit("_", 1)[1]
        base = f"IOP-Compass-v3/Patient_{patient}/{stem}"
        split = "val" if patient in held_out else "train"
        meta = json.loads(archive.read(base + ".json"))
        image = Image.open(io.BytesIO(archive.read(base + ".png"))).convert("RGB")
        width, height = image.size
        lines = []
        for tooth in meta["teeth"]:
            count["class_" + str(tooth.get("class_name"))] += 1
            try:
                fdi = int(tooth["FDI_NUM"])
            except (TypeError, ValueError):
                count["tooth_without_number"] += 1
                continue
            if fdi not in tp.FDI_CLASSES:
                count["number_outside_11_48"] += 1
                continue
            contours = tooth.get("contours") or [tooth.get("contour") or []]
            contour = max(contours, key=len)   # a tooth in several pieces: keep its largest outline
            if len(contour) < 3:
                count["tooth_without_outline"] += 1
                continue
            points = " ".join(f"{min(max(x / width, 0), 1):.5f} {min(max(y / height, 0), 1):.5f}" for x, y in contour)
            lines.append(f"{tp.FDI_CLASSES.index(fdi)} {points}")
        if not lines:
            count["photo_without_teeth"] += 1
            continue
        scale = LONG_SIDE / max(width, height)
        if scale < 1:
            image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
        image.save(NEW / "images" / split / (stem + ".jpg"), quality=92)
        (NEW / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + "\n")
        count["photos_" + split] += 1
        count["teeth_" + split] += len(lines)
    return count


def main():
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (NEW / sub).mkdir(parents=True, exist_ok=True)
    stems = sorted(n.rsplit("/", 1)[1][:-4] for n in zipfile.ZipFile(ZIP).namelist() if n.endswith(".png"))
    with Pool(6) as pool:
        total = sum(pool.map(convert, [stems[i::24] for i in range(24)]), Counter())
    names = "\n".join(f"  {i}: '{fdi}'" for i, fdi in enumerate(tp.FDI_CLASSES))
    (NEW / "data.yaml").write_text(f"path: {NEW}\ntrain: images/train\nval: images/val\nnc: 32\nnames:\n{names}\n")
    held_out = {p.stem.rsplit("_", 1)[1] for p in (NEW / "images" / "val").iterdir()}
    total["held_out_patients_select"] = sum(held_out_part(p) == "tune" for p in held_out)
    total["held_out_patients_test"] = sum(held_out_part(p) == "test" for p in held_out)
    (NEW / "build_summary.json").write_text(json.dumps(dict(total), indent=1))
    print(json.dumps(dict(total), indent=1))


if __name__ == "__main__":
    main()
