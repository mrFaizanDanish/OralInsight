"""Train a larger tooth detector (YOLO11 with outlines, 32 FDI classes) that also copes with poor photos.

Usage: python training/train_detector_robust.py [weights] [imgsz] [batch] [epochs] [run_name]
  e.g. python training/train_detector_robust.py yolo11m-seg.pt 960 6 30
       python training/train_detector_robust.py --check     writes mirrored sample photos to look at

Differences from train_detector.py:
  - half of the training photos are damaged (training/bad_photos.py): JPEG 4-90, blur, noise, dark, bright,
    low contrast, yellow and blue casts, low resolution; also random crops, zoom and small rotations;
  - half of the photos are mirrored, and their tooth numbers are swapped with them (11 <-> 21, 36 <-> 46);
  - half of the photos of one jaw are turned upside down with their numbers unchanged. That is how the same jaw
    looks in a mouth mirror: near and far change places, left and right do not. The IOP photos are nearly all
    direct views and the clinic photos mostly mirror views; without this the two sets confused the model
    (after 4 passes it found fewer teeth than before in direct photos of the lower jaw);
  - one rule for left and right in all photos (build_one_direction.py);
  - fewer four-photo mosaics, because a tooth's number depends on the whole mouth around it.
  - 2,222 more clinic photos with numbered teeth, many with missing teeth (build_fdi_photos.py).
The "tune" parts of the held-out photos pick the best epoch; the "test" parts are never looked at.
Re-running resumes an unfinished run. It may then use another batch size (a larger card): the weights are still
updated after the same number of photos (nbs). DETECTOR_WORKERS sets the number of loading processes.
"""
import os
import random
import sys
from copy import copy

import cv2
import numpy as np
import yaml

from common import DATA, DEVICE, OUT, describe, held_out_part
from bad_photos import MIRROR_CLASS, damage

from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import colorstr

WORKERS = int(os.environ.get("DETECTOR_WORKERS", "8"))
SET = DATA / "datasets" / "teeth_one_direction"      # both photo sets; written by build_one_direction.py
NAMES = DATA / "datasets" / "teeth_iop_seg" / "data.yaml"


class MirrorMouth:
    """Mirror the photo and give every tooth the number it has in the mirrored mouth."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, labels):
        if random.random() < self.p:
            labels["img"] = np.ascontiguousarray(labels["img"][:, ::-1])
            width = 1 if labels["instances"].normalized else labels["img"].shape[1]
            labels["instances"].convert_bbox(format="xywh")
            labels["instances"].fliplr(width)
            labels["cls"] = MIRROR_CLASS[labels["cls"].astype(int)].astype(labels["cls"].dtype)
        return labels


class MouthMirrorView:
    """Direct view of one jaw to mouth-mirror view and back; photos showing both jaws stay as they are."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, labels):
        upper = labels["cls"].ravel().astype(int) < 16      # classes 0-15 are teeth 11-28
        if len(upper) >= 4 and (upper.all() or not upper.any()) and random.random() < self.p:
            labels["img"] = np.ascontiguousarray(labels["img"][::-1])
            height = 1 if labels["instances"].normalized else labels["img"].shape[0]
            labels["instances"].convert_bbox(format="xywh")
            labels["instances"].flipud(height)
        return labels


class BadPhoto:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, labels):
        if random.random() < self.p:
            labels["img"] = damage(labels["img"])
        return labels


class ToothDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment:   # before the last step, which packs the photo into a tensor
            transforms.transforms[-1:-1] = [MouthMirrorView(), MirrorMouth(), BadPhoto()]
        return transforms


class ToothTrainer(SegmentationTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":
            return super().build_dataset(img_path, mode, batch)
        return ToothDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True, hyp=self.args,
                            rect=False, cache=self.args.cache or None, single_cls=False, stride=32, pad=0.0,
                            prefix=colorstr("train: "), task=self.args.task, data=self.data)


def data_file():
    config = yaml.safe_load(NAMES.read_text())
    tune = [str(p) for p in sorted((SET / "images" / "val").iterdir()) if held_out_part(p.stem.rsplit("_", 1)[1]) == "tune"]
    tune += [str(p) for p in sorted((SET / "images" / "val_fdi").iterdir())]
    (OUT / "teeth_all_tune.txt").write_text("\n".join(tune) + "\n")
    config.update(path=str(SET), train=str(SET / "images" / "train"), val=str(OUT / "teeth_all_tune.txt"))
    path = OUT / "teeth_all_tune.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


SETTINGS = dict(
    fliplr=0.0, flipud=0.0,          # MirrorMouth does the mirroring, with the numbers swapped
    mosaic=0.4, close_mosaic=8, degrees=8.0, translate=0.12, scale=0.45, perspective=0.0002,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, amp=True, cos_lr=True, patience=0, seed=0, cache=False, workers=WORKERS,
    optimizer="AdamW", lr0=0.0006, lrf=0.02, weight_decay=0.0005, warmup_epochs=1.0, plots=False,
)


def check():
    """Draw training samples before and after mirroring, with their numbers."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    import tooth_pipeline as tp
    args = get_cfg(overrides=dict(task="segment", imgsz=960, **{**SETTINGS, "mosaic": 0.0}))
    dataset = ToothDataset(img_path=[str(SET / "images" / "val"), str(SET / "images" / "val_fdi")], imgsz=960, augment=True,
                           hyp=args, stride=32, task="segment", data=check_det_dataset(str(data_file())))
    def jaw(labels):
        upper = labels["cls"].ravel() < 16
        return "both" if upper.any() and not upper.all() else "upper" if upper.all() else "lower"
    wanted = [(source, kind) for source in ("iop_", "fdi_") for kind in ("upper", "lower")] + [("iop_IOP_Left", "both"), ("iop_IOP_Right", "both")]
    rows = []
    for source, kind in wanted:
        index = [i for i, l in enumerate(dataset.labels) if l["im_file"].rsplit("/", 1)[1].startswith(source) and len(l["cls"]) > 8 and jaw(l) == kind][7]
        row = []
        for mouth_mirror, mirrored, damaged in ((0, 0, 0), (1, 0, 0), (1, 1, 1)):
            steps = dataset.transforms.transforms
            steps[-4].p, steps[-3].p, steps[-2].p = mouth_mirror, mirrored, damaged
            item = dataset[index]
            image = np.ascontiguousarray(item["img"].numpy().transpose(1, 2, 0)[..., ::-1])
            for cls, (x, y, w, h) in zip(item["cls"].ravel().int().tolist(), (item["bboxes"] * 960).tolist()):
                cv2.rectangle(image, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), (0, 200, 0), 2)
                cv2.putText(image, str(tp.FDI_CLASSES[cls]), (int(x) - 18, int(y) + 8), 0, 0.9, (0, 0, 255), 3)
            row.append(cv2.resize(image, (440, 440)))
        rows.append(np.hstack(row))
    cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "mirror_check.jpg", np.vstack(rows))


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else "yolo11m-seg.pt"
    imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 960
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    name = sys.argv[5] if len(sys.argv) > 5 else f"robust_{weights.split('/')[-1].split('.')[0]}_{imgsz}"
    print(describe(), name, flush=True)
    last = OUT / name / "weights" / "last.pt"
    if last.is_file() and not (OUT / name / "DONE").is_file():
        YOLO(str(last)).train(trainer=ToothTrainer, resume=True, batch=batch, workers=WORKERS)   # nbs stays as it was
    else:
        pretrained = DATA / "pretrained" / weights
        YOLO(str(pretrained if pretrained.is_file() else weights)).train(
            trainer=ToothTrainer, data=str(data_file()), imgsz=imgsz, batch=batch, epochs=epochs, nbs=batch * 4,
            device=0 if DEVICE == "cuda" else "cpu", project=str(OUT), name=name, exist_ok=True, **SETTINGS)
    (OUT / name / "DONE").write_text("finished\n")
    print("FINISHED", OUT / name / "weights" / "best.pt", flush=True)


if __name__ == "__main__":
    check() if sys.argv[1:2] == ["--check"] else main()
