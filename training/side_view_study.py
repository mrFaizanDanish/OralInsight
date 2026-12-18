"""Can the app tell a side view photographed in a mirror (stored reversed) from an ordinary one?

Reversed: IOP-Compass left and right views (the dentists' numbers show it). Ordinary: side views whose file name
states the side. Features: the tooth detector's own description of the photo (tooth_pipeline.photo_features), so no
further model is needed. Photos of the same person stay together. Because each kind comes from its own source, a good
score may partly mean "knows the source". So that a photo is taken for a reversed one only when it really looks like
those, the classifier also learns direct photos of every other view and usual photos from the web and from a practice,
and it is kept simple (C=0.01): of all strengths tried on the tune patients and on direct photos from the internet
this one leaves the most room between the two kinds.
Every training photo is also learned in COPIES damaged versions (bad_photos.damage), because compression and noise change
the description: learned from clean photos only, the classifier missed nearly every reversed photo of chat-app size.
The features of the whole-photo model were tried first: they left 1-3 of 86 tune photos on the wrong side and took
direct photos with lips for reversed ones.

Usage: python training/side_view_study.py OUT.npz
"""
import csv
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from bad_photos import damage
from common import APP, DATA
sys.path[:0] = [str(APP / "web"), str(APP)]
import engine  # noqa: E402
import side_view  # noqa: E402
from tooth_pipeline import photo_features  # noqa: E402


COPIES = 3


def photos():
    for part in ("train", "val"):
        for path in sorted((DATA / "datasets" / "teeth_iop_seg" / "images" / part).glob("IOP_*")):
            view, number = re.match(r"IOP_(\w+?)_(\d+)", path.stem).groups()
            if view in ("Left", "Right") and (part == "val" or int(number) % 2):
                yield path, 1, "iop" + number, part
    for row in csv.DictReader(open(DATA / "data" / "selected" / "manifest.csv")):
        if "_Lateral" in row["source"]:
            person = re.search(r"anonymous_(\d+[-_]\d+[-_]\d+)", row["source"])
            key = person[1].replace("_", "-") if person else row["photo_id"]
            yield DATA / "data" / "selected" / row["file"], 0, key, "val" if sum(map(ord, key)) % 5 == 0 else "train"


def direct_photos():
    """Photos of the training patients that are not side views and surely not stored reversed: front, upper and lower views
    with and without lip retractors, and every third clinic photo."""
    for row in csv.DictReader(open(DATA / "data" / "selected" / "manifest.csv")):
        if "_Lateral" not in row["source"]:
            person = re.search(r"anonymous_(\d+[-_]\d+[-_]\d+)", row["source"])
            key = person[1].replace("_", "-") if person else row["photo_id"]
            if sum(map(ord, key)) % 5:
                yield DATA / "data" / "selected" / row["file"], 0, key, "direct"
    for path in sorted((DATA / "datasets" / "teeth_fdi_photos" / "images" / "train").iterdir())[::3]:
        yield path, 0, path.stem, "direct"


def usual_photos():
    """Training photos of DentalAI (photos from the web, many of smiling mouths) and AlphaDent (a dental practice), side views
    among them. Nobody states whether one of them is stored reversed; they stand for the photos people usually have, which the
    app must not turn round without a reason."""
    files = {path.name: path for source in ("dentalai", "alphadent") for path in (DATA / "external_data" / source).rglob("*")
             if path.suffix.lower() in (".jpg", ".jpeg", ".png")}
    names = {Path(row["image"]).name for row in csv.DictReader(open(DATA / "datasets" / "teeth_lesions" / "labels.csv"))
             if row["source"] in ("dentalai", "alphadent") and row["split"] == "train"}
    for name in sorted(names & files.keys()):
        yield files[name], 0, files[name].stem, "usual"


def damaged(image, rng):
    """A damaged copy. Some are made small first, as messengers do."""
    if rng.random() < 0.4:
        scale = rng.uniform(360, 900) / max(image.size)
        if scale < 1:
            image = image.resize((max(32, round(image.width * scale)), max(32, round(image.height * scale))), Image.LANCZOS)
    return Image.fromarray(damage(np.array(image), 1.0, rng))


def fit(x, y):
    """Weights and bias for the raw features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced").fit(scaler.transform(x), y)
    weights = model.coef_[0] / scaler.scale_
    return weights, model.intercept_[0] - float(weights @ scaler.mean_)


def main():
    """Fits models/side_view.npz on the training patients only, so that the held-out patients can test the whole app."""
    copies_of = {"train": COPIES, "direct": COPIES, "usual": 1, "val": 0}
    rows = [(*row, copy) for row in (*photos(), *direct_photos(), *usual_photos()) for copy in range(1 + copies_of[row[3]])]

    def picture(row):
        image = ImageOps.exif_transpose(Image.open(row[0])).convert("RGB")
        return damaged(image, random.Random(f"{row[0].stem} {row[4]}")) if row[4] else image

    features = []
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), 64):
            features += [photo_features(engine.get_detector(), image) for image in pool.map(picture, rows[start:start + 64])]
    x, y = np.stack(features), np.array([row[1] for row in rows])
    part, copies = np.array([row[3] for row in rows]), np.array([row[4] for row in rows])
    out = Path(sys.argv[1])
    np.savez(out, x=x, y=y, part=part, copy=copies, path=[str(row[0]) for row in rows], person=[row[2] for row in rows])
    weights, bias = fit(x[part != "val"], y[part != "val"])
    np.savez(out.with_name("side_view.npz"), weights=weights, bias=bias)
    model = side_view.SideModel(weights, bias)
    chance = np.array([model.reversed_probability(row) for row in x[part == "val"]])
    truth = y[part == "val"] == 1
    print("side views", int((np.isin(part, ("train", "val")) & (copies == 0)).sum()), "other views", int(((part == "direct") & (copies == 0)).sum()),
          "usual photos", int(((part == "usual") & (copies == 0)).sum()),
          "damaged copies", int((copies > 0).sum()), "held out", len(truth))
    print("held out, reversed:", int(truth.sum()), "swapped", int((chance[truth] >= side_view.SWAP).sum()))
    print("held out, ordinary:", int((~truth).sum()), "swapped", int((chance[~truth] >= side_view.SWAP).sum()),
          "shown for checking", int((chance[~truth] > 1 - side_view.SURE).sum()))


if __name__ == "__main__":
    main()
