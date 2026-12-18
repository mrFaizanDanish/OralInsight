"""The tooth-crop table used to train and score the lesion model, with every row given a role.

Roles (always by patient, never by crop):
  train  - used to fit the model
  dev    - ~8% of the training patients: choose the best epoch and the finding cut-offs
  select - half of the originally held-out patients: decide whether a new model replaces the old one
  test   - the other half of the held-out patients: reported scores only, never used for a choice

The original model was trained on the train+dev patients and tuned on select+test, so select and
test are the only crops no model has trained on.

Cleaning applied to the training rows:
  - crops whose image is byte-identical to a dev/select/test crop are removed (leak);
  - AlphaDent photos that appear again under another patient number are removed from training when
    their twin is in dev/select/test;
  - identical crops with contradicting labels are removed; other exact duplicates are kept once;
  - of the unmarked Zenodo photos only front and side views are used (see build_zenodo_negatives.py):
    the original model flags 0.5-0.7% of their teeth as carious, against 5% of teeth known to be
    clean, but 7-16% on unmarked occlusal photos, which may simply not have been reviewed.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import DATA, WORKERS, held_out_part, is_dev_patient

SET = DATA / "datasets" / "teeth_lesions"
FINDINGS = ("caries", "cavity", "crack", "filling", "crown")
GRADES = ("High", "Medium", "Low", "Very low")


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def load(extra=("labels_extra.csv", "labels_zenodo_neg.csv"), verbose=True):
    base = pd.read_csv(SET / "labels.csv", keep_default_na=False, dtype=str)
    base["origin"] = "first_build"
    frames = [base]
    for name in extra:
        if (SET / name).is_file():
            more = pd.read_csv(SET / name, keep_default_na=False, dtype=str)
            more["origin"] = name
            frames.append(more)
    frame = pd.concat(frames, ignore_index=True)
    unmarked_occlusal = (frame.source == "zenodo_neg") & ~frame.image.str.contains("Frontal|Lateral", case=False)
    frame = frame[~unmarked_occlusal].reset_index(drop=True)

    # remaining structure: hand grades first, then grades computed from DentalAI outlines
    frame["remaining_source"] = frame.remaining_structure.map(lambda v: "hand" if v else "")
    frame.loc[frame.origin == "labels_extra.csv", "remaining_source"] = "computed"
    computed_file = SET / "labels_remaining_computed.csv"
    if computed_file.is_file():
        computed = pd.read_csv(computed_file, dtype=str).set_index("crop_path").remaining_computed
        fill = (frame.remaining_structure == "") & frame.crop_path.isin(computed.index)
        frame.loc[fill, "remaining_structure"] = frame.loc[fill, "crop_path"].map(computed)
        frame.loc[fill, "remaining_source"] = "computed"

    held_out = frame.split == "val"
    frame["role"] = "train"
    frame.loc[held_out, "role"] = frame.loc[held_out, "group"].map(held_out_part).map({"tune": "select", "test": "test"})
    dev = ~held_out & frame.group.map(is_dev_patient)
    frame.loc[dev, "role"] = "dev"
    frame = frame[~((frame.role != "train") & (frame.origin != "first_build"))].reset_index(drop=True)   # scoring uses detector crops only

    with ThreadPoolExecutor(WORKERS) as pool:
        frame["md5"] = list(pool.map(_md5, [SET / p for p in frame.crop_path]))
    before = len(frame)
    scored = set(frame.loc[frame.role != "train", "md5"])
    leak = (frame.role == "train") & frame.md5.isin(scored)

    alpha = DATA / "external_data" / "alphadent" / "images"
    twin = pd.Series(False, index=frame.index)
    if alpha.is_dir():
        photos = [p for p in alpha.rglob("*.jpg")]
        with ThreadPoolExecutor(WORKERS) as pool:
            photo_md5 = dict(zip((f"{p.parent.name}/{p.name}" for p in photos), pool.map(_md5, photos)))
        is_alpha = frame.source == "alphadent"
        frame.loc[is_alpha, "photo_md5"] = frame.loc[is_alpha, "image"].map(photo_md5)
        scored_photos = set(frame.loc[is_alpha & (frame.role != "train"), "photo_md5"].dropna())
        twin = is_alpha & (frame.role == "train") & frame.photo_md5.isin(scored_photos)

    label_key = frame[list(FINDINGS)].astype(str).agg("|".join, axis=1)
    sets = frame[frame.role == "train"].assign(key=label_key).groupby("md5").key.nunique()
    conflicting = (frame.role == "train") & frame.md5.isin(sets[sets > 1].index)
    repeated = (frame.role == "train") & frame.duplicated("md5", keep="first") & ~conflicting
    frame = frame[~(leak | twin | conflicting | repeated)].reset_index(drop=True)
    if verbose:
        print(f"lesion crops: {before} rows; removed from training: {int(leak.sum())} identical to a scored crop, "
              f"{int(twin.sum())} from AlphaDent photos repeated under another patient, "
              f"{int(conflicting.sum())} identical crops with contradicting labels, {int(repeated.sum())} repeats", flush=True)
        print("rows by role:", frame.role.value_counts().to_dict(), flush=True)
        print("training rows by source:", frame[frame.role == "train"].source.value_counts().to_dict(), flush=True)
    for name in FINDINGS + ("crack_visual",):
        values = pd.to_numeric(frame[name], errors="coerce").fillna(-1)
        frame[name] = values.where(values.isin([0, 1]), -1).astype("float32")   # -1 = not labelled
    return frame
