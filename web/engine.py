"""The AI behind Oral Insight: photo in, teeth, findings, suggestions, plan and report out.

The same functions, cut-offs and rules as in the first version of the app, without any page code.
Nothing here knows about a user: every function gets what it needs and returns its result, and the
only thing kept in memory is the loaded models.
"""
from __future__ import annotations

import base64
import html
import io
import logging
import os
import sys
import threading
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

os.environ["YOLO_AUTOINSTALL"] = "false"             # nothing is installed while the app runs
BASE_DIR = Path(__file__).resolve().parents[1]      # the models and the AI code stand beside this folder
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import side_view
from train_photo_model import EVAL_TF, FIELDS, build_model, make_eval_tf
from treatment_rules import consistency_notes, estimate_exam, plan_confidence, recommend
from tooth_pipeline import (
    NUMBER_SURE,
    best_device, Detections, detector_detections, draw_numbered_boxes, ensemble_probabilities, find_gaps,
    finding_confidence, finding_margin, gap_findings, load_lesion_model, photo_features, swap_side, tooth_findings,
    ToothDetection, ToothGap,
)

log = logging.getLogger("oral_insight")
# The detector library looks for the internet when it loads and, if it finds it, reports anonymous usage
# statistics to its maker. This app stays on this computer.
os.environ["YOLO_OFFLINE"] = "true"
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
DEVICE = best_device()  # the GPU when the machine has one, otherwise the CPU

PHOTO_MODEL = BASE_DIR / "photo_model.pt"
RECOMMENDER = BASE_DIR / "recommender.pkl"
TOOTH_DETECTOR = BASE_DIR / "models" / "tooth_detector.pt"
LESION_MODEL = BASE_DIR / "models" / "tooth_lesion_model.pt"
LESION_MODEL_2 = BASE_DIR / "models" / "tooth_lesion_model_2.pt"   # optional second model, averaged in
LESION_STACKER = BASE_DIR / "models" / "lesion_stacker.pkl"
SIDE_MODEL = BASE_DIR / "models" / "side_view.npz"

MANUAL_FIELDS = ["Caries_Depth", "Pulp_Status", "Occlusal_Load"]
MANUAL_HELP = {
    "Caries_Depth": "From the X-ray or clinical exam",
    "Pulp_Status": "From the pulp test or X-ray",
    "Occlusal_Load": "From the patient's bite and grinding history",
}
OPTION_ORDER = {
    "Caries_Depth": ["None", "Shallow", "Moderate", "Deep", "NA"],
    "Pulp_Status": ["Vital", "Non-vital", "Endo-treated", "NA"],
    "Occlusal_Load": ["Low", "Moderate", "High"],
}
FIELD_GROUPS = {
    "Tooth": ["Arch", "Tooth_Type", "Tooth_Status"],
    "Structure": ["Remaining_Structure", "Cusp_Involvement", "Crack_Lines"],
    "Surroundings": ["Missing_Span", "Adjacent_Teeth", "Esthetic_Concern"],
}
INPUT_ORDER = [field for fields in FIELD_GROUPS.values() for field in fields] + MANUAL_FIELDS

MAX_PIXELS = 120_000_000      # far above any phone or clinic camera; stops a small file that unpacks to gigabytes
MIN_SIDE = 32                 # below this there is nothing to see
PREVIEW_SIDE = 1600           # longest side of the copy shown in the browser; the analysis uses the full photo
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# The detector keeps its working state on the model object, so only one photo may pass through it at a time.
_detector_lock = threading.Lock()


class PhotoError(ValueError):
    """The upload cannot be used; the message is written for the person who uploaded it."""


def label(field: str) -> str:
    return field.replace("_", " ")


# ------------------------------------------------------------------ models (loaded once)
@lru_cache(maxsize=None)
def get_photo_model():
    ckpt = torch.load(PHOTO_MODEL, map_location="cpu", weights_only=False)
    backbone = ckpt.get("backbone")
    img_size = ckpt.get("img_size")
    net, heads = build_model(backbone=backbone, img_size=img_size, pretrained=False)
    net.load_state_dict(ckpt["net"])
    heads.load_state_dict(ckpt["heads"])
    net.eval().to(DEVICE); heads.eval().to(DEVICE)
    eval_tf = (
        make_eval_tf(backbone, img_size, ckpt.get("mean"), ckpt.get("std"))
        if backbone and img_size else EVAL_TF
    )
    return net, heads, eval_tf


@lru_cache(maxsize=None)
def get_lesion_models():
    """Expert-trained per-tooth lesion model plus the per-tooth finding rules, if present."""
    if not LESION_MODEL.is_file() or not LESION_STACKER.is_file():
        return None
    rules = joblib.load(LESION_STACKER)
    members = [load_lesion_model(LESION_MODEL, DEVICE)]
    if rules.get("ensemble") and LESION_MODEL_2.is_file():
        members.append(load_lesion_model(LESION_MODEL_2, DEVICE))
    return members, rules


@lru_cache(maxsize=None)
def get_side_model():
    """Recognises side views stored reversed. It belongs to a detector trained on photos that all have the
    patient's right side on the left (see side_view.py); without it the detector's numbers stay as they are."""
    return side_view.SideModel.load(SIDE_MODEL) if SIDE_MODEL.is_file() else None


@lru_cache(maxsize=None)
def get_recommender():
    return joblib.load(RECOMMENDER)


@lru_cache(maxsize=None)
def get_detector():
    from ultralytics import YOLO

    return YOLO(str(TOOTH_DETECTOR))   # detector_detections puts it on DEVICE and uses its trained image size


def load_models():
    """Load everything and run it once, so that the first photo is as fast as the next."""
    missing = [path.name for path in (PHOTO_MODEL, RECOMMENDER) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Model files are missing: " + ", ".join(missing))
    get_recommender()
    get_lesion_models()
    blank = Image.new("RGB", (640, 480), (120, 60, 60))
    predict_photo(blank)
    if TOOTH_DETECTOR.is_file():
        with _detector_lock:
            detector_detections(get_detector(), blank)


def ordered_options(field: str) -> list:
    """The doctor-entered options in a clinical order instead of alphabetical."""
    available = get_recommender()["category_options"][field]
    first = [o for o in OPTION_ORDER[field] if o in available]
    return first + [o for o in available if o not in first]


@lru_cache(maxsize=None)
def field_options() -> dict:
    """Every choice of every field, in the order it is shown."""
    return {**{field: list(FIELDS[field]) for field in INPUT_ORDER if field in FIELDS},
            **{field: ordered_options(field) for field in MANUAL_FIELDS}}


# ------------------------------------------------------------------ photo
def _eight_bit(img: Image.Image) -> Image.Image:
    """Greyscale photos with more than 8 bits per pixel, scaled so that they do not turn plain white."""
    values = np.asarray(img, dtype=np.float32)
    if img.mode == "F":
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        values = (np.nan_to_num(values, nan=low) - low) / max(high - low, 1e-6) * 255
    elif values.max(initial=0) > 255:
        values = values / 65535 * 255
    return Image.fromarray(values.clip(0, 255).astype("uint8"), "L")


def _pillow_open(source):
    """Pillow's own Image.open. Ultralytics replaces it with one that, for any file it cannot read, tries to
    install a package from the internet; this app must never do that."""
    patches = sys.modules.get("ultralytics.utils.patches")
    return getattr(patches, "_image_open", Image.open)(source)


def open_photo(data: bytes) -> Image.Image:
    """Open a photo upright (phone photos store their rotation separately), as plain RGB."""
    if not data:
        raise PhotoError("This file is empty. Please choose another photo.")
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1", b"avif"):
        raise PhotoError("HEIC photos cannot be opened. Please save or export the photo as JPG first.")
    try:
        img = _pillow_open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            raise PhotoError("This photo has too many pixels. Please use a smaller copy.")
        img.load()
    except PhotoError:
        raise
    except Image.DecompressionBombError:
        raise PhotoError("This photo has too many pixels. Please use a smaller copy.") from None
    except UnidentifiedImageError:
        raise PhotoError("This file is not a photo that can be opened. Please use a JPG or PNG.") from None
    except Exception:   # a damaged file can fail in many ways inside the decoder
        raise PhotoError("This photo is damaged and cannot be opened. Please use another copy.") from None
    if min(img.size) < MIN_SIDE:
        raise PhotoError("This photo is too small to show teeth. Please use a larger one.")
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:   # unreadable camera data: use the photo as stored
        log.warning("unreadable EXIF data ignored")
    if img.mode == "F" or img.mode.startswith("I"):
        img = _eight_bit(img)
    return img.convert("RGB")


def preview_url(img: Image.Image) -> str:
    """A browser-sized copy. Sent back because browsers cannot show every format that is accepted."""
    copy = img.copy()
    copy.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    copy.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def predict_photo(img: Image.Image) -> dict:
    """Return {field: (value, confidence)} for the 9 photo fields."""
    net, heads, eval_tf = get_photo_model()
    x = eval_tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    out = {}
    with torch.inference_mode():
        feat = net(x)
        flipped_feat = net(torch.flip(x, dims=[3]))
        for field, head in heads.items():
            probs = (torch.softmax(head(feat), dim=1)[0]
                     + torch.softmax(head(flipped_feat), dim=1)[0]) * 0.5
            i = int(probs.argmax())
            out[field] = (FIELDS[field][i], float(probs[i]))
    return out


def confidence_level(probability: float) -> str:
    return "High" if probability >= 0.85 else "Moderate" if probability >= 0.6 else "Low"


def settle_sides_of_photo(detections, img: Image.Image):
    """The teeth with left and right settled for the whole photo, and whether that is uncertain."""
    model = get_side_model()
    if model is None:
        return detections, False
    teeth, features = [(t.fdi, t.xyxy) for t in detections], None
    if side_view.view_of(teeth) == "side":
        with _detector_lock:
            features = photo_features(get_detector(), img)
    swap, uncertain = side_view.settle(teeth, features, model)
    if swap:
        before = detections
        detections = Detections(sorted((replace(t, fdi=swap_side(t.fdi)) for t in before), key=lambda t: t.fdi))
        detections.faint, detections.jaw_uncertain = before.faint, before.jaw_uncertain
    return detections, uncertain


def predict_tooth_pipeline(img: Image.Image) -> dict | None:
    """Find and number the teeth, then read each tooth's own findings."""
    lesion = get_lesion_models()
    if not TOOTH_DETECTOR.is_file() or not lesion:
        return None
    with _detector_lock:
        detections = detector_detections(get_detector(), img)
    if not detections:
        return None
    detections, side_uncertain = settle_sides_of_photo(detections, img)

    members, rules = lesion
    lesion_teeth = [
        dict(fdi=tooth.fdi, **probs)
        for tooth, probs in zip(detections, ensemble_probabilities(members, img, detections))
    ]
    return {**describe_teeth(detections, lesion_teeth, rules), "side_uncertain": side_uncertain,
            "jaw_uncertain": detections.jaw_uncertain}


def describe_teeth(detections, lesion_teeth, rules) -> dict:
    """Findings and confidence of every tooth, the missing teeth, and the tooth to open on."""
    findings = {
        tooth["fdi"]: tooth_findings(
            tooth, rules["stackers"], rules["cutoffs"], rules["crack_cutoff"],
            grade_from_model=rules.get("grade_from_model", False),
        )
        for tooth in lesion_teeth
    }
    confidence = {
        tooth["fdi"]: finding_confidence(tooth, rules["cutoffs"], rules["crack_cutoff"])
        for tooth in lesion_teeth
    }
    # Open on the tooth that looks most affected: a tooth read as damaged comes before a
    # sound one, then the score furthest above its own cut-off (cut-offs differ per finding).
    cutoffs = rules["cutoffs"]

    def affected(tooth):
        return findings[tooth["fdi"]]["Tooth_Status"] != "Sound", finding_margin(tooth, cutoffs)

    most_affected = max(lesion_teeth, key=affected)
    # Missing teeth: a free number with real space between two found teeth can be selected too.
    status_by_fdi = {fdi: found["Tooth_Status"] for fdi, found in findings.items()}
    gaps = [gap for gap in find_gaps(detections) if gap.fdi not in findings]
    return {
        "detections": detections,
        "gaps": gaps,
        "gap_findings": {gap.fdi: gap_findings(gap, status_by_fdi) for gap in gaps},
        "findings": findings,
        "confidence": confidence,
        "lesion_teeth": lesion_teeth,
        "default_fdi": most_affected["fdi"],
    }


def mouth_suggestions(tooth_result, material_map):
    """A provisional plan for every tooth that needs one, from the automatic findings and estimated exam values."""
    rows, untouched = [], 0
    teeth = [(fdi, found, False) for fdi, found in tooth_result["findings"].items()]
    teeth += [(fdi, found, True) for fdi, found in tooth_result.get("gap_findings", {}).items()]
    for fdi, found, is_gap in sorted(teeth, key=lambda item: item[0]):
        case = dict(found, **estimate_exam(found))
        plan, reasons = recommend(case)
        if plan == "No treatment":
            untouched += 1
            continue
        if is_gap:
            finding = f"Missing ({found.get('Missing_Span', '')} span)"
        else:
            finding = found["Tooth_Status"]
            if found["Tooth_Status"] != "Sound":
                finding += f", {found['Remaining_Structure'].lower()} structure left"
            if found.get("Crack_Lines") == "Present":
                finding += ", crack"
        levels = tooth_result.get("confidence", {}).get(fdi, {})
        material = material_map.get(plan, "")
        rows.append({"fdi": fdi, "gap": is_gap, "finding": finding, "plan": plan,
                     "material": "" if material in ("", "None") else material,
                     "why": "; ".join(reasons[:2]), "check": "Low" in levels.values()})
    return rows, untouched


def analyse(data: bytes) -> dict:
    """Everything the page needs to know about one photo."""
    img = open_photo(data)
    detected = predict_photo(img)
    whole = {field: value for field, (value, _) in detected.items()}
    whole_levels = {field: confidence_level(score) for field, (_, score) in detected.items()}
    try:
        result = predict_tooth_pipeline(img)
    except (FileNotFoundError, OSError, RuntimeError, ValueError, KeyError):
        log.exception("tooth pipeline failed; using the findings of the whole photo")
        result = None
    answer = {
        "image": {"width": img.width, "height": img.height, "preview": preview_url(img)},
        "whole": {"findings": whole, "confidence": whole_levels},
        "teeth": [], "gaps": [], "default_fdi": None, "suggestions": None,
        "side_uncertain": False, "jaw_uncertain": False,
        "options": field_options(), "groups": FIELD_GROUPS,
        "manual": [{"field": field, "help": MANUAL_HELP[field]} for field in MANUAL_FIELDS],
    }
    if not result:
        return answer

    answer.update(mouth_answer(result, whole), side_uncertain=result["side_uncertain"], jaw_uncertain=result["jaw_uncertain"])
    return answer


def mouth_answer(result: dict, whole: dict) -> dict:
    """Teeth, gaps, suggestions and counts in the form the page expects."""
    rows, untouched = mouth_suggestions(result, get_recommender()["material_map"])
    statuses = [found["Tooth_Status"] for found in result["findings"].values()]
    return dict(
        teeth=[{
            "fdi": tooth.fdi, "box": list(tooth.xyxy), "score": tooth.confidence,
            "number_uncertain": tooth.support < NUMBER_SURE,
            "findings": {**whole, **result["findings"][tooth.fdi]},
            "confidence": result["confidence"][tooth.fdi],
        } for tooth in result["detections"]],
        # a gap is read from the tooth numbers, so its findings stand at Moderate
        gaps=[{
            "fdi": gap.fdi, "box": list(gap.xyxy), "span": gap.span, "neighbours": list(gap.neighbours),
            "findings": {**whole, **result["gap_findings"][gap.fdi]},
            "confidence": {field: "Moderate" for field in result["gap_findings"][gap.fdi]},
        } for gap in result["gaps"]],
        default_fdi=result["default_fdi"],
        suggestions={
            "rows": rows, "untouched": untouched,
            "counts": {
                "checked": len(statuses), "sound": statuses.count("Sound"),
                "decayed": statuses.count("Carious") + statuses.count("Root remnant"),
                "filled": statuses.count("Restored"), "crowned": statuses.count("Crowned"),
                "missing": len(result["gap_findings"]),
            },
        },
    )


# ------------------------------------------------------------------ plan
def create_plan(inputs: dict, levels: dict, edited=(), estimated=()) -> dict:
    """The plan for one tooth from its twelve values.

    levels: confidence of each automatic finding; edited: findings the dentist changed;
    estimated: exam entries still holding the value guessed from the photo.
    """
    inputs = {field: inputs[field] for field in INPUT_ORDER}
    rec = get_recommender()
    tab = pd.get_dummies(pd.DataFrame([inputs]), dtype=float)
    tab = tab.reindex(columns=rec["onehot_columns"], fill_value=0.0)
    probs = rec["model"].predict_proba(tab.to_numpy())[0]
    ranked = [(str(rec["model"].classes_[i]), float(probs[i])) for i in np.argsort(probs)[::-1]]
    # The plan comes from the clinical rules (they match every dentist-planned case and
    # name their reasons); the statistical recommender supplies the alternatives.
    top, reasons = recommend(inputs)
    alternatives = [item for item in ranked if item[0] != top][:2]
    notes = consistency_notes(inputs)
    estimated = tuple(field for field in MANUAL_FIELDS if field in estimated)
    confidence, confidence_reasons = plan_confidence(
        top, ranked[0][0], ranked[0][1], dict(levels), set(edited), notes, estimated
    )
    material = rec["material_map"].get(top, "")
    return {
        "plan": top,
        "probability": dict(ranked).get(top, 0.0),
        "material": "" if material in ("", "None") else material,
        "reasons": reasons[:4] or ["Overall clinical findings"],
        "alternatives": [{"plan": name, "probability": probability} for name, probability in alternatives],
        "confidence": confidence,
        "confidence_reasons": confidence_reasons,
        "notes": notes,
    }


# ------------------------------------------------------------------ report
def university_logo() -> str:
    """The logo as text, so that the report stays one file."""
    picture = (Path(__file__).resolve().parent / "static" / "university_of_lahore.png").read_bytes()
    return base64.b64encode(picture).decode("ascii")


def report_html(inputs: dict, top3, material, image_bytes: bytes, selected_fdi=None,
                tooth_result=None, reasons=(), confidence="", confidence_reasons=(), notes=()) -> str:
    photo_image = open_photo(image_bytes)
    if tooth_result:
        photo_image = draw_numbered_boxes(
            photo_image, tooth_result["detections"], selected_fdi, tooth_result.get("gaps", ())
        )
    photo_buffer = io.BytesIO()
    photo_image.save(photo_buffer, format="JPEG", quality=90)
    photo = base64.b64encode(photo_buffer.getvalue()).decode("ascii")
    rows = "".join(
        f"<tr><th>{html.escape(label(name))}</th><td>{html.escape(str(value))}</td></tr>"
        for name, value in inputs.items()
    )
    alternatives = "".join(
        f"<span class=\"alternative\">{html.escape(name)}</span>"
        for name, _ in top3[1:]
    )
    listing = lambda items: "".join(f"<li>{html.escape(item)}</li>" for item in items)
    why = f"<h2>Based on</h2><ul>{listing(reasons)}</ul>" if reasons else ""
    sure = (
        f"<h2>Confidence: {html.escape(confidence)}</h2><ul>{listing(confidence_reasons)}</ul>"
        if confidence else ""
    )
    recheck = f"<h2>Please re-check</h2><ul>{listing(notes)}</ul>" if notes else ""
    selected_tooth = (
        f"<p class=\"tooth\">Tooth {html.escape(str(selected_fdi))} (FDI)</p>"
        if selected_fdi is not None else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Oral Insight — Treatment plan</title>
<style>
@page {{ size: A4; margin: 18mm; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; color: #1F2937; font: 14px/1.55 Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
main {{ max-width: 760px; margin: 0 auto; }}
header {{ border-bottom: 2px solid #0F766E; padding-bottom: 16px; margin-bottom: 24px; }}
header {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; }}
header img {{ width: 150px; margin: 0; border: none; border-radius: 0; }}
h1 {{ font-size: 24px; margin: 0 0 4px; }}
h2 {{ font-size: 18px; margin: 24px 0 10px; }}
p {{ margin: 6px 0; }}
.date, .tooth {{ color: #64748B; }}
.material {{ display: inline-block; border-radius: 999px; padding: 5px 12px; color: #0F766E; background: #CCFBF1; font-weight: 600; }}
.alternative {{ display: inline-block; border-radius: 999px; padding: 5px 12px; margin: 0 6px 6px 0; color: #475569; background: #F1F5F9; }}
table {{ width: 100%; border-collapse: collapse; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #E5E7EB; vertical-align: top; }}
th {{ width: 40%; color: #64748B; font-weight: 500; }}
img {{ display: block; width: 100%; height: auto; border: 1px solid #E5E7EB; border-radius: 8px; margin-top: 12px; }}
.prepared {{ border-top: 1px solid #E5E7EB; color: #64748B; font-size: 12px; margin-top: 32px; padding-top: 12px; }}
</style></head><body><main>
<header><div><h1>Oral Insight — Treatment plan</h1><p class="date">{datetime.now():%d %b %Y}</p></div><img alt="The University of Lahore" src="data:image/png;base64,{university_logo()}"></header>
{selected_tooth}
<h2>{html.escape(top3[0][0])}</h2>
<p>Material: <span class="material">{html.escape(material)}</span></p>
{why}{sure}{recheck}
<h2>Also suitable</h2><div>{alternatives}</div>
<h2>Findings</h2><table>{rows}</table>
<h2>Photo</h2><img alt="Intraoral photo" src="data:image/jpeg;base64,{photo}">
<p class="prepared">Project prepared by Faizan Danish, The University of Lahore</p>
</main></body></html>"""


def make_report(data: bytes, inputs: dict, plan: dict, fdi=None, teeth=(), gaps=()) -> str:
    """The downloadable report, from the photo and the values the page holds."""
    tooth_result = {
        "detections": [ToothDetection(tooth["fdi"], tuple(tooth["box"]), 1.0) for tooth in teeth],
        "gaps": [ToothGap(gap["fdi"], tuple(gap["box"]), 1, (0, 0)) for gap in gaps],
    } if teeth else None
    return report_html(
        {field: inputs[field] for field in INPUT_ORDER},
        [(plan["plan"], 0.0)] + [(item["plan"], 0.0) for item in plan["alternatives"]],
        plan["material"] or "-", data, fdi, tooth_result,
        plan["reasons"], plan["confidence"], plan["confidence_reasons"], plan["notes"],
    )
