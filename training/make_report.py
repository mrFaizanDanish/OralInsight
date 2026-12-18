"""Collects every measured result into one before/after report: REPORT.md in the app folder.

Usage: python training/make_report.py [RESULT_FOLDER]      (default: ../results, or evaluation/ where that is missing)
Run it after all training and evaluation scripts. Every number is read from the files they wrote; nothing is
typed in by hand, and a result that does not exist yet is shown as "not measured yet". The result files are
copied to evaluation/, so that the report can be checked.
"""
import json
import shutil
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
KEEP = APP / "evaluation"
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else next(p for p in (APP.parent / "results", KEEP) if (p / "baseline_bench.json").is_file())
CONDITIONS = {"clean": "Normal", "jpeg": "JPEG, quality 12", "jpeg_q30": "JPEG, quality 30", "jpeg_q10": "JPEG, quality 10", "jpeg_q5": "JPEG, quality 5",
              "small_jpeg": "Small chat picture", "blur": "Blurred", "strong_blur": "Strongly blurred", "noise": "Noise",
              "dark": "Dark", "bright": "Too bright", "low_contrast": "Low contrast", "yellow": "Yellow light", "blue": "Blue light",
              "low_resolution": "Low resolution", "phone_mix": "Poor phone photo"}
SETS = (("_all_photos", "IOP-Compass, all test photographs"), ("", "IOP-Compass, every second test photograph, damaged on purpose"),
        ("_clinic", "Clinic photographs (FDI set), test part"))
LESION_NAMES = {"before": "Version 2 (two DINOv2-S)", "lesion_robust_vits": "DINOv2-S", "lesion_robust_vitb": "DINOv2-B", "lesion_student_convnext_nano": "ConvNeXtV2-Nano",
                "lesion_student_effnetv2s": "EfficientNetV2-S"}
missing = []


def load(name):
    path = RESULTS / name
    if not path.is_file():
        return None
    if RESULTS.resolve() != KEEP.resolve():
        KEEP.mkdir(exist_ok=True)
        shutil.copy2(path, KEEP / name)
    return json.loads(path.read_text())


def wait(what):
    missing.append(what)
    return f"*Not measured yet: {what}.*\n"


def table(head, rows):
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return "\n".join([line(head), line("---" for _ in head), *(line(r) for r in rows)]) + "\n"


def finished_table(file, what):
    data = load(file)
    return table(data["head"], data["rows"]) + ("\n" + data["note"] + "\n" if data.get("note") else "") if data else wait(what)


def teeth():
    out = []
    for name, title in SETS:
        old, new = load(f"baseline_bench{name}.json"), load(f"final_bench{name}.json")
        out.append(f"### {title}\n")
        if not new:
            out.append(wait(title))
            continue
        a, b = old["scores"]["test"], new["scores"]["test"]
        cell = lambda scores, c, key: f"{scores[c][key]}%" if c in scores else "–"
        out.append(table(("Photographs", "Teeth", "Found, before", "Found, after", "Numbered right, before", "Numbered right, after"),
                         [(CONDITIONS[c], b[c]["teeth"], cell(a, c, "found_%"), cell(b, c, "found_%"), cell(a, c, "found_and_numbered_right_%"),
                           f"**{cell(b, c, 'found_and_numbered_right_%')}**") for c in b]))
    return "\n".join(out)


def sides_given():
    """The same test photographs when the app is told which side views are reversed."""
    old, new, given = (load(f"{n}.json") for n in ("baseline_bench_all_photos", "final_bench_all_photos", "final_bench_sides_given"))
    if not (new and given):
        return wait("test with the sides given")
    a, b, c = (x["scores"]["test"]["clean"] for x in (old, new, given))
    part = lambda x: (f"{x['found_and_numbered_right_%']}%", x["wrong_side_same_tooth"], x["off_by_one"], x["false_boxes"], x["missed_gaps"], x["false_gaps"])
    return table(("All test photographs of IOP-Compass, undamaged", "Numbered right", "Right tooth, wrong side", "One number off", "Box without a tooth", "Missed gaps", "Wrongly shown gaps"),
                 [("Before", *part(a)), ("After, the app decides about left and right", *part(b)), ("After, left and right given", *part(c))]) + """
These photographs were taken under fixed conditions, and side views are stored reversed. Version 2 was trained on such
pictures and simply expects them. The new app also has to handle ordinary photographs, so it decides for each side view
whether it is reversed. Where it decides wrongly, all teeth of that photograph count as wrong. The app shows a note when
it is not sure, and the button "Swap left and right" corrects the whole photograph at once.
"""


def gaps():
    rows = []
    for name, title in (SETS[0], SETS[2]):
        old, new = load(f"baseline_bench{name}.json"), load(f"final_bench{name}.json")
        if not new:
            return wait("missing teeth")
        a, b = old["scores"]["test"]["clean"], new["scores"]["test"]["clean"]
        rows.append((title, b["real_gaps"], a["missed_gaps"], b["missed_gaps"], a["false_gaps"], b["false_gaps"]))
    return table(("Test photographs", "Real gaps", "Missed, before", "Missed, after", "Wrongly shown, before", "Wrongly shown, after"), rows)


def findings():
    old, new = load("baseline_lesion.json"), load("final_lesion.json")
    if not new:
        return wait("findings")
    a, b = old["test"]["clean"], new["test"]["clean"]
    names = {"caries": "Decay", "cavity": "Cavity", "filling": "Filling", "crown": "Crown", "crack": "Crack"}
    out = table(("Finding", "Teeth with it", "Sensitivity", "Specificity", "Precision", "AUROC"),
                [(names[k], m["positives"], *(f"{a['findings'][k].get(f)} → {m.get(f)}" for f in ("sensitivity_recall", "specificity", "precision", "AUROC")))
                 for k, m in b["findings"].items()])
    share = lambda x, group, key: "–" if x[group][key]["share"] is None else f"{x[group][key]['share']:.1%}"
    lines = (("Status of the tooth right", "tooth_status", "all teeth with a known status"),
             ("Worn teeth without decay, wrongly called decayed", "false_decay", "worn teeth without decay"),
             ("All teeth without decay, wrongly called decayed", "false_decay", "all teeth known to be free of decay"))
    out += "\n" + table(("", "Teeth", "Before", "After"), [(t, b[g][k]["teeth"], share(a, g, k), share(b, g, k)) for t, g, k in lines])
    grade = lambda x, k, f: x["remaining_structure"][k][f]
    out += "\n" + table(("Remaining tooth structure, four grades", "Teeth", "Exactly right, before", "after", "Balanced accuracy, before", "after"), [
        (t, grade(b, k, "teeth"), f"{grade(a, k, 'exact'):.1%}", f"{grade(b, k, 'exact'):.1%}", grade(a, k, "balanced_accuracy"), grade(b, k, "balanced_accuracy"))
        for t, k in (("Graded by hand", "hand_graded_teeth"), ("Grade computed from outlines", "computed_graded_teeth"))])
    damages = [d for d in new["test"] if d in old["test"]]
    out += "\nOn damaged close-ups:\n\n" + table(("Close-ups", "Mean AUROC", "Decay: sensitivity", "Decay: specificity"), [
        (CONDITIONS.get(d, d), *(f"{x} → {y}" for x, y in (
            (old["test"][d]["mean_AUROC"], new["test"][d]["mean_AUROC"]),
            *((old["test"][d]["findings"]["caries"][f], new["test"][d]["findings"]["caries"][f]) for f in ("sensitivity_recall", "specificity"))))) for d in damages])
    return out


def models():
    data = load("lesion_comparison.json")
    if not data:
        return wait("comparison of the findings models")
    title = lambda name: " + ".join(LESION_NAMES.get(n, n) for n in name.split(" + "))
    stored = lambda name, m: m["megabytes"] if name == "before" else round(m["megabytes"] / 2, 1)   # the app keeps 16-bit numbers
    limit = f" among the models with files of at most {data['max_mb']:g} MB" if data.get("max_mb") else ""
    return table(("Models", "Size in the app", "Score on the select patients"),
                 [(title(n), f"{stored(n, m)} MB", f"**{m['select_score']}**" if n == data["chosen"] else m["select_score"]) for n, m in data["models"].items()]) \
        + f"\nThe score is the mean average precision, 70% on normal and 30% on damaged close-ups. Chosen{limit}: **{title(data['chosen'])}**.\n"


def main():
    text = f"""# Oral Insight: results

"Before" is version 2 of the project (folder `OralInsight_v2`), "after" is this version. Both were measured with the
same scripts on the same photographs. Every number below is read from the files in `evaluation/`.

## How it was measured

- All photographs of one patient stay in one part. **Tune** and **select** patients were used to choose models and
  settings. **Test** patients were used only for the numbers in this report.
- A tooth counts as *found* when a box overlaps the labelled tooth by at least half (IoU 0.5), and as *numbered right*
  when it also has the right FDI number. Teeth that were not found count as wrong.
- The damaged photographs are the same test photographs with a fault added by the script.

## 1. Teeth and their numbers

{teeth()}
### Left and right

{sides_given()}
## 2. Missing teeth

{gaps()}
There are few real gaps in the test photographs, so these counts change a lot with one or two teeth.

## 3. Photographs taken from far away or very near

{finished_table("final_framing.json", "far and near photographs")}
## 4. Findings

{models()}
Test patients, before → after:

{findings()}
What this means: the new models call fewer healthy and worn teeth decayed, and a tooth they call decayed more often is.
In return they miss more decayed teeth on normal close-ups, because the cut-off is stricter. The models themselves are
not clearly better than before: their AUROC is the same on normal close-ups, a little higher on blurred, dark and
low-resolution ones, and a little lower on compressed, noisy and yellow ones. The gain is the lower number of false
alarms, less decay missed on blurred, noisy and compressed close-ups, and files of half the size.

Cracks, crowns and cavities rest on few teeth. No collection used here labels stains, so stained teeth could only be
judged through worn teeth and by eye.

### The photo 01_crown.jpg

{finished_table("final_crown_photo.json", "01_crown.jpg before and after")}
### All sample photos

{finished_table("final_samples.json", "sample photos before and after")}
## 5. New photographs from the internet

{finished_table("final_internet.json", "unseen internet photographs")}
## 6. Speed and memory without a graphics card

{finished_table("final_speed.json", "speed and memory")}
## 7. What was tried and not used

{finished_table("final_failed.json", "models and ideas that were not used")}

### Published models for tooth numbers

{finished_table("final_other_models.json", "published models")}
## 8. What these results do not show

- They were measured on photograph collections and not in a clinic.
- The treatment plans were not validated. The rules were written with the 20 dentist-planned cases in view.
- The internet photographs were judged by eye and not by a dentist.
"""
    (APP / "REPORT.md").write_text(text)
    print("REPORT.md written;", len(missing), "results missing", *(f"\n  - {m}" for m in missing))


if __name__ == "__main__":
    main()
