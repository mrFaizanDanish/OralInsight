"""Restoration choice from the twelve findings, as explicit clinical rules.

The rules follow the decision scheme of the 20 dentist-planned cases the project was given
(two cases per restoration type). Each rule returns the restoration and the findings it rests on,
so the plan can always be explained. They support a dentist's decision; they do not replace it.
"""
from __future__ import annotations

RESTORATIONS = (
    "No treatment", "Composite restoration", "Inlay", "Onlay", "Veneer", "Crown", "Endocrown",
    "Post-and-core with crown", "Dental bridge", "Implant-supported crown", "Denture",
)


def recommend(f: dict[str, str]) -> tuple[str, list[str]]:
    """Return (restoration, reasons) for one tooth's findings."""
    status, span = f.get("Tooth_Status"), f.get("Missing_Span")
    structure, cusp = f.get("Remaining_Structure"), f.get("Cusp_Involvement")
    tooth_type, pulp = f.get("Tooth_Type"), f.get("Pulp_Status")
    depth, crack = f.get("Caries_Depth"), f.get("Crack_Lines")
    posterior = tooth_type in ("Premolar", "Molar")
    root_filled = pulp in ("Non-vital", "Endo-treated")

    # --- a missing tooth: what can carry the replacement?
    if status == "Missing" or span not in (None, "None"):
        if span == "Free-end":
            return "Denture", ["Missing span: Free-end (no tooth behind the gap to carry a bridge)"]
        if f.get("Adjacent_Teeth") == "Restored":
            return "Dental bridge", [f"Missing span: {span}", "Adjacent teeth: Restored (they gain from being crowned as bridge supports)"]
        return "Implant-supported crown", [f"Missing span: {span}", f"Adjacent teeth: {f.get('Adjacent_Teeth')} (kept untouched)"]

    # --- almost nothing left above the gum: rebuild on a post
    if status == "Root remnant" or structure in ("Very low", "None"):
        return "Post-and-core with crown", [f"Tooth status: {status}", f"Remaining structure: {structure}"]

    # --- root-filled or dead tooth: protect what is left
    if root_filled:
        if structure == "Low":
            if tooth_type == "Molar":
                return "Endocrown", [f"Pulp status: {pulp}", "Remaining structure: Low", "Tooth type: Molar (pulp chamber holds the restoration)"]
            return "Post-and-core with crown", [f"Pulp status: {pulp}", "Remaining structure: Low", f"Tooth type: {tooth_type}"]
        if posterior:
            return "Onlay", [f"Pulp status: {pulp}", "Back tooth: cusps need covering after root treatment"]
        return "Composite restoration", [f"Pulp status: {pulp}", f"Remaining structure: {structure}"]

    # --- vital tooth with little structure left, or an existing crown
    if structure == "Low" or status == "Crowned":
        return "Crown", [f"Tooth status: {status}", f"Remaining structure: {structure}"]

    sound = status == "Sound" and depth in (None, "None", "NA")
    # --- a cusp is involved or cracked: cover the cusps
    if cusp == "Yes" and not sound:
        return "Onlay", ["Cusp involvement: Yes", f"Remaining structure: {structure}"]
    if crack == "Present" and posterior:
        return "Onlay", ["Crack lines: Present (cusp coverage holds a cracked back tooth together)"]

    # --- moderate loss on a back tooth: a lab-made filling
    if structure == "Medium" and posterior and not sound:
        return "Inlay", ["Remaining structure: Medium", "Cusp involvement: No", f"Tooth type: {tooth_type}"]
    if posterior and depth in ("Moderate", "Deep") and f.get("Occlusal_Load") == "High":
        return "Inlay", [f"Caries depth: {depth}", "Occlusal load: High (a lab-made filling lasts longer under a heavy bite)", f"Tooth type: {tooth_type}"]

    # --- front tooth in the smile line
    if tooth_type == "Anterior" and f.get("Esthetic_Concern") == "Yes" and status in ("Sound", "Restored"):
        return "Veneer", ["Esthetic concern: Yes", f"Tooth status: {status}", "Tooth type: Anterior"]

    # --- active decay, plenty of tooth left: a direct filling
    if status == "Carious" or depth in ("Shallow", "Moderate", "Deep"):
        return "Composite restoration", [f"Tooth status: {status}", f"Caries depth: {depth}", f"Remaining structure: {structure}"]

    return "No treatment", [f"Tooth status: {status}", f"Caries depth: {depth}"]


def estimate_exam(f: dict[str, str]) -> dict[str, str]:
    """Stand-in clinical exam values for a provisional plan, guessed from what the photo shows.

    A photo cannot show caries depth, pulp status or bite load, so these are assumptions, not findings:
      - caries depth follows the tooth structure lost (little lost: Shallow, some: Moderate, much: Deep);
      - the pulp is assumed vital, except in a root remnant;
      - bite load follows the tooth type (molars carry the most).
    They let the app suggest a plan straight away; the dentist's exam values replace them for the final plan.
    """
    status, structure, tooth_type = f.get("Tooth_Status"), f.get("Remaining_Structure"), f.get("Tooth_Type")
    load = {"Molar": "High", "Premolar": "Moderate"}.get(tooth_type, "Low")
    if status == "Missing":
        return {"Caries_Depth": "NA", "Pulp_Status": "NA", "Occlusal_Load": load}
    if status == "Root remnant":
        return {"Caries_Depth": "Deep", "Pulp_Status": "Non-vital", "Occlusal_Load": load}
    depth = "None"
    if status == "Carious":
        depth = {"High": "Shallow", "Medium": "Moderate"}.get(structure, "Deep")
    return {"Caries_Depth": depth, "Pulp_Status": "Vital", "Occlusal_Load": load}


def consistency_notes(f: dict[str, str]) -> list[str]:
    """Findings that contradict each other. The plan still follows the rules above; these notes
    tell the dentist which entries to re-check."""
    status, depth, pulp = f.get("Tooth_Status"), f.get("Caries_Depth"), f.get("Pulp_Status")
    structure, span, cusp = f.get("Remaining_Structure"), f.get("Missing_Span"), f.get("Cusp_Involvement")
    notes = []
    missing = status == "Missing"
    if status == "Sound" and depth in ("Shallow", "Moderate", "Deep"):
        notes.append(f"Tooth status is Sound but caries depth is {depth}.")
    if status == "Sound" and structure not in (None, "High"):
        notes.append(f"Tooth status is Sound but remaining structure is {structure}.")
    if status == "Sound" and cusp == "Yes":
        notes.append("Tooth status is Sound but a cusp is marked as involved.")
    if status == "Carious" and depth in ("None", "NA"):
        notes.append("Tooth status is Carious but caries depth is None.")
    if missing and span in (None, "None"):
        notes.append("Tooth status is Missing but no missing span is given.")
    if not missing and span not in (None, "None"):
        notes.append(f"A missing span ({span}) is given for a tooth that is present.")
    if missing and pulp in ("Vital", "Non-vital", "Endo-treated"):
        notes.append(f"Tooth status is Missing but pulp status is {pulp}.")
    if not missing and pulp == "NA":
        notes.append("Pulp status is NA for a tooth that is present.")
    if status == "Root remnant" and structure in ("High", "Medium"):
        notes.append(f"Tooth status is Root remnant but remaining structure is {structure}.")
    if f.get("Tooth_Type") == "Anterior" and cusp == "Yes":
        notes.append("Cusp involvement is Yes on a front tooth, which has no cusps.")
    if depth == "Deep" and pulp == "Vital" and structure == "High":
        notes.append("Deep caries with a vital pulp and high remaining structure: confirm the depth on the X-ray.")
    return notes


def plan_confidence(plan: str, statistical_top: str, statistical_probability: float,
                    finding_levels: dict[str, str], edited: set[str], notes: list[str],
                    estimated: tuple[str, ...] = ()) -> tuple[str, list[str]]:
    """Confidence in the plan (High / Moderate / Low) with the reasons for it.

    It reflects three checks, none of which is a dentist's verification:
      - do the clinical rules and the statistical recommender agree?
      - were the automatic findings the plan rests on clear of their cut-offs (or set by the dentist)?
      - are the findings free of contradictions?
    """
    reasons, score = [], 2
    if plan == statistical_top:
        reasons.append(f"The statistical recommender independently chose the same plan ({statistical_probability:.0%}).")
    else:
        score -= 1
        reasons.append(f"The statistical recommender would choose {statistical_top} ({statistical_probability:.0%}); "
                       "it was trained on computer-made labels, so the rules take precedence.")
    weak = [name for name, level in finding_levels.items() if level == "Low" and name not in edited]
    if weak:
        score -= 1
        reasons.append("Automatic findings close to their cut-off: " + ", ".join(n.replace("_", " ") for n in weak) + ".")
    elif finding_levels:
        reasons.append("Automatic findings were clear of their cut-offs or set by the dentist.")
    if notes:
        score -= 1
        reasons.append("Some findings contradict each other (listed below).")
    if estimated:
        score = min(score, 1) - (1 if "Pulp_Status" in estimated else 0)
        reasons.append("Exam values filled in from the photo: " + ", ".join(n.replace("_", " ").lower() for n in estimated)
                       + ". Enter the exam results for a final plan.")
    return ("High" if score >= 2 else "Moderate" if score == 1 else "Low"), reasons
