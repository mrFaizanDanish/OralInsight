"""Writes everything logic.js needs (cut-offs, options, small models, report page) from the app's own files."""
import inspect
import json
import re
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP / "web"), str(APP)]

import engine  # noqa: E402
import side_view  # noqa: E402
import tooth_pipeline as tp  # noqa: E402


def linear(pipeline):
    """A StandardScaler + LogisticRegression pipeline as plain numbers."""
    scaler, model = pipeline.steps[0][1], pipeline.steps[-1][1]
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(), "classes": [str(c) for c in model.classes_]}


def report_template():
    """The report page of engine.report_html with {{NAMES}} in place of the values."""
    source = inspect.getsource(engine.report_html)
    page = source.split('return f"""', 1)[1].rsplit('"""', 1)[0]
    names = [("{datetime.now():%d %b %Y}", "DATE"), ("{selected_tooth}", "TOOTH"), ("{html.escape(top3[0][0])}", "PLAN"),
             ("{html.escape(material)}", "MATERIAL"), ("{why}{sure}{recheck}", "WHY}}{{SURE}}{{RECHECK"),
             ("{alternatives}", "ALTERNATIVES"), ("{rows}", "ROWS"), ("data:image/jpeg;base64,{photo}", "PHOTO")]
    marks = {}
    for number, (old, name) in enumerate(names):
        if page.count(old) != 1:
            raise SystemExit(f"report_html in web/engine.py has changed: {old} not found once")
        marks[f"\0{number}\0"] = "{{" + name + "}}"
        page = page.replace(old, f"\0{number}\0")
    page = page.replace("{university_logo()}", engine.university_logo())
    page = page.replace("{{", "{").replace("}}", "}")
    for mark, name in marks.items():
        page = page.replace(mark, name)
    if re.search(r"\{(html|datetime|top3|material|university)", page):
        raise SystemExit("report_html in web/engine.py holds a value this script does not know")
    return page


def side_rules():
    model = engine.get_side_model()
    return None if model is None else {
        "weights": model.weights.tolist(), "bias": model.bias, "swap": side_view.SWAP, "sure": side_view.SURE}


def collect():
    recommender, (members, rules) = engine.get_recommender(), engine.get_lesion_models()
    if not rules.get("grade_from_model"):
        raise SystemExit("logic.js expects remaining structure to come from the lesion model")
    return {
        "cutoffs": {k: float(v) for k, v in rules["cutoffs"].items()}, "crack_cutoff": float(rules["crack_cutoff"]),
        "looks": {"large_tooth": tp.LARGE_TOOTH, "small_mouth": tp.SMALL_MOUTH, "little_evidence": tp.LITTLE_EVIDENCE},
        "number_sure": tp.NUMBER_SURE, "side": side_rules(),
        "lesion_keys": list(tp.LESION_KEYS), "cusp_model": linear(rules["stackers"]["Cusp_Involvement"]),
        "recommender": linear(recommender["model"]), "onehot_columns": list(recommender["onehot_columns"]),
        "material_map": recommender["material_map"], "input_order": engine.INPUT_ORDER, "options": engine.field_options(),
        "groups": engine.FIELD_GROUPS, "manual": [{"field": f, "help": engine.MANUAL_HELP[f]} for f in engine.MANUAL_FIELDS],
        "photo_fields": engine.FIELDS, "report_template": report_template(),
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(collect(), ensure_ascii=False, separators=(",", ":")))
