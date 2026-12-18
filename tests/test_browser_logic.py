"""The website version decides in JavaScript (web_browser/logic.js). This runs it beside the Python version on
thousands of made-up mouths, teeth and treatment cases and demands the same answer every time. Needs Node.js."""
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP / "web_browser"), str(APP / "web"), str(APP)]

import engine  # noqa: E402
import rules as site_rules  # noqa: E402
import side_view  # noqa: E402
import tooth_pipeline as tp  # noqa: E402

RUN = """
const fs = require("fs"), L = require(process.argv[2]);
const { rules, jobs } = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const work = {
  clean: ({ boxes }) => L.cleanDetections(boxes).map((t) => [t.fdi, t.box, t.score]),
  support: ({ boxes }) => { const clean = L.cleanDetections(boxes); return clean.map((t) => L.numberSupport(t, boxes)); },
  join: ({ looks }) => L.joinLooks(...looks).map((t) => [t.fdi, t.box, t.score]),
  mixed: ({ boxes }) => L.jawsMixed(boxes),
  jaw: ({ boxes }) => L.oneJaw(boxes).map((t) => [t.fdi, t.box, t.score]),
  look: ({ boxes, size }) => L.secondLook(boxes, ...size, rules.looks),
  gaps: ({ boxes, faint }) => L.findGaps(L.cleanDetections(boxes), faint),
  mouth: ({ teeth, faint, scores }) => L.describeMouth(rules, teeth, faint, scores),
  sides: ({ teeth, features, side }) => { const r = L.settleSidesOfPhoto(teeth, features, side); return [r.teeth.map((t) => [t.fdi, t.box]), r.uncertain]; },
  plan: (request) => L.createPlan(rules, request),
  estimate: (findings) => L.estimateExam(findings),
  report: ({ request, photo }) => L.reportHtml(rules, request, photo),
};
fs.writeFileSync(process.argv[4], JSON.stringify(jobs.map(([kind, input]) => work[kind](input))));
"""


def mouth(rng):
    """Boxes like the detector's: rows of teeth with wrong numbers, doubles, weak boxes, gaps and swapped sides."""
    boxes = []
    for upper in (True, False):
        y, width = (200 if upper else 420), rng.uniform(40, 90)
        slots = sorted(rng.sample(range(16), rng.randint(0, 16)))
        bend = rng.uniform(-0.004, 0.004)
        for slot in slots:
            fdi = tp._slot_fdi(slot, upper)
            if rng.random() < 0.12:
                fdi = rng.choice(tp.FDI_CLASSES)
            elif rng.random() < 0.1:
                fdi = tp.swap_side(fdi)
            x = 60 + slot * width + rng.uniform(-8, 8)
            cy = y + bend * (x - 500) ** 2 + rng.uniform(-6, 6)
            w, h = width * rng.uniform(0.7, 1.1), width * rng.uniform(0.9, 1.5)
            score = rng.choice((rng.uniform(0.4, 0.98), rng.uniform(0.4, 0.98), rng.uniform(0.05, 0.4)))
            boxes.append((fdi, (x - w / 2, cy - h / 2, x + w / 2, cy + h / 2), score))
            if rng.random() < 0.1:
                boxes.append((rng.choice(tp.FDI_CLASSES), (x - w / 2 + 3, cy - h / 2, x + w / 2 + 4, cy + h / 2), rng.uniform(0.2, 0.9)))
    rng.shuffle(boxes)
    return boxes


def scores(rng):
    grades = [rng.random() ** 3 for _ in tp.REMAINING_KEYS]
    return {**{key: rng.random() ** rng.choice((1, 4)) for key in tp.LESION_KEYS},
            "remaining": {name: value / sum(grades) for name, value in zip(tp.REMAINING_KEYS, grades)}}


def same(a, b, path="answer"):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7) else [f"{path}: {a} / {b}"]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: {sorted(a)} / {sorted(b)}"]
        return [p for key in a for p in same(a[key], b[key], f"{path}.{key}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: {len(a)} / {len(b)} items"]
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in same(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} / {b!r}"]


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class SameDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = site_rules.collect()

    def compare(self, kind, pairs):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "run.js").write_text(RUN, encoding="utf-8")
            (folder / "in.json").write_text(json.dumps({"rules": self.rules, "jobs": [(kind, given) for given, _ in pairs]}), encoding="utf-8")
            subprocess.run(["node", str(folder / "run.js"), str(APP / "web_browser" / "logic.js"), str(folder / "in.json"),
                            str(folder / "out.json")], check=True)
            answers = json.loads((folder / "out.json").read_text(encoding="utf-8"))
        wrong = [(given, problems[:3]) for (given, wanted), got in zip(pairs, answers) if (problems := same(wanted, got))]
        self.assertFalse(wrong, f"{len(wrong)} of {len(pairs)} differ, first: {wrong[:1]}")

    def test_tooth_numbers_and_gaps(self):
        rng, numbers, gaps, support, looks, joined, mixed, jaws = random.Random(1), [], [], [], [], [], [], []
        for _ in range(6000):
            boxes = mouth(rng)
            given = [{"fdi": f, "box": b, "score": s} for f, b, s in boxes]
            clean = tp.clean_detections(boxes)
            numbers.append(({"boxes": given}, [[t.fdi, list(t.xyxy), t.confidence] for t in clean]))
            other = [(f if rng.random() < 0.8 else rng.choice(tp.FDI_CLASSES), tuple(v + rng.uniform(-15, 15) for v in b), rng.random())
                     for f, b, s in boxes if rng.random() < 0.8]
            joined.append(({"looks": [given, [{"fdi": f, "box": b, "score": s} for f, b, s in other]]},
                           [[f, list(b), s] for f, b, s in tp.join_looks(boxes, other)]))
            one = boxes if rng.random() < 0.5 else [(tp.other_jaw(f) if rng.random() < 0.4 else f, b, s) for f, b, s in boxes if b[1] < 300]
            given_one = [{"fdi": f, "box": b, "score": s} for f, b, s in one]
            mixed.append(({"boxes": given_one}, tp.jaws_mixed(one)))
            jaws.append(({"boxes": given_one}, [[f, list(b), s] for f, b, s in tp.one_jaw(one)]))
            size = rng.choice(((1000, 700), (700, 1000), (3000, 2500), (2000, 900), (560, 600)))
            again = tp.second_look(boxes, *size)
            looks.append(({"boxes": given, "size": size}, list(again) if isinstance(again, tuple) else again))
            support.append(({"boxes": given}, [tp.number_support(t.fdi, t.xyxy, boxes) for t in clean]))
            found = tp.Detections(clean)
            found.faint = tuple(b for _, b, s in boxes if s < 0.2)
            gaps.append(({"boxes": given, "faint": found.faint}, [
                {"fdi": g.fdi, "box": list(g.xyxy), "span": g.span, "neighbours": list(g.neighbours)} for g in tp.find_gaps(found)]))
        self.assertGreater(sum(len(wanted) for _, wanted in gaps), 500)
        self.compare("clean", numbers)
        self.compare("gaps", gaps)
        self.compare("support", support)
        self.assertEqual({type(wanted) for _, wanted in looks}, {str, list, type(None)})   # all three cases occur
        self.compare("look", looks)
        self.compare("join", joined)
        self.assertTrue(500 < sum(wanted for _, wanted in mixed) < 5500)
        self.compare("mixed", mixed)
        self.compare("jaw", jaws)

    def test_left_and_right_of_the_whole_photo(self):
        rng, pairs, swapped, unsure = random.Random(4), [], 0, 0
        while len(pairs) < 3000:
            teeth = tp.clean_detections(mouth(rng))
            keep = rng.choice((lambda t: True, lambda t: t.fdi // 10 in (1, 4) or t.fdi % 10 <= 2, lambda t: t.fdi // 10 in (2, 3) or t.fdi % 10 == 1,
                               lambda t: t.fdi < 30, lambda t: t.fdi > 30))
            teeth = tp.Detections(t for t in teeth if keep(t))
            if not teeth:
                continue
            if rng.random() < 0.5:   # a jaw bent like an arch, either way up
                way = rng.choice((-1, 1))
                teeth = tp.Detections(replace(t, xyxy=(t.xyxy[0], t.xyxy[1] + way * 40 * (t.fdi % 10), t.xyxy[2], t.xyxy[3] + way * 40 * (t.fdi % 10)))
                                      for t in teeth)
            model = side_view.SideModel(np.array([rng.gauss(0, 6) for _ in range(6)]), rng.gauss(0, 1))
            features = [rng.uniform(0, 1) for _ in range(6)]
            with unittest.mock.patch.object(engine, "get_side_model", return_value=model), \
                    unittest.mock.patch.object(engine, "photo_features", return_value=np.array(features)):
                wanted, uncertain = engine.settle_sides_of_photo(teeth, None)
            swapped += wanted is not teeth
            unsure += uncertain
            pairs.append(({"teeth": [{"fdi": t.fdi, "box": t.xyxy} for t in teeth], "features": features,
                           "side": {"weights": model.weights.tolist(), "bias": model.bias, "swap": side_view.SWAP, "sure": side_view.SURE}},
                          [[[t.fdi, list(t.xyxy)] for t in wanted], bool(uncertain)]))
        self.assertGreater(swapped, 200)
        self.assertGreater(unsure, 200)
        self.compare("sides", pairs)

    def test_whole_mouth(self):
        rng, pairs = random.Random(2), []
        _, rules = engine.get_lesion_models()
        while len(pairs) < 1500:
            boxes = mouth(rng)
            found = tp.Detections(replace(t, support=tp.number_support(t.fdi, t.xyxy, boxes)) for t in tp.clean_detections(boxes))
            if not found:
                continue
            read = [dict(fdi=t.fdi, **scores(rng)) for t in found]
            result = engine.describe_teeth(found, read, rules)
            whole = {}
            wanted = engine.mouth_answer(result, whole)
            pairs.append(({"teeth": [{"fdi": t.fdi, "box": t.xyxy, "score": t.confidence, "support": t.support} for t in found], "faint": [],
                           "scores": [{k: v for k, v in r.items() if k != "fdi"} for r in read]}, wanted))
        self.compare("mouth", pairs)

    def test_plans_and_estimates(self):
        rng, plans, estimates = random.Random(3), [], []
        options = engine.field_options()
        for _ in range(8000):
            inputs = {field: rng.choice(options[field]) for field in engine.INPUT_ORDER}
            photo = {f: v for f, v in inputs.items() if f not in engine.MANUAL_FIELDS}
            levels = {field: rng.choice(("High", "High", "Moderate", "Low")) for field in photo}
            edited = [f for f in photo if rng.random() < 0.15]
            estimated = [f for f in engine.MANUAL_FIELDS if rng.random() < 0.3]
            plans.append(({"inputs": inputs, "edited": edited, "estimated": estimated, "confidence": levels},
                          engine.create_plan(inputs, levels, edited, estimated)))
            estimates.append((photo, engine.estimate_exam(photo)))
        self.compare("plan", plans)
        self.compare("estimate", estimates)

    def test_report(self):
        import base64
        import io

        from PIL import Image
        buffer = io.BytesIO()
        Image.new("RGB", (64, 48), (150, 90, 80)).save(buffer, "PNG")
        inputs = {field: engine.field_options()[field][0] for field in engine.INPUT_ORDER}
        pairs = []
        for fdi in (None, 36):
            plan = engine.create_plan(inputs, {"Arch": "Low"}, [], ["Pulp_Status"])
            page = engine.make_report(buffer.getvalue(), inputs, plan, fdi)
            photo = "data:image/jpeg;base64," + page.split("data:image/jpeg;base64,")[1].split('"')[0]
            base64.b64decode(photo.split(",")[1], validate=True)
            pairs.append(({"request": {"inputs": inputs, "plan": plan, "fdi": fdi}, "photo": photo}, page))
        self.assertIn(f"{datetime.now():%d %b %Y}", pairs[0][1])
        self.compare("report", pairs)


if __name__ == "__main__":
    unittest.main()
