"""Photo in to plan and report out, on held-out photos of every view, through the web API.

Uses held-out IOP photos from ../OralInsight_archive (set ORAL_INSIGHT_DATA to use another place).
"""
import json
import os
import unittest
from pathlib import Path

from test_web_api import ApiCase, ROOT, engine

DATA = Path(os.environ.get("ORAL_INSIGHT_DATA") or ROOT.parent / "OralInsight_archive")
VAL = DATA / "datasets" / "teeth_iop_full" / "images" / "val"
EXAM = {"Caries_Depth": "Moderate", "Pulp_Status": "Vital", "Occlusal_Load": "High"}


def photo(prefix):
    return sorted(VAL.glob(prefix + "*"))[0].read_bytes()


@unittest.skipUnless(VAL.is_dir(), f"held-out photos not found: {VAL}")
class EveryViewTest(ApiCase):
    def plan(self, findings, edited=()):
        answer = self.client.post("/api/plan", json={"inputs": {**findings, **EXAM}, "edited": list(edited)})
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json()

    def test_every_view_gives_teeth_findings_plan_and_report(self):
        for prefix in ("IOP_Center", "IOP_Upper", "IOP_Down", "IOP_Left", "IOP_Right"):
            with self.subTest(view=prefix):
                data = photo(prefix)
                answer = self.analyse(data)
                self.assertGreaterEqual(len(answer["teeth"]), 4)
                tooth = next(t for t in answer["teeth"] + answer["gaps"] if t["fdi"] == answer["default_fdi"])
                plan = self.plan(tooth["findings"])
                self.assertTrue(plan["reasons"] and plan["confidence_reasons"])
                self.assertIn(plan["confidence"], ("High", "Moderate", "Low"))
                report = self.client.post("/api/report", files={"photo": ("photo.jpg", data, "image/jpeg")}, data={"data": json.dumps({
                    "inputs": {**tooth["findings"], **EXAM}, "plan": plan, "fdi": tooth["fdi"],
                    "teeth": [{"fdi": t["fdi"], "box": t["box"]} for t in answer["teeth"]], "gaps": []})})
                self.assertEqual(report.status_code, 200, report.text[:200])
                self.assertIn(f"Tooth {tooth['fdi']} (FDI)", report.text)
                self.assertIn(plan["plan"], report.text)

    def test_upper_and_lower_photos_get_the_right_arch(self):
        for prefix, upper in (("IOP_Upper", True), ("IOP_Down", False)):
            teeth = self.analyse(photo(prefix))["teeth"]
            self.assertGreaterEqual(sum((t["fdi"] < 30) == upper for t in teeth) / len(teeth), 0.9, prefix)

    def test_every_tooth_is_read_on_its_own(self):
        for tooth in self.analyse(photo("IOP_Upper"))["teeth"]:
            found = tooth["findings"]
            self.assertNotEqual(found["Tooth_Status"], "Missing")
            self.assertEqual(found["Arch"], "Maxillary" if tooth["fdi"] < 30 else "Mandibular")
            if found["Tooth_Status"] == "Sound":
                self.assertEqual((found["Remaining_Structure"], found["Cusp_Involvement"], found["Esthetic_Concern"]), ("High", "No", "No"))

    def test_dentist_edit_changes_the_plan_and_is_pointed_out(self):
        tooth = self.analyse(photo("IOP_Down"))["teeth"][0]
        plan = self.plan({**tooth["findings"], "Tooth_Status": "Missing", "Missing_Span": "Free-end", "Crack_Lines": "Present"},
                         ["Tooth_Status", "Missing_Span", "Crack_Lines"])
        self.assertEqual(plan["plan"], "Denture")
        plan = self.plan({**tooth["findings"], "Missing_Span": "Free-end", "Tooth_Status": "Sound"}, ["Missing_Span"])
        self.assertTrue(plan["notes"], "contradicting findings were not pointed out")


del ApiCase      # imported for its helpers only; it would otherwise be collected here as well

if __name__ == "__main__":
    unittest.main()
