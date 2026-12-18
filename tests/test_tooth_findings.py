"""Findings of one tooth from its scores, and the clean-up of the detector's boxes.

Choosing teeth, editing and plans per tooth are tested on the real page in test_web_page.py.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tooth_pipeline import clean_detections, tooth_findings  # noqa: E402


class _Fixed:
    """Stands in for a finding model: always gives the same answer."""

    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return [self.value]


def tooth(fdi, **scores):
    base = dict(fdi=fdi, caries=0.02, cavity=0.01, crack=0.0, filling=0.02, crown=0.01, crack_visual=0.0,
                remaining={"High": 0.97, "Medium": 0.02, "Low": 0.01, "Very low": 0.0})
    base.update(scores)
    return base


class ToothFindingsTest(unittest.TestCase):
    RULES = dict(
        stackers={"Remaining_Structure": _Fixed("Medium"), "Cusp_Involvement": _Fixed("Yes")},
        cutoffs=dict(caries=0.7, cavity=0.8, filling=0.7, crown=0.6),
        crack_cutoff=0.5,
    )

    def test_sound_tooth_stays_sound(self):
        for fdi in (11, 26, 36, 43):  # the damaged-tooth models are never asked about a sound tooth
            found = tooth_findings(tooth(fdi, caries=0.4), **self.RULES)
            self.assertEqual(found["Tooth_Status"], "Sound")
            self.assertEqual(found["Remaining_Structure"], "High")
            self.assertEqual(found["Cusp_Involvement"], "No")
            self.assertEqual(found["Crack_Lines"], "None")
            self.assertEqual(found["Esthetic_Concern"], "No")
            self.assertEqual(found["Missing_Span"], "None")

    def test_status_comes_from_the_tooth_itself(self):
        self.assertEqual(tooth_findings(tooth(36, caries=0.9), **self.RULES)["Tooth_Status"], "Carious")
        self.assertEqual(tooth_findings(tooth(36, cavity=0.9), **self.RULES)["Tooth_Status"], "Carious")
        self.assertEqual(tooth_findings(tooth(36, caries=0.9, filling=0.9), **self.RULES)["Tooth_Status"], "Restored")
        self.assertEqual(tooth_findings(tooth(36, filling=0.9, crown=0.9), **self.RULES)["Tooth_Status"], "Crowned")

    def test_arch_type_and_cosmetic_concern_follow_the_tooth(self):
        front = tooth_findings(tooth(21, caries=0.9), **self.RULES)
        self.assertEqual((front["Arch"], front["Tooth_Type"]), ("Maxillary", "Anterior"))
        self.assertEqual(front["Esthetic_Concern"], "Yes")
        self.assertEqual(front["Cusp_Involvement"], "No")  # front teeth have no cusps
        back = tooth_findings(tooth(46, caries=0.9, crack=0.8), **self.RULES)
        self.assertEqual((back["Arch"], back["Tooth_Type"]), ("Mandibular", "Molar"))
        self.assertEqual(back["Esthetic_Concern"], "No")
        self.assertEqual(back["Cusp_Involvement"], "Yes")
        self.assertEqual(back["Remaining_Structure"], "Medium")
        self.assertEqual(back["Crack_Lines"], "Present")


class CleanDetectionsTest(unittest.TestCase):
    @staticmethod
    def box(index, width=100):
        return (index * width, 0.0, index * width + width, 100.0)

    def numbers(self, boxes):
        return {tooth.fdi: tooth.xyxy for tooth in clean_detections(boxes)}

    def test_one_tooth_outlined_twice_is_kept_once(self):
        found = self.numbers([(14, self.box(0), 0.9), (15, self.box(1), 0.9), (16, (102.0, 0.0, 200.0, 100.0), 0.6)])
        self.assertEqual(sorted(found), [14, 15])

    def test_two_teeth_with_one_number_are_both_kept(self):
        # image order 14, 15, 15, 17: the second "15" sits toward 17, so it becomes 16
        found = self.numbers([(14, self.box(0), 0.9), (15, self.box(1), 0.9), (15, self.box(2), 0.7), (17, self.box(3), 0.9)])
        self.assertEqual(found[15], self.box(1))
        self.assertEqual(found[16], self.box(2))

    def test_weak_box_only_fills_a_gap_next_to_a_found_tooth(self):
        found = self.numbers([(14, self.box(0), 0.9), (15, self.box(1), 0.3), (37, self.box(6), 0.3)])
        self.assertEqual(sorted(found), [14, 15])


if __name__ == "__main__":
    unittest.main()
