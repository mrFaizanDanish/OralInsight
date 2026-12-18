"""Treatment rules and missing-tooth gaps. Run: python -m unittest discover -s tests"""
import csv
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tooth_pipeline import Detections, ToothDetection, clean_detections, find_gaps, gap_findings, jaws_mixed, join_looks, last_molars, one_jaw, stray_jaw  # noqa: E402
from treatment_rules import RESTORATIONS, estimate_exam, plan_confidence, recommend  # noqa: E402

DATASET = Path(os.environ.get("ORAL_INSIGHT_DATA") or ROOT.parent / "OralInsight_archive") / "data" / "dataset.csv"


def case(**changes):
    base = dict(Arch="Mandibular", Tooth_Type="Molar", Tooth_Status="Sound", Missing_Span="None",
                Adjacent_Teeth="NA", Cusp_Involvement="No", Remaining_Structure="High", Crack_Lines="None",
                Esthetic_Concern="No", Caries_Depth="None", Pulp_Status="Vital", Occlusal_Load="Moderate")
    base.update(changes)
    return base


class TreatmentRulesTest(unittest.TestCase):
    def test_sound_tooth_needs_no_treatment(self):
        self.assertEqual(recommend(case())[0], "No treatment")

    def test_every_rule_names_a_known_restoration_and_its_reasons(self):
        for status in ("Sound", "Carious", "Restored", "Crowned", "Missing", "Root remnant"):
            for structure in ("High", "Medium", "Low", "Very low", "NA"):
                for pulp in ("Vital", "Non-vital", "Endo-treated", "NA"):
                    plan, reasons = recommend(case(Tooth_Status=status, Remaining_Structure=structure, Pulp_Status=pulp))
                    self.assertIn(plan, RESTORATIONS)
                    self.assertTrue(reasons)

    def test_missing_tooth_plans(self):
        gap = dict(Tooth_Status="Missing", Remaining_Structure="NA", Cusp_Involvement="NA", Pulp_Status="NA")
        self.assertEqual(recommend(case(Missing_Span="Free-end", **gap))[0], "Denture")
        self.assertEqual(recommend(case(Missing_Span="Bounded-single", Adjacent_Teeth="Restored", **gap))[0], "Dental bridge")
        self.assertEqual(recommend(case(Missing_Span="Bounded-single", Adjacent_Teeth="Intact", **gap))[0], "Implant-supported crown")

    @unittest.skipUnless(DATASET.is_file(), f"dataset not found: {DATASET}")
    def test_rules_agree_with_every_dentist_planned_case(self):
        with DATASET.open(newline="") as file:
            doctor = [row for row in csv.DictReader(file) if row["source"] == "doctor"]
        self.assertEqual(len(doctor), 20)
        for row in doctor:
            self.assertEqual(recommend(row)[0], row["Restoration_Type"], row["photo_id"])


class GapTest(unittest.TestCase):
    @staticmethod
    def tooth(fdi, x):
        return ToothDetection(fdi, (x, 0.0, x + 100.0, 100.0), 0.9)

    def test_gap_needs_a_free_number_and_real_space(self):
        # 45 and 47 found with a tooth-wide space between them: 46 is missing
        gaps = find_gaps([self.tooth(44, 0), self.tooth(45, 100), self.tooth(47, 300)])
        self.assertEqual([(gap.fdi, gap.span, gap.neighbours) for gap in gaps], [(46, 1, (47, 45))])

    def test_skipped_number_without_space_is_not_a_gap(self):
        # 45 and 47 touch: the numbering skipped one, no tooth is missing
        self.assertEqual(find_gaps([self.tooth(44, 0), self.tooth(45, 100), self.tooth(47, 200)]), [])

    def test_gap_findings(self):
        gap = find_gaps([self.tooth(45, 100), self.tooth(47, 300)])[0]
        found = gap_findings(gap, {45: "Sound", 47: "Crowned"})
        self.assertEqual(found["Tooth_Status"], "Missing")
        self.assertEqual(found["Missing_Span"], "Bounded-single")
        self.assertEqual(found["Adjacent_Teeth"], "Restored")
        self.assertEqual((found["Arch"], found["Tooth_Type"]), ("Mandibular", "Molar"))
        self.assertEqual(gap_findings(gap, {45: "Sound", 47: "Carious"})["Adjacent_Teeth"], "Intact")


class SideConsistencyTest(unittest.TestCase):
    """Left and right must not be mixed along one row of teeth."""

    def test_mixed_sides_are_settled(self):
        # one row from back to front, numbered 17, 26, 15, 24, 23 by mistake: all one side in truth
        boxes = [(17, (0, 0, 40, 40), 0.9), (26, (50, 0, 90, 40), 0.9), (15, (100, 0, 140, 40), 0.5),
                 (24, (150, 0, 190, 40), 0.9), (23, (200, 0, 240, 40), 0.9)]
        self.assertEqual([tooth.fdi for tooth in clean_detections(boxes)], [23, 24, 25, 26, 27])

    def test_normal_front_view_is_untouched(self):
        boxes = [(12, (0, 0, 40, 40), 0.9), (11, (50, 0, 90, 40), 0.9), (21, (100, 0, 140, 40), 0.9), (22, (150, 0, 190, 40), 0.9)]
        self.assertEqual([tooth.fdi for tooth in clean_detections(boxes)], [11, 12, 21, 22])

    def test_no_gap_where_a_tooth_stands(self):
        teeth = [ToothDetection(14, (0, 0, 40, 40), 0.9), ToothDetection(16, (100, 0, 140, 40), 0.9)]
        self.assertEqual([gap.fdi for gap in find_gaps(teeth)], [15])
        seen = Detections(teeth)
        seen.faint = ((50, 0, 90, 40),)   # the detector faintly sees a tooth in the space
        self.assertEqual(find_gaps(seen), [])
        wrong_number = teeth + [ToothDetection(26, (50, 0, 90, 40), 0.9)]
        self.assertEqual([gap.fdi for gap in find_gaps(wrong_number) if gap.fdi == 15], [])

    def test_lower_tooth_below_an_upper_gap_does_not_fill_it(self):
        # side view: lower 45 sits just below the space between upper 14 and 16
        teeth = [ToothDetection(14, (0, 0, 40, 40), 0.9), ToothDetection(16, (100, 0, 140, 40), 0.9),
                 ToothDetection(45, (50, 22, 90, 62), 0.9)]
        self.assertEqual([gap.fdi for gap in find_gaps(teeth)], [15])

    def test_lower_tooth_hidden_behind_upper_one_is_not_a_gap(self):
        # closed bite: upper 11 covers the middle of the space between lower 42 and 31
        teeth = [ToothDetection(42, (0, 50, 40, 90), 0.9), ToothDetection(31, (100, 50, 140, 90), 0.9),
                 ToothDetection(11, (45, 0, 95, 80), 0.9)]
        self.assertEqual(find_gaps(teeth), [])

    def test_numbers_out_of_order_along_a_row_are_put_in_order(self):
        # one row left to right numbered 33, 35, 34, 36: 35 and 34 swapped
        boxes = [(33, (0, 0, 40, 40), 0.9), (35, (50, 0, 90, 40), 0.6), (34, (100, 0, 140, 40), 0.6),
                 (36, (150, 0, 190, 40), 0.9)]
        found = clean_detections(boxes)
        self.assertEqual([(tooth.fdi, tooth.xyxy[0]) for tooth in found], [(33, 0), (34, 50), (35, 100), (36, 150)])

    def test_weak_back_tooth_behind_missing_teeth_is_kept_and_shows_the_gap(self):
        # 42, 43, 44 found; 47 seen only weakly two tooth places further back
        boxes = [(42, (0, 0, 40, 40), 0.9), (43, (50, 0, 90, 40), 0.9), (44, (100, 0, 140, 40), 0.9),
                 (47, (250, 0, 290, 40), 0.3)]
        found = clean_detections(boxes)
        self.assertEqual([tooth.fdi for tooth in found], [42, 43, 44, 47])
        self.assertEqual(sorted(gap.fdi for gap in find_gaps(found)), [45, 46])

    def test_numbers_already_in_order_are_kept(self):
        boxes = [(13, (0, 0, 40, 40), 0.9), (12, (50, 0, 90, 40), 0.9), (11, (100, 0, 140, 40), 0.9),
                 (21, (150, 0, 190, 40), 0.9), (24, (300, 0, 340, 40), 0.9)]
        self.assertEqual([tooth.fdi for tooth in clean_detections(boxes)], [11, 12, 13, 21, 24])


class LastMolarTest(unittest.TestCase):
    @staticmethod
    def row(*teeth):
        return [(fdi, (x, 0.0, x + 100.0, 100.0), 0.9) for fdi, x in teeth]

    def numbers(self, *teeth):
        return sorted(box[0] for box in last_molars(self.row(*teeth)))

    def test_eight_right_behind_six_is_the_seven(self):
        self.assertEqual(self.numbers((45, 0), (46, 100), (48, 200)), [45, 46, 47])

    def test_eight_behind_a_space_stays(self):
        self.assertEqual(self.numbers((45, 0), (46, 100), (48, 300)), [45, 46, 48])

    def test_space_for_one_tooth_behind_five_shows_one_missing_tooth(self):
        self.assertEqual(self.numbers((44, 0), (45, 100), (48, 290)), [44, 45, 47])
        self.assertEqual(self.numbers((44, 0), (45, 100), (48, 400)), [44, 45, 48])

    def test_a_molar_behind_a_four_is_the_seven_with_two_missing_teeth(self):
        self.assertEqual(self.numbers((43, 0), (44, 100), (48, 430)), [43, 44, 47])

    def test_complete_row_and_lone_eight_stay(self):
        self.assertEqual(self.numbers((46, 0), (47, 100), (48, 200)), [46, 47, 48])
        self.assertEqual(self.numbers((48, 200)), [48])


class OneJawTest(unittest.TestCase):
    """Photos of one jaw must not carry numbers of both."""

    @staticmethod
    def bow(*numbers):
        """teeth along a U, front at the bottom, from the left back tooth to the right back tooth"""
        middle = (len(numbers) - 1) / 2
        return [(fdi, (k * 60.0, 300 - 8 * (k - middle) ** 2, k * 60.0 + 70, 360 - 8 * (k - middle) ** 2), 0.8) for k, fdi in enumerate(numbers)]

    def test_mixed_numbers_in_one_row_become_one_jaw(self):
        boxes = self.bow(46, 45, 44, 13, 12, 41, 31, 32, 33, 34, 35, 36)
        self.assertTrue(jaws_mixed(boxes))
        self.assertEqual([fdi for fdi, _, _ in sorted(one_jaw(boxes), key=lambda box: box[1][0])],
                         [46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36])

    def test_one_stray_tooth_gets_the_number_of_its_row(self):
        numbers = lambda boxes: [box[0] for box in sorted(stray_jaw(boxes), key=lambda box: box[1][0])]
        self.assertEqual(numbers(self.bow(34, 35, 26, 37)), [34, 35, 36, 37])
        self.assertEqual(numbers(self.bow(34, 35, 36, 37)), [34, 35, 36, 37])
        above = self.bow(34, 35, 37) + [(26, (100.0, 100.0, 170.0, 160.0), 0.8)]      # an upper tooth above the space stays one
        self.assertIn(26, [box[0] for box in stray_jaw(above)])
        both = self.bow(34, 35, 26, 37) + [(27, (180.0, 100.0, 250.0, 160.0), 0.8)]    # more upper teeth in view
        self.assertIn(26, [box[0] for box in stray_jaw(both)])

    def test_one_jaw_and_both_jaws_are_left_alone(self):
        self.assertFalse(jaws_mixed(self.bow(46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36)))
        rows = [(fdi, (k * 60.0, y, k * 60.0 + 58, y + 90.0), 0.8) for y, row in ((0, (14, 13, 12, 11, 21, 22, 23)), (95, (44, 43, 42, 41, 31, 32, 33)))
                for k, fdi in enumerate(row)]
        self.assertFalse(jaws_mixed(rows))
        self.assertFalse(jaws_mixed(rows[:7] + rows[9:11]))      # only two lower teeth in view


class JoinLooksTest(unittest.TestCase):
    def test_the_surer_look_stays_and_nothing_else_is_lost(self):
        first = [(11, (0, 0, 100, 100), 0.5), (12, (100, 0, 200, 100), 0.9)]
        second = [(11, (4, 0, 104, 100), 0.8), (21, (2, 0, 102, 100), 0.3), (11, (400, 0, 500, 100), 0.4)]
        self.assertEqual(sorted(join_looks(first, second)), sorted([second[0], first[1], second[1], second[2]]))


class ExamEstimateTest(unittest.TestCase):
    """The stand-in exam values behind the automatic whole-mouth suggestions."""

    def test_sound_tooth_gets_no_treatment(self):
        tooth = {"Tooth_Status": "Sound", "Remaining_Structure": "High", "Tooth_Type": "Molar",
                 "Cusp_Involvement": "No", "Crack_Lines": "None", "Missing_Span": "None", "Esthetic_Concern": "No"}
        self.assertEqual(estimate_exam(tooth), {"Caries_Depth": "None", "Pulp_Status": "Vital", "Occlusal_Load": "High"})
        self.assertEqual(recommend(dict(tooth, **estimate_exam(tooth)))[0], "No treatment")

    def test_depth_follows_structure_lost(self):
        for structure, depth in (("High", "Shallow"), ("Medium", "Moderate"), ("Low", "Deep"), ("Very low", "Deep")):
            tooth = {"Tooth_Status": "Carious", "Remaining_Structure": structure, "Tooth_Type": "Premolar"}
            self.assertEqual(estimate_exam(tooth)["Caries_Depth"], depth)

    def test_missing_tooth_and_root_remnant(self):
        self.assertEqual(estimate_exam({"Tooth_Status": "Missing", "Tooth_Type": "Anterior"}),
                         {"Caries_Depth": "NA", "Pulp_Status": "NA", "Occlusal_Load": "Low"})
        self.assertEqual(estimate_exam({"Tooth_Status": "Root remnant", "Tooth_Type": "Molar"})["Pulp_Status"], "Non-vital")

    def test_estimated_exam_never_gives_high_confidence(self):
        level, reasons = plan_confidence("Onlay", "Onlay", 0.9, {"Tooth_Status": "High"}, set(), [],
                                         ("Caries_Depth", "Pulp_Status", "Occlusal_Load"))
        self.assertEqual(level, "Low")
        self.assertTrue(any("Exam values filled in from the photo" in reason for reason in reasons))
        level, _ = plan_confidence("Onlay", "Onlay", 0.9, {"Tooth_Status": "High"}, set(), [], ("Occlusal_Load",))
        self.assertEqual(level, "Moderate")
        self.assertEqual(plan_confidence("Onlay", "Onlay", 0.9, {"Tooth_Status": "High"}, set(), [])[0], "High")


if __name__ == "__main__":
    unittest.main()
