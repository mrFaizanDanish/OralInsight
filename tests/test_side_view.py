"""Left and right of the whole photo: views, swapping, and saying when it is uncertain."""
import sys
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT)]
import engine  # noqa: E402
import side_view  # noqa: E402
from tooth_pipeline import Detections, ToothDetection, find_gaps  # noqa: E402


def row(numbers, y, step=100):
    return [(fdi, (i * step, y, i * step + 90, y + 90)) for i, fdi in enumerate(numbers)]


RIGHT_SIDE = row([17, 16, 14, 13, 12, 11, 21], 0) + row([47, 46, 45, 44, 43, 42, 41, 31], 120)
FRONT = row([15, 14, 13, 12, 11, 21, 22, 23, 24, 25], 0) + row([45, 44, 43, 42, 41, 31, 32, 33, 34, 35], 120)


def arch(numbers, front_at_top):
    """One jaw seen from the biting side: a half circle."""
    boxes = []
    for i, fdi in enumerate(numbers):
        angle = np.pi * i / (len(numbers) - 1)
        x, y = 500 - 400 * np.cos(angle), 400 * np.sin(angle) * (-1 if front_at_top else 1) + 450
        boxes.append((fdi, (x - 40, y - 40, x + 40, y + 40)))
    return boxes


UPPER = [17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27]
LOWER = [47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37]


def model(score):
    """A classifier that gives every photo this score, for features [1, 0]."""
    return side_view.SideModel(np.array([score, 0.0]), 0.0)


class SideViewTest(unittest.TestCase):
    def test_views(self):
        self.assertEqual(side_view.view_of(RIGHT_SIDE), "side")
        self.assertEqual(side_view.view_of(FRONT), "plain")
        cut = row([15, 14, 13, 12, 11, 21, 22, 23, 24], 0) + row([46, 45, 44, 43, 42, 41, 31, 32, 33, 34], 120)
        self.assertEqual(side_view.view_of(cut), "plain")                        # a front view cut off on one side
        self.assertEqual(side_view.view_of(arch(UPPER, True)), "plain")
        self.assertEqual(side_view.view_of(arch(LOWER, False)), "plain")
        self.assertEqual(side_view.view_of(arch(UPPER, False)), "upside down")
        self.assertEqual(side_view.view_of(arch(LOWER, True)), "upside down")
        self.assertEqual(side_view.view_of([]), "plain")
        self.assertEqual(side_view.view_of(RIGHT_SIDE[:2]), "plain")

    def test_when_numbers_are_swapped_and_when_it_is_uncertain(self):
        settle = lambda teeth, m: side_view.settle(teeth, [1.0, 0.0], m)
        self.assertEqual(settle(RIGHT_SIDE, model(5)), (True, True))            # a swap is always shown for checking
        self.assertEqual(settle(RIGHT_SIDE, model(-5)), (False, False))
        self.assertEqual(settle(RIGHT_SIDE, model(0.2)), (False, True))         # not certain enough to swap, but to ask
        self.assertEqual(settle(RIGHT_SIDE, model(-1)), (False, True))
        self.assertEqual(settle(RIGHT_SIDE, None), (False, True))
        self.assertTrue(all(type(value) is bool for value in settle(RIGHT_SIDE, model(5))))   # the page gets them as JSON
        self.assertEqual(settle(FRONT, model(5)), (False, False))                # only side views are ever swapped
        self.assertEqual(settle(arch(LOWER, True), model(5)), (False, True))

    def test_swapping_keeps_boxes_order_faint_boxes_and_gaps(self):
        teeth = Detections(ToothDetection(fdi, tuple(map(float, box)), 0.9) for fdi, box in RIGHT_SIDE)
        teeth.faint = ((1.0, 2.0, 3.0, 4.0),)
        engine.get_side_model.cache_clear()
        with unittest.mock.patch.object(engine, "get_side_model", return_value=model(5)), \
                unittest.mock.patch.object(engine, "photo_features", return_value=np.array([1.0, 0.0])):
            swapped, uncertain = engine.settle_sides_of_photo(teeth, None)
        self.assertTrue(uncertain)       # the dentist is asked to check every swap
        self.assertEqual(swapped.faint, teeth.faint)
        self.assertEqual([t.fdi for t in swapped], sorted(t.fdi for t in swapped))
        before, after = {t.xyxy: t.fdi for t in teeth}, {t.xyxy: t.fdi for t in swapped}
        self.assertEqual(after[before and next(iter(before))], 27)
        self.assertEqual({box: {1: 2, 2: 1, 3: 4, 4: 3}[f // 10] * 10 + f % 10 for box, f in before.items()}, after)
        self.assertEqual([g.fdi for g in find_gaps(swapped)], [{1: 2, 2: 1, 3: 4, 4: 3}[g.fdi // 10] * 10 + g.fdi % 10 for g in find_gaps(teeth)])


if __name__ == "__main__":
    unittest.main()
