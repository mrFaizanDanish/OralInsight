"""Left and right: is this photo stored reversed, and can the app be sure about it?

The tooth detector numbers every photo as if the patient's right side were on the left of the picture. That
holds for front views, for direct views of one jaw and for mouth-mirror views taken from the front. Two kinds
of photo can break it, and the teeth themselves cannot show it, because a mirrored left side looks like a
right side:

  - side views photographed in a mirror and stored reversed. A small classifier on the tooth detector's own
    description of the photo recognises them (training/side_view_study.py); the numbers are then swapped. It goes by
    the style of the photo, not by left and right themselves: a copy turned over gets the same answer. On photos like
    those it was made from it is nearly always right, for any other photo it is a guess. So a swap
    always asks the dentist to check;
  - one jaw seen upside down (lower front teeth at the top, or upper front teeth at the bottom). Nearly always
    a mouth-mirror view, where the rule holds, but a photo taken from behind the patient looks the same.

Whenever the app cannot be sure it says so, and the dentist settles it with "Swap left and right".
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

SWAP = 0.6    # the classifier must be this certain before the numbers are swapped (halfway between reversed and direct photos)
SURE = 0.8    # and this certain that a side view is not reversed, or the dentist is asked to check


def view_of(teeth) -> str:
    """"side", "upside down" (one jaw), or "plain", from numbered teeth ((fdi, box), ...)."""
    if len(teeth) < 4:
        return "plain"
    upper = [fdi < 30 for fdi, _ in teeth]
    if 1 < sum(upper) < len(teeth) - 1:
        right = [fdi for fdi, _ in teeth if fdi // 10 in (1, 4)]
        left = [fdi for fdi, _ in teeth if fdi // 10 in (2, 3)]
        larger, smaller = (right, left) if len(right) >= len(left) else (left, right)
        # a side that reaches its back teeth, or the first premolars of both jaws (then it is a front view)
        back = lambda side: any(fdi % 10 >= 5 for fdi in side) or len({fdi for fdi in side if fdi % 10 == 4}) > 1
        return "side" if back(larger) and not back(smaller) and len(larger) >= 0.55 * len(teeth) else "plain"
    height = lambda box: (box[1] + box[3]) / 2
    front = [height(box) for fdi, box in teeth if fdi % 10 <= 2]
    rear = [height(box) for fdi, box in teeth if fdi % 10 >= 5]
    if not front or not rear:
        return "plain"
    front_at_top = sum(front) / len(front) < sum(rear) / len(rear)
    return "plain" if front_at_top == (2 * sum(upper) > len(teeth)) else "upside down"


class SideModel(NamedTuple):
    weights: np.ndarray
    bias: float

    @classmethod
    def load(cls, path: Path) -> "SideModel":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["weights"].astype(np.float64), float(data["bias"]))

    def reversed_probability(self, features) -> float:
        """How probably a side view with these features (tooth_pipeline.photo_features) is stored reversed."""
        score = float(np.asarray(features, dtype=np.float64).ravel() @ self.weights + self.bias)
        return float(1 / (1 + np.exp(-np.clip(score, -50, 50))))


def settle(teeth, features, model: SideModel | None) -> tuple[bool, bool]:
    """(swap the numbers, left and right are uncertain) for the numbered teeth of one photo."""
    view = view_of(teeth)
    if view == "upside down":
        return False, True
    if view != "side":
        return False, False
    if model is None or features is None:
        return False, True
    probability = model.reversed_probability(features)
    return probability >= SWAP, probability > 1 - SURE
