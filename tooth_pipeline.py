"""Tooth detection utilities for the photo-based restoration workflow."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import logging
import math
import statistics

import numpy as np
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn


FDI_CLASSES = tuple(
    quadrant * 10 + tooth
    for quadrant in (1, 2, 3, 4)
    for tooth in range(1, 9)
)


@dataclass(frozen=True)
class ToothBox:
    xyxy: tuple[float, float, float, float]
    confidence: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def width(self) -> float:
        return self.xyxy[2] - self.xyxy[0]


@dataclass(frozen=True)
class ToothDetection:
    fdi: int
    xyxy: tuple[float, float, float, float]
    confidence: float
    support: float = 1.0     # see number_support


class ToothAttentionMIL(nn.Module):
    def __init__(self, feature_size: int, field_classes: dict[str, int]):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.heads = nn.ModuleDict({
            field: nn.Linear(feature_size, count)
            for field, count in field_classes.items()
        })

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        scores = self.attention(features).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
        attention = scores.softmax(dim=1)
        pooled = (features * attention.unsqueeze(-1)).sum(dim=1)
        bag_logits = {field: head(pooled) for field, head in self.heads.items()}
        instance_logits = {
            field: head(features) for field, head in self.heads.items()
        }
        return bag_logits, instance_logits, attention


_ARCH_ORDER = (-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8)


def _arch_slot(fdi: int) -> int:
    """Index of a tooth along its arch, from the patient's right to left."""
    quadrant, position = divmod(fdi, 10)
    return _ARCH_ORDER.index(-position if quadrant in (1, 4) else position)


def _slot_fdi(slot: int, upper: bool) -> int:
    signed = _ARCH_ORDER[slot]
    quadrant = (1 if signed < 0 else 2) if upper else (4 if signed < 0 else 3)
    return quadrant * 10 + abs(signed)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


ORDER_ROWS = True     # see order_rows; switched off only to measure its effect
WEAK_ROW_END = True   # a weak back tooth behind missing teeth may be kept; switched off only to measure its effect


def _centre(xyxy):
    return (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2


def _row_path(teeth):
    """The teeth of one arch in their order along the row (works for straight and U-shaped rows):
    start from the most confident tooth and keep adding the nearest remaining tooth to whichever
    end of the chain it is closest to, so the chain grows outward to both ends of the row."""
    left = list(teeth)
    path = [max(left, key=lambda t: t[2])]
    left.remove(path[0])
    while left:
        ends = (_centre(path[0][1]), _centre(path[-1][1]))
        nearest = min(left, key=lambda t: min(math.dist(end, _centre(t[1])) for end in ends))
        left.remove(nearest)
        point = _centre(nearest[1])
        if len(path) > 1 and math.dist(ends[0], point) < math.dist(ends[1], point):
            path.insert(0, nearest)
        else:
            path.append(nearest)
    # The path may run either way; keep the direction that agrees best with the detector's numbers.
    slots = [_arch_slot(t[0]) for t in path]
    rising = sum(b > a for a, b in zip(slots, slots[1:]))
    falling = sum(b < a for a, b in zip(slots, slots[1:]))
    return path if rising >= falling else path[::-1]


def order_rows(boxes):
    """Make the numbers of each arch run in order along the row.

    Along a row the arch positions (from the patient's right molars to the left molars) must rise.
    The detector sometimes breaks this (34 and 35 swapped, or 12, 11, 13 in a row), mostly on small
    photos. Where it does, this picks the rising numbering closest to the detector's numbers,
    weighting each tooth by the detector's confidence. Skipped numbers are left alone: forcing
    consecutive numbers was measured to make numbering worse, as the detector often misses a tooth.
    Boxes are (fdi, xyxy, score); the same boxes are returned, renumbered where needed.
    """
    result = []
    for upper in (True, False):
        teeth = [box for box in boxes if (box[0] < 30) == upper]
        if not 3 <= len(teeth) <= 16:
            result += teeth
            continue
        path = _row_path(teeth)
        n, slots = len(path), [_arch_slot(t[0]) for t in path]
        if all(b > a for a, b in zip(slots, slots[1:])):   # already in order
            result += teeth
            continue
        # best[i][s]: least cost with path[i] at slot s; numbers rise strictly along the path.
        inf = math.inf
        best = [[inf] * 16 for _ in range(n)]
        back = [[-1] * 16 for _ in range(n)]
        for s in range(16):
            best[0][s] = path[0][2] * abs(s - slots[0])
        for i in range(1, n):
            for s in range(i, 16):
                p = min(range(i - 1, s), key=lambda k: best[i - 1][k])
                if best[i - 1][p] < inf:
                    best[i][s], back[i][s] = best[i - 1][p] + path[i][2] * abs(s - slots[i]), p
        s = min(range(16), key=lambda k: best[n - 1][k])
        chosen = [0] * n
        for i in range(n - 1, -1, -1):
            chosen[i] = s
            s = back[i][s]
        result += [(_slot_fdi(slot, upper), t[1], t[2]) for slot, t in zip(chosen, path)]
    return result


SETTLE_SIDES = True   # see settle_sides; switched off only to measure its effect
SETTLE_WEAK = True    # weak boxes follow the settled layout too; switched off only to measure its effect
SAME_TOOTH = 0.7      # two confident boxes that overlap more than this show one tooth
WALK_REPEATS = True   # a repeated number may move past taken neighbours; switched off only to measure its effect


def settle_sides(boxes):
    """Make left and right consistent within a photo.

    A tooth's quadrant must agree with where it stands: in each arch the patient's right teeth are
    all on one side of the left teeth, and both arches agree which side that is. The detector
    sometimes mixes the two (17, 26, 14, 24 ... along one row), mostly on small side-view photos.
    This chooses the left/right layout that the confident boxes support most, and returns a function
    that gives any box its number under that layout (the tooth position is kept, only the side changes).
    """
    def centre_x(box):
        return (box[1][0] + box[1][2]) / 2

    best = None
    for right_first in (True, False):   # are the patient's right teeth on the left of the image?
        cost, splits = 0.0, {}
        for upper in (True, False):
            arch = sorted((box for box in boxes if (box[0] < 30) == upper), key=centre_x)
            is_right = [box[0] // 10 in (1, 4) for box in arch]
            options = []
            for k in range(len(arch) + 1):   # arch[:k] stand on the image's left side
                # the two sides meet at the front teeth, never between back teeth
                if 0 < k < len(arch) and max(arch[k - 1][0] % 10, arch[k][0] % 10) > 3:
                    continue
                wrong = sum(box[2] for i, box in enumerate(arch) if is_right[i] != ((i < k) == right_first))
                options.append((wrong, k))
            wrong, k = min(options)
            cost += wrong
            xs = [centre_x(box) for box in arch]
            splits[upper] = (-math.inf if k == 0 else math.inf if k == len(arch) else (xs[k - 1] + xs[k]) / 2)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, right_first, splits)
    cost, right_first, splits = best
    if cost <= 0 and not SETTLE_WEAK:
        return lambda box: box

    def settled(box):
        fdi, xyxy, score = box
        split = splits[fdi < 30]
        # The confident boxes already agree: the layout is known only in a row that shows both sides,
        # and there it still puts a weaker box (added later) on the side where it stands.
        if cost <= 0 and not math.isfinite(split):
            return box
        on_image_left = (xyxy[0] + xyxy[2]) / 2 < split
        should_be_right = on_image_left == right_first
        return (fdi if (fdi // 10 in (1, 4)) == should_be_right else swap_side(fdi)), xyxy, score

    return settled


STRAY_JAW = True      # see stray_jaw; switched off only to measure its effect


def stray_jaw(boxes):
    """In a photo of one jaw, a single tooth with a number of the other: 26 between 35 and 37, while 36 is free, is 36.
    Where more teeth of the other jaw are in view it would take real neighbours for strays, so it is left out there."""
    by_fdi = {box[0]: box for box in boxes}
    upper_teeth = sum(box[0] < 30 for box in boxes)
    for fdi, xyxy, score in boxes:
        if (upper_teeth if fdi < 30 else len(boxes) - upper_teeth) > 1:
            continue
        number = other_jaw(fdi)
        slot, upper = _arch_slot(number), number < 30
        if number in by_fdi or not 0 < slot < 15:
            continue
        sides = [by_fdi.get(_slot_fdi(slot + step, upper)) for step in (-1, 1)]
        if None in sides:
            continue
        (ax, ay), (bx, by), (x, y) = _centre(sides[0][1]), _centre(sides[1][1]), _centre(xyxy)
        # inside the circle between its neighbours
        if (x - ax) * (x - bx) + (y - ay) * (y - by) < 0:
            del by_fdi[fdi]
            by_fdi[number] = (number, xyxy, score)
    return list(by_fdi.values())


LAST_MOLAR = True     # see last_molars; switched off only to measure its effect
# Free space, in widths of that molar, from which a lone 8 is believed, by the last tooth found in front of it. From the
# labels of the training patients: behind a 4 the last molar was a 7 in all 84 quarters, behind a 5 it was the 7 four
# times as often up to a space of 1.5 (training/last_molar_study.py). The limit behind a 6 comes from the tune patients.
EIGHT_SPACE = {6: 0.5, 5: 1.5, 4: 2.5, 3: 1.5}


def last_molars(boxes):
    """A wisdom tooth number without a second molar is nearly always the second molar, counted one too far. The 8
    stays only when the space in front of it is large enough (EIGHT_SPACE)."""
    by_fdi = {box[0]: box for box in boxes}
    size = lambda xyxy: math.sqrt((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
    for quadrant in (1, 2, 3, 4):
        last, second = quadrant * 10 + 8, quadrant * 10 + 7
        before = next((number for number in range(second - 1, quadrant * 10, -1) if number in by_fdi), None)
        if last not in by_fdi or second in by_fdi or before is None:
            continue
        molar, other = by_fdi[last][1], by_fdi[before][1]
        space = math.dist(_centre(molar), _centre(other)) - (size(molar) + size(other)) / 2
        if space < EIGHT_SPACE.get(before % 10, 0) * size(molar):
            by_fdi[second] = (second, molar, by_fdi.pop(last)[2])
    return list(by_fdi.values())


def clean_detections(
    boxes: Sequence[tuple[int, tuple[float, float, float, float], float]],
    confidence: float = 0.4,
    weak_confidence: float = 0.2,
) -> list[ToothDetection]:
    """Turn raw (fdi, xyxy, score) boxes into one numbered box per tooth.

    - one tooth outlined twice keeps only its stronger box;
    - two different teeth given the same number: the second takes the free neighbouring number;
    - a weaker box is accepted only when it fills a free number next to a tooth already found.
    """
    ordered = sorted(
        (box for box in boxes if box[1][2] > box[1][0] and box[1][3] > box[1][1]),
        key=lambda box: -box[2],
    )
    kept = []
    for box in ordered:
        if box[2] >= confidence and not any(_iou(box[1], other[1]) > SAME_TOOTH for other in kept):
            kept.append(box)

    if SETTLE_SIDES and kept:
        settled = settle_sides(kept)
        kept = [settled(box) for box in kept]
        ordered = [settled(box) for box in ordered]

    by_fdi: dict[int, tuple] = {}
    repeated = []
    for box in kept:
        if box[0] in by_fdi:
            repeated.append(box)
        else:
            by_fdi[box[0]] = box

    def centre(xyxy):
        return (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2

    for fdi, xyxy, score in repeated:
        upper, slot, first = fdi < 30, _arch_slot(fdi), by_fdi[fdi]
        free = [
            other for other in (slot - 1, slot + 1)
            if 0 <= other < 16 and _slot_fdi(other, upper) not in by_fdi
        ]
        same_arch = [
            (_arch_slot(number), centre(box[1]))
            for number, box in by_fdi.items()
            if (number < 30) == upper and number != fdi
        ]
        if not same_arch or not (free or WALK_REPEATS):
            continue
        # The nearest numbered tooth shows which way the numbers run in the photo.
        guide_slot, guide = min(same_arch, key=lambda item: abs(item[0] - slot))
        here, there = centre(first[1]), centre(xyxy)
        toward = (there[0] - here[0]) * (guide[0] - here[0]) + (there[1] - here[1]) * (guide[1] - here[1]) > 0
        step = (1 if guide_slot > slot else -1) * (1 if toward else -1)
        if not free:
            # Both neighbours are taken: the tooth may stand further along the row (a molar behind the
            # last one found). Take the next free number that way, if the box stands past the taken
            # teeth, nearer the last of them than the first tooth with this number.
            for distance in (2, 3):
                target = slot + distance * step
                if not 0 <= target < 16:
                    break
                if _slot_fdi(target, upper) in by_fdi:
                    continue
                passed = by_fdi.get(_slot_fdi(target - step, upper))
                if passed and math.dist(there, centre(passed[1])) < math.dist(there, here):
                    number = _slot_fdi(target, upper)
                    by_fdi[number] = (number, xyxy, score)
                break
            continue
        if slot + step in free:
            number = _slot_fdi(slot + step, upper)
            by_fdi[number] = (number, xyxy, score)
        elif slot - step in free:  # that side is taken: the first tooth moves the other way instead
            number = _slot_fdi(slot - step, upper)
            by_fdi[number] = (number, first[1], first[2])
            by_fdi[fdi] = (fdi, xyxy, score)

    for fdi, xyxy, score in ordered:
        if not weak_confidence <= score < confidence or fdi in by_fdi:
            continue
        upper, slot = fdi < 30, _arch_slot(fdi)
        beside_found = any(
            0 <= other < 16 and _slot_fdi(other, upper) in by_fdi
            for other in (slot - 1, slot + 1)
        )
        if not beside_found and WEAK_ROW_END:
            # A back tooth behind missing teeth has no found neighbour (44 found, 45 and 46 missing,
            # 47 seen weakly). Accept it when it continues its own side of the row further back:
            # at least two teeth of that side are found, all nearer the front, and it stands further
            # from the front tooth than the last of them.
            quadrant = [(n % 10, box) for n, box in by_fdi.items() if n // 10 == fdi // 10]
            if len(quadrant) >= 2 and all(position < fdi % 10 for position, _ in quadrant):
                front = _centre(min(quadrant)[1][1])
                last = _centre(max(quadrant)[1][1])
                beside_found = math.dist(front, _centre(xyxy)) > math.dist(front, last)
        if beside_found and not any(_iou(xyxy, box[1]) > 0.3 for box in by_fdi.values()):
            by_fdi[fdi] = (fdi, xyxy, score)

    final = list(by_fdi.values())
    if ORDER_ROWS:
        final = order_rows(final)
    if STRAY_JAW:
        final = stray_jaw(final)
    if LAST_MOLAR:
        final = last_molars(final)
    return [ToothDetection(fdi, tuple(map(float, xyxy)), float(score)) for fdi, xyxy, score in sorted(final)]


NUMBER_SURE = 0.5    # below this support a tooth's number is shown as uncertain; from training/number_check_study.py


def number_support(fdi: int, xyxy, boxes) -> float:
    """How clearly the detector speaks for this number: its best score for the number at this place, minus its
    best score for any other number there. A number given by a rule, against the detector's own reading, gets
    a low or negative value."""
    here = [(number, score) for number, box, score in boxes if _iou(xyxy, box) > 0.5]
    return (max((score for number, score in here if number == fdi), default=0.0)
            - max((score for number, score in here if number != fdi), default=0.0))


def swap_side(fdi: int) -> int:
    """The same tooth on the other side of the mouth (11 <-> 21, 36 <-> 46)."""
    quadrant, position = divmod(fdi, 10)
    return {1: 2, 2: 1, 3: 4, 4: 3}[quadrant] * 10 + position


@dataclass(frozen=True)
class ToothGap:
    """A missing tooth: a free FDI number with real space between two teeth that were found."""
    fdi: int
    xyxy: tuple[float, float, float, float]
    span: int                    # how many teeth are missing in this gap
    neighbours: tuple[int, int]  # the found teeth on either side


class Detections(list):
    """The teeth found in a photo. `faint` holds the boxes too weak to count as a tooth; a faint box
    in a space still shows that something tooth-like is there, so the space is not offered as a gap."""
    faint: tuple = ()
    jaw_uncertain: bool = False   # upper and lower numbers were mixed in a photo of one jaw (jaws_mixed)


GAP_SAME_ARCH_ONLY = True   # only teeth of the gap's own row can fill it; switched off only to measure its effect


def find_gaps(detections: Sequence[ToothDetection], min_space: float = 1.5) -> list[ToothGap]:
    """Missing teeth between found teeth of one arch.

    A skipped number alone is not a gap (the numbering may simply be off by one): the two
    neighbours must also stand at least `min_space` tooth-widths apart, centre to centre.
    A gap at the end of the arch cannot be told from teeth outside the photo, so it is not reported.
    """
    gaps = []
    for upper in (True, False):
        arch = sorted(
            (tooth for tooth in detections if (tooth.fdi < 30) == upper),
            key=lambda tooth: _arch_slot(tooth.fdi),
        )
        for before, after in zip(arch, arch[1:]):
            first, last = _arch_slot(before.fdi), _arch_slot(after.fdi)
            missing = last - first - 1
            if missing < 1:
                continue
            (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = before.xyxy, after.xyxy
            ax, ay, bx, by = (ax1 + ax2) / 2, (ay1 + ay2) / 2, (bx1 + bx2) / 2, (by1 + by2) / 2
            size = (math.sqrt((ax2 - ax1) * (ay2 - ay1)) + math.sqrt((bx2 - bx1) * (by2 - by1))) / 2
            length = math.hypot(bx - ax, by - ay)
            if length < min_space * size:
                continue
            # A tooth standing in the space (even one seen only faintly) means the numbers are off
            # there or a tooth was not recognised, not that a tooth is missing.
            occupied = False
            faint = [ToothDetection(0, xyxy, 0.0) for xyxy in getattr(detections, "faint", ())
                     if max(_iou(xyxy, before.xyxy), _iou(xyxy, after.xyxy)) < 0.5]
            for other in list(detections) + faint:
                if other is before or other is after:
                    continue
                # In a side view the other row's teeth sit just above or below the space: they do not fill it.
                # But a tooth of the other row that covers the middle of the space hides what is there
                # (lower front teeth behind the upper ones in a closed bite), so the space stays unknown.
                if GAP_SAME_ARCH_ONLY and other.fdi and (other.fdi < 30) != upper:
                    mx, my = (ax + bx) / 2, (ay + by) / 2
                    x1, y1, x2, y2 = other.xyxy
                    if not (x1 <= mx <= x2 and y1 <= my <= y2):
                        continue
                    occupied = True
                    break
                ox, oy = (other.xyxy[0] + other.xyxy[2]) / 2, (other.xyxy[1] + other.xyxy[3]) / 2
                along = ((ox - ax) * (bx - ax) + (oy - ay) * (by - ay)) / (length * length)
                across = abs((ox - ax) * (by - ay) - (oy - ay) * (bx - ax)) / length
                if 0.15 < along < 0.85 and across < 0.6 * size:
                    occupied = True
                    break
            if occupied:
                continue
            for step in range(1, missing + 1):
                share = step / (missing + 1)
                cx, cy = ax + (bx - ax) * share, ay + (by - ay) * share
                half = size * 0.4
                gaps.append(ToothGap(
                    _slot_fdi(first + step, upper),
                    (cx - half, cy - half, cx + half, cy + half),
                    missing,
                    (before.fdi, after.fdi),
                ))
    return gaps


def gap_findings(gap: ToothGap, status_by_fdi: dict[int, str]) -> dict[str, str]:
    """Photo findings for a missing tooth, from its number and the teeth beside the gap."""
    quadrant, position = divmod(gap.fdi, 10)
    restored = any(status_by_fdi.get(fdi) in ("Restored", "Crowned") for fdi in gap.neighbours)
    return {
        "Arch": "Maxillary" if quadrant in (1, 2) else "Mandibular",
        "Tooth_Type": "Anterior" if position <= 3 else "Premolar" if position <= 5 else "Molar",
        "Tooth_Status": "Missing",
        "Remaining_Structure": "NA",
        "Cusp_Involvement": "NA",
        "Crack_Lines": "NA",
        "Missing_Span": "Bounded-single" if gap.span == 1 else "Bounded-multiple",
        "Adjacent_Teeth": "Restored" if restored else "Intact",
        "Esthetic_Concern": "Yes" if position <= 3 else "No",
    }


@lru_cache(maxsize=None)
def best_device() -> str:
    """The first graphics card that calculates correctly, otherwise the CPU.

    A faulty card does not always stop with an error: one that changed single bits while copying was found
    during this project. It would give wrong findings without any warning, so every card is tested first.
    """
    if torch.cuda.is_available():
        numbers = torch.randn(1024, 1024, generator=torch.Generator().manual_seed(0))
        product = numbers @ numbers
        for index in range(torch.cuda.device_count()):
            card = f"cuda:{index}"
            try:
                there = numbers.to(card)
                if torch.equal(there.clone().cpu(), numbers) and torch.allclose((there @ there).cpu(), product, atol=0.01):
                    return card
                problem = "it calculates wrongly"
            except RuntimeError as error:
                problem = str(error).splitlines()[0]
            logging.getLogger("oral_insight").warning("The graphics card %s is not used: %s", card, problem)
    return "cpu"


FAINT = 0.05   # weakest box the detector reports; below `weak` it only vetoes gaps


TWO_SIZES = True     # see join_looks; switched off only to measure its effect
MORE_LOOKS = True    # see second_look; switched off only to measure its effect
LARGE_TOOTH = 0.13   # middle tooth width, as a share of the longer side of the photo
SMALL_MOUTH = 0.6    # longer side of the part that holds all teeth, as a share of the longer side of the photo


def around(teeth, width: int, height: int) -> tuple:
    """The part of the photo that holds these boxes, with some margin."""
    x1, y1 = min(box[0] for box in teeth), min(box[1] for box in teeth)
    x2, y2 = max(box[2] for box in teeth), max(box[3] for box in teeth)
    more_x, more_y = 0.2 * (x2 - x1) + 10, 0.2 * (y2 - y1) + 10
    return max(0, int(x1 - more_x)), max(0, int(y1 - more_y)), min(width, int(x2 + more_x)), min(height, int(y2 + more_y))


def second_look(boxes, width: int, height: int, weak: float = 0.2):
    """What to look at again when the teeth are much larger or smaller than in ordinary photos of a mouth.

    Returns "smaller" (the whole photo again as a smaller picture: a few teeth fill it, or no tooth was found),
    (x1, y1, x2, y2) (only this part, enlarged: the mouth is a small part of a larger picture), or None.
    The limits come from a framing test on the tune patients (far and near copies of the labelled photos).
    """
    teeth = [box for _, box, score in boxes if score >= weak]
    longer = max(width, height)
    if not teeth or statistics.median(box[2] - box[0] for box in teeth) > LARGE_TOOTH * longer:
        return "smaller"
    part = around(teeth, width, height)
    return part if max(part[2] - part[0], part[3] - part[1]) < SMALL_MOUTH * longer else None


def _look(model, image: Image.Image, imgsz: int, device: str):
    result = model.predict(source=image, device=device, conf=FAINT, imgsz=imgsz, verbose=False)[0].boxes
    return [
        (FDI_CLASSES[int(class_index)], tuple(map(float, coordinates)), float(score))
        for coordinates, score, class_index in zip(result.xyxy.cpu().tolist(), result.conf.cpu().tolist(), result.cls.cpu().tolist())
        if 0 <= int(class_index) < len(FDI_CLASSES)
    ]


def trained_size(model) -> int:
    """The picture size the detector was trained at (stored in the weights file)."""
    trained = getattr(model, "overrides", {}).get("imgsz", 640)
    return int(trained[0] if isinstance(trained, (list, tuple)) else trained)


BACKBONE_END = 10   # the last layer of the detector that describes the picture, before the search for teeth


def photo_features(model, image: Image.Image, device: str | None = None) -> np.ndarray:
    """The detector's own description of the whole photo: mean and maximum of each channel of its last backbone layer,
    at two thirds of the full picture size. side_view.py uses it."""
    image, device = image.convert("RGB"), device or best_device()
    look = lambda: _look(model, image, part_of(trained_size(model), TWO_THIRDS), device)
    if getattr(model, "predictor", None) is None:
        look()   # the network that really runs is built by the first look
    net = model.predictor.model
    net = getattr(net, "model", net)
    seen = []
    hook = getattr(net, "model", net)[BACKBONE_END].register_forward_hook(lambda layer, given, made: seen.append(made))
    try:
        look()
    finally:
        hook.remove()
    channels = seen[-1][0].float()
    return torch.cat([channels.mean((1, 2)), channels.amax((1, 2))]).cpu().numpy()


def part_of(imgsz: int, share: float) -> int:
    """A smaller picture size that the detector accepts (a multiple of 32)."""
    return int(imgsz * share / 32 + 1e-6) * 32


TWO_THIRDS, HALF, SMALL = 2 / 3, 0.5, 0.4   # shares of the full picture size


def join_looks(*looks):
    """Boxes of several looks at one photo. Where two looks read the same number at the same place, the surer one
    stays. A smaller copy hides compression marks and noise, the full size shows small teeth: together they number
    more teeth right than either alone, on clean and on damaged photos of the tune patients."""
    kept = []
    for box in sorted((box for look in looks for box in look), key=lambda box: -box[2]):
        if not any(box[0] == other[0] and _iou(box[1], other[1]) > 0.5 for other in kept):
            kept.append(box)
    return kept


def other_jaw(fdi: int) -> int:
    """The same tooth in the other jaw (11 <-> 41, 26 <-> 36)."""
    return {1: 4, 2: 3, 3: 2, 4: 1}[fdi // 10] * 10 + fdi % 10


def jaws_mixed(boxes, confidence: float = 0.4) -> bool:
    """Does a photo of one jaw carry numbers of both? Where both jaws are in the picture, upper teeth stand above lower
    ones; without at least half as many such pairs as the jaw with fewer teeth has teeth, there is only one jaw.
    (Tune patients: all 344 photos that show both jaws pass.)"""
    teeth = []
    for box in sorted(boxes, key=lambda box: -box[2]):
        if box[2] >= confidence and not any(_iou(box[1], other[1]) > SAME_TOOTH for other in teeth):
            teeth.append(box)
    upper, lower = ([box for _, box, _ in (t for t in teeth if (t[0] < 30) == jaw)] for jaw in (True, False))
    if len(teeth) < 4 or not upper or not lower:
        return False
    above = sum(
        min(u[2], l[2]) - max(u[0], l[0]) > 0.3 * min(u[2] - u[0], l[2] - l[0]) and u[1] + u[3] < l[1] + l[3]
        for u in upper for l in lower
    )
    return above < 0.5 * min(len(upper), len(lower))


def one_jaw(boxes):
    """All boxes with numbers of the jaw that the detector speaks for more."""
    upper = sum(score if fdi < 30 else -score for fdi, _, score in boxes) >= 0
    return join_looks([(fdi if (fdi < 30) == upper else other_jaw(fdi), box, score) for fdi, box, score in boxes])


LITTLE_EVIDENCE = 4   # below this the photo is looked at in more ways


def evidence(found) -> float:
    """How clearly the detector speaks for the numbers of a photo: the sum of number_support. Below LITTLE_EVIDENCE
    detector_detections also tries a smaller picture and the mouth cut out, and keeps the way with the most. On the
    tune patients this changes nothing on clear photos, and gives more teeth on damaged and distant ones."""
    return sum(max(0.0, tooth.support) for tooth in found)


def detector_detections(
    model, image: Image.Image, confidence: float = 0.4, device: str | None = None,
    imgsz: int | None = None,
) -> list[ToothDetection]:
    weak = min(0.2, confidence)
    if imgsz is None:
        imgsz = trained_size(model)
    image, device = image.convert("RGB"), device or best_device()
    done = {}

    def look(share, part=None):
        """The whole photo, or a part of it, at this share of the full picture size; in coordinates of the photo."""
        if (share, part) not in done:
            x, y = part[:2] if part else (0, 0)
            boxes = _look(model, image.crop(part) if part else image, part_of(imgsz, share), device)
            done[share, part] = [(fdi, (box[0] + x, box[1] + y, box[2] + x, box[3] + y), score) for fdi, box, score in boxes]
        return done[share, part]

    def number(boxes, only_one_jaw=False):
        """The numbered teeth of these boxes."""
        seen = boxes
        if jaw_uncertain := only_one_jaw or jaws_mixed(boxes, confidence):
            seen = join_looks(boxes, look(HALF))
            boxes = one_jaw(seen)
        found = Detections(
            replace(tooth, support=number_support(tooth.fdi, tooth.xyxy, seen))
            for tooth in clean_detections([box for box in boxes if box[2] >= weak], confidence, weak)
        )
        found.faint = tuple(box[1] for box in boxes if box[2] < weak)
        found.jaw_uncertain = jaw_uncertain
        return found

    usual = (TWO_THIRDS, 1) if TWO_SIZES else (1,)
    boxes = join_looks(*map(look, usual))
    if not MORE_LOOKS:
        return number(boxes)
    again = second_look(boxes, *image.size, weak)
    if again == "smaller":   # the full size is left out: it sees parts of a very large tooth as teeth
        boxes = join_looks(look(TWO_THIRDS), look(SMALL), look(HALF))
    elif again:
        boxes = join_looks(*(look(share, again) for share in usual))
    found = number(boxes)
    if evidence(found) < LITTLE_EVIDENCE:
        one = found.jaw_uncertain   # a photo of one jaw stays one, however it is looked at
        ways = [found, number(join_looks(look(SMALL), look(HALF)), one)]
        every = join_looks(*(look(share) for share in (TWO_THIRDS, 1, SMALL, HALF)))
        if teeth := [box for _, box, score in every if score >= 0.25]:
            part = around(teeth, *image.size)
            ways += [number(join_looks(look(large, part), look(small, part)), one) for large, small in ((1, TWO_THIRDS), (HALF, SMALL))]
        found = max(ways, key=evidence)
    return found


def _view_name(view: str) -> str:
    return view.lower().replace("_view", "").replace(" ", "_")


def _rows(boxes: Sequence[ToothBox], image_height: int) -> list[list[ToothBox]]:
    ordered = sorted(boxes, key=lambda box: box.center[1])
    if len(ordered) < 2:
        return [ordered] if ordered else []

    gaps = [
        ordered[index + 1].center[1] - ordered[index].center[1]
        for index in range(len(ordered) - 1)
    ]
    split = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[split] < 0.08 * image_height:
        return [ordered]
    return [ordered[: split + 1], ordered[split + 1 :]]


def _number_side(
    boxes: Sequence[ToothBox], quadrant: int, *, reverse: bool = False
) -> list[ToothDetection]:
    ordered = sorted(boxes, key=lambda box: box.center[0], reverse=reverse)
    return [
        ToothDetection(quadrant * 10 + index, box.xyxy, box.confidence)
        for index, box in enumerate(ordered[:8], start=1)
    ]


def _number_occlusal(
    boxes: Sequence[ToothBox],
    *,
    arch: str,
    mirrored: bool,
) -> list[ToothDetection]:
    if not boxes:
        return []

    center_x = sum(box.center[0] for box in boxes) / len(boxes)
    center_y = sum(box.center[1] for box in boxes) / len(boxes)
    front_angle = -math.pi / 2 if arch == "maxillary" else math.pi / 2
    left_is_patient_left = mirrored
    detections: list[ToothDetection] = []

    for image_left in (True, False):
        side = [
            box
            for box in boxes
            if (box.center[0] < center_x) == image_left
        ]
        if not side:
            continue

        patient_left = image_left == left_is_patient_left
        if arch == "maxillary":
            quadrant = 2 if patient_left else 1
            clockwise = not image_left
        else:
            quadrant = 3 if patient_left else 4
            clockwise = image_left

        def distance(box: ToothBox) -> tuple[float, float]:
            angle = math.atan2(box.center[1] - center_y, box.center[0] - center_x)
            delta = (
                (angle - front_angle) % (2 * math.pi)
                if clockwise
                else (front_angle - angle) % (2 * math.pi)
            )
            return delta, -box.width

        ordered = sorted(side, key=distance)
        detections.extend(
            ToothDetection(quadrant * 10 + index, box.xyxy, box.confidence)
            for index, box in enumerate(ordered[:8], start=1)
        )

    return detections


def assign_fdi_numbers(
    boxes: Sequence[ToothBox],
    view: str,
    image_width: int,
    image_height: int,
    *,
    mirrored_occlusal: bool = True,
) -> list[ToothDetection]:
    """Assign provisional FDI numbers by photo view and arch order.

    Occlusal photos default to mirrored orientation: image-left is the patient's
    left. Numbering is geometric and should not be treated as clinician-verified.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if any(box.width <= 0 or box.xyxy[3] <= box.xyxy[1] for box in boxes):
        raise ValueError("Tooth boxes must have positive width and height.")

    normalized = _view_name(view)
    if normalized == "maxillary_occlusal":
        detections = _number_occlusal(
            boxes,
            arch="maxillary",
            mirrored=mirrored_occlusal,
        )
    elif normalized == "mandibular":
        detections = _number_occlusal(
            boxes,
            arch="mandibular",
            mirrored=mirrored_occlusal,
        )
    elif normalized == "frontal":
        rows = _rows(boxes, image_height)
        detections = []
        for row_index, row in enumerate(rows):
            upper = (
                row_index == 0
                if len(rows) == 2
                else sum(box.center[1] for box in row) / len(row) < image_height / 2
            )
            left = [box for box in row if box.center[0] < image_width / 2]
            right = [box for box in row if box.center[0] >= image_width / 2]
            left_quadrant, right_quadrant = ((1, 2) if upper else (4, 3))
            detections.extend(_number_side(left, left_quadrant, reverse=True))
            detections.extend(_number_side(right, right_quadrant))
    elif normalized in ("left_lateral", "right_lateral"):
        rows = _rows(boxes, image_height)
        upper_quadrant, lower_quadrant = (
            (2, 3) if normalized == "left_lateral" else (1, 4)
        )
        detections = []
        for row_index, row in enumerate(rows):
            upper = (
                row_index == 0
                if len(rows) == 2
                else sum(box.center[1] for box in row) / len(row) < image_height / 2
            )
            quadrant = upper_quadrant if upper else lower_quadrant
            by_x = sorted(row, key=lambda box: box.center[0])
            edge_count = min(3, max(1, len(by_x) // 3))
            left_width = sum(box.width for box in by_x[:edge_count]) / edge_count
            right_width = sum(box.width for box in by_x[-edge_count:]) / edge_count
            anterior_on_left = right_width > left_width
            detections.extend(
                _number_side(row, quadrant, reverse=not anterior_on_left)
            )
    else:
        raise ValueError(f"Unsupported dental photo view: {view!r}")

    detections.sort(key=lambda tooth: tooth.fdi)
    return detections


def rule_findings(
    fdi: int,
    detected_fdi: Sequence[int],
    *,
    view: str,
    status_by_fdi: dict[int, str] | None = None,
) -> dict[str, str]:
    """Derive provisional arch/type/esthetic and neighbor findings from FDI."""
    if fdi not in FDI_CLASSES:
        raise ValueError(f"Unsupported FDI number: {fdi}")
    if fdi not in detected_fdi:
        raise ValueError(f"Selected FDI {fdi} is not in the detected tooth set.")

    quadrant, position = divmod(fdi, 10)
    upper = quadrant in (1, 2)
    tooth_type = "Anterior" if position <= 3 else "Premolar" if position <= 5 else "Molar"
    esthetic = position <= (5 if upper else 3)

    same_quadrant = sorted(number % 10 for number in detected_fdi if number // 10 == quadrant)
    span = "None"
    for left, right in zip(same_quadrant, same_quadrant[1:]):
        if right - left > 1 and fdi in (quadrant * 10 + left, quadrant * 10 + right):
            span = "Bounded-single" if right - left == 2 else "Bounded-multiple"
            break
    if span == "None" and position == same_quadrant[-1] and position < 8:
        if _view_name(view) in ("maxillary_occlusal", "mandibular"):
            span = "Free-end"

    if position == 1:
        opposite = 2 if quadrant == 1 else 1 if quadrant == 2 else 4 if quadrant == 3 else 3
        neighbors = (quadrant * 10 + 2, opposite * 10 + 1)
    else:
        neighbors = (
            quadrant * 10 + position - 1,
            quadrant * 10 + position + 1,
        )
    present = [number for number in neighbors if number in detected_fdi]
    if any((status_by_fdi or {}).get(number) == "Restored" for number in present):
        adjacent = "Restored"
    elif len(present) == 2:
        adjacent = "Intact"
    else:
        adjacent = "NA"

    return {
        "Arch": "Maxillary" if upper else "Mandibular",
        "Tooth_Type": tooth_type,
        "Missing_Span": span,
        "Adjacent_Teeth": adjacent,
        "Esthetic_Concern": "Yes" if esthetic else "No",
    }


def candidate_teeth(
    detections: Sequence[ToothDetection], arch: str, tooth_type: str
) -> list[ToothDetection]:
    """Select the labeled arch/type candidates, falling back to all detections."""
    if arch not in ("Maxillary", "Mandibular"):
        raise ValueError(f"Unsupported arch: {arch!r}")
    if tooth_type not in ("Anterior", "Premolar", "Molar", "Multiple"):
        raise ValueError(f"Unsupported tooth type: {tooth_type!r}")

    if tooth_type == "Multiple":
        return list(detections)
    wanted_quadrants = (1, 2) if arch == "Maxillary" else (3, 4)
    matched = []
    for tooth in detections:
        quadrant, position = divmod(tooth.fdi, 10)
        if quadrant not in wanted_quadrants:
            continue
        if tooth_type == "Anterior" and position <= 3:
            matched.append(tooth)
        elif tooth_type == "Premolar" and 4 <= position <= 5:
            matched.append(tooth)
        elif tooth_type == "Molar" and position >= 6:
            matched.append(tooth)
    return matched or list(detections)


def crop_with_margin(
    image: Image.Image,
    xyxy: tuple[float, float, float, float],
    margin: float = 0.15,
) -> Image.Image:
    """Crop a tooth box with proportional padding, clamped to the image."""
    if margin < 0:
        raise ValueError("Crop margin cannot be negative.")
    x1, y1, x2, y2 = xyxy
    pad_x = (x2 - x1) * margin
    pad_y = (y2 - y1) * margin
    left = max(0, math.floor(x1 - pad_x))
    top = max(0, math.floor(y1 - pad_y))
    right = min(image.width, math.ceil(x2 + pad_x))
    bottom = min(image.height, math.ceil(y2 + pad_y))
    if right <= left or bottom <= top:
        raise ValueError("Tooth box does not overlap the image.")
    return image.crop((left, top, right, bottom))


def draw_numbered_boxes(
    image: Image.Image, detections: Sequence[ToothDetection], selected: int | None = None,
    gaps: Sequence[ToothGap] = (),
) -> Image.Image:
    """Return a photo copy with FDI-numbered tooth outlines; the selected tooth is highlighted.

    Missing teeth (gaps) are drawn in grey with their number followed by "?".
    """
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    scale = max(output.size) / 1000
    font_size = max(12, round(15 * scale))
    font = None
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):  # Windows, then Linux
        try:
            font = ImageFont.truetype(name, font_size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=font_size)
    teal, highlight = (15, 118, 110), (250, 204, 21)
    grey = (148, 163, 184)
    ordered = sorted(list(gaps) + list(detections), key=lambda tooth: tooth.fdi == selected)
    for tooth in ordered:
        chosen = tooth.fdi == selected
        is_gap = isinstance(tooth, ToothGap)
        color = highlight if chosen else grey if is_gap else teal
        x1, y1, x2, y2 = (round(value) for value in tooth.xyxy)
        draw.rounded_rectangle((x1, y1, x2, y2), radius=max(2, round(4 * scale)),
                               outline=color, width=max(2, round((4 if chosen else 2) * scale)))
        text = f"{tooth.fdi}?" if is_gap else str(tooth.fdi)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        pad = max(2, round(3 * scale))
        width, height = right - left + 2 * pad, bottom - top + 2 * pad
        cx = (x1 + x2) / 2
        bx1 = round(min(max(0, cx - width / 2), output.width - width))
        by1 = max(0, y1 - height - pad)
        draw.rounded_rectangle((bx1, by1, bx1 + width, by1 + height), radius=pad, fill=color)
        draw.text((bx1 + pad - left, by1 + pad - top), text, font=font,
                  fill=(17, 24, 39) if chosen else (255, 255, 255))
    return output


TOOTH_TYPE_ORDER = ("Anterior", "Premolar", "Molar")


class ToothLesionModel(torch.nn.Module):
    """Per-tooth lesion classifier trained on expert-annotated crops (Colab notebook)."""

    def __init__(self, backbone, targets, multiclass_classes):
        super().__init__()
        self.backbone = backbone
        dim = backbone.num_features + len(TOOTH_TYPE_ORDER)
        self.binary_heads = torch.nn.ModuleDict(
            {name: torch.nn.Linear(dim, 1) for name in targets}
        )
        self.remaining_head = (
            torch.nn.Linear(dim, len(multiclass_classes)) if multiclass_classes else None
        )

    def forward(self, images, tooth_type):
        features = torch.cat([self.backbone(images), tooth_type], dim=1)
        binary = {name: head(features).squeeze(1) for name, head in self.binary_heads.items()}
        multi = self.remaining_head(features) if self.remaining_head is not None else None
        return binary, multi


def backbone_size(name: str, img_size: int) -> dict:
    """Vision transformers must be told the photo size; convolutional networks take any size."""
    return {"img_size": img_size} if name.startswith("vit") else {}


def load_lesion_model(path, device: str | None = None):
    import timm
    from torchvision import transforms

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    backbone = timm.create_model(
        ckpt["backbone"], pretrained=False, num_classes=0, **backbone_size(ckpt["backbone"], ckpt["img_size"])
    )
    model = ToothLesionModel(backbone, ckpt["targets"], ckpt["multiclass_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device or best_device())
    transform = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, transform, ckpt


CROP_SIDE = 256


def tooth_crop(image: Image.Image, xyxy) -> Image.Image:
    """One tooth close-up, prepared exactly as the training crops were (longest side 256)."""
    crop = crop_with_margin(image, xyxy).convert("RGB")
    if max(crop.size) != CROP_SIDE:
        scale = CROP_SIDE / max(crop.size)
        crop = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return crop


def tooth_type_onehot(fdis: Sequence[int]) -> torch.Tensor:
    types = torch.zeros(len(fdis), len(TOOTH_TYPE_ORDER))
    for row, fdi in enumerate(fdis):
        position = fdi % 10
        types[row, 0 if position <= 3 else 1 if position <= 5 else 2] = 1
    return types


def lesion_scores(model, ckpt, images: torch.Tensor, types: torch.Tensor, batch_size: int = 64):
    """Model scores for prepared crops; averages a mirrored copy when the model was validated that way."""
    device = next(model.parameters()).device
    flip = bool(ckpt.get("flip_average"))
    binary_parts, multi_parts = [], []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size].to(device)
            t = types[start:start + batch_size].to(device)
            binary, multi = model(x, t)
            probs = {name: torch.sigmoid(logit.float()) for name, logit in binary.items()}
            multi_probs = torch.softmax(multi.float(), dim=1) if multi is not None else None
            if flip:
                binary2, multi2 = model(torch.flip(x, dims=[3]), t)
                probs = {
                    name: (probs[name] + torch.sigmoid(binary2[name].float())) / 2 for name in probs
                }
                if multi_probs is not None:
                    multi_probs = (multi_probs + torch.softmax(multi2.float(), dim=1)) / 2
            binary_parts.append({name: value.cpu() for name, value in probs.items()})
            multi_parts.append(multi_probs.cpu() if multi_probs is not None else None)
    binary = {name: torch.cat([part[name] for part in binary_parts]) for name in binary_parts[0]}
    multi = torch.cat(multi_parts) if multi_parts[0] is not None else None
    return binary, multi


def lesion_probabilities(model, transform, ckpt, image, detections):
    """Return one dict per detection: binary target probabilities and remaining-structure probs."""
    if not detections:
        return []
    crops = torch.stack([transform(tooth_crop(image, tooth.xyxy)) for tooth in detections])
    types = tooth_type_onehot([tooth.fdi for tooth in detections])
    binary, multi = lesion_scores(model, ckpt, crops, types)
    results = []
    for row in range(len(detections)):
        item = {name: float(value[row]) for name, value in binary.items()}
        if multi is not None:
            item["remaining"] = dict(zip(ckpt["multiclass_classes"], multi[row].tolist()))
        results.append(item)
    return results


def ensemble_probabilities(members, image, detections):
    """Average the scores of several lesion models for the same teeth.

    members: [(model, transform, ckpt), ...]; the first is the main model and alone supplies the
    remaining-structure grade (the others were not trained on graded teeth).
    """
    results = [lesion_probabilities(model, transform, ckpt, image, detections)
               for model, transform, ckpt in members]
    merged = []
    for row in zip(*results):
        item = dict(row[0])
        for name in LESION_KEYS:
            values = [other[name] for other in row if name in other]
            item[name] = sum(values) / len(values)
        merged.append(item)
    return merged


LESION_KEYS = ("caries", "cavity", "crack", "filling", "crown", "crack_visual")
REMAINING_KEYS = ("High", "Medium", "Low", "Very low")


def lesion_field_features(teeth, candidate_fdis, tooth_type):
    """Photo-level features for the finding stackers.

    teeth: list of dicts {fdi, <lesion probs>, remaining: {...}} for every detected tooth.
    candidate_fdis: FDI numbers of the tooth (or teeth) being assessed.
    """
    def vec(p):
        return [p[k] for k in LESION_KEYS] + [p["remaining"][r] for r in REMAINING_KEYS]

    size = len(LESION_KEYS) + len(REMAINING_KEYS)
    if not teeth:
        return np.zeros(4 * size + 5)
    candidates = set(candidate_fdis) or {t["fdi"] for t in teeth}
    chosen = np.array([vec(t) for t in teeth if t["fdi"] in candidates] or [vec(t) for t in teeth])
    adjacent = [t for t in teeth if t["fdi"] not in candidates
                and any(abs(t["fdi"] - f) == 1 for f in candidates)]
    others = [t for t in teeth if t["fdi"] not in candidates]
    adj = np.array([vec(t) for t in adjacent]) if adjacent else np.zeros((1, size))
    oth = np.array([vec(t) for t in others]) if others else np.zeros((1, size))
    types = [tooth_type == x for x in ("Anterior", "Premolar", "Molar", "Multiple")]
    return np.concatenate([chosen.max(0), chosen.mean(0), adj.max(0), oth.max(0), types, [bool(adjacent)]])


def tooth_features(tooth) -> np.ndarray:
    """One tooth's own lesion scores, remaining-structure scores and tooth type."""
    position = tooth["fdi"] % 10
    kind = 0 if position <= 3 else 1 if position <= 5 else 2
    return np.array(
        [tooth[key] for key in LESION_KEYS]
        + [tooth["remaining"][key] for key in REMAINING_KEYS]
        + [kind == index for index in range(3)],
        dtype=float,
    )


def finding_margin(tooth, cutoffs, keys=("caries", "cavity", "filling", "crown")) -> float:
    """How clearly a tooth is affected, comparable across findings with different cut-offs:
    0 to 1 above a cut-off (share of the room above it), below 0 when nothing is flagged."""
    best = -1.0
    for key in keys:
        score, cutoff = tooth[key], cutoffs[key]
        margin = (score - cutoff) / max(1e-6, 1 - cutoff) if score >= cutoff else score / max(1e-6, cutoff) - 1
        best = max(best, margin)
    return best


def tooth_status(tooth, cutoffs) -> str:
    """Status of a visible tooth from its own scores; it stays Sound unless the evidence is clear.

    A tooth can carry a filling and decay at once. It is then named after the clearer of the two
    (the score further above its own cut-off), so decay beside a filling is not hidden as "Restored".
    """
    if tooth["crown"] >= cutoffs["crown"]:
        return "Crowned"

    def clear(key):   # how far above its cut-off, as a share of the room above it; negative = not flagged
        return (tooth[key] - cutoffs[key]) / max(1e-6, 1 - cutoffs[key])

    filling, decay = clear("filling"), max(clear("caries"), clear("cavity"))
    if filling >= 0 and filling >= decay:
        return "Restored"
    if decay >= 0:
        return "Carious"
    return "Sound"


def tooth_findings(tooth, stackers, cutoffs, crack_cutoff, grade_from_model: bool = False,
                   root_remnant_cutoff: float = 0.5) -> dict[str, str]:
    """All photo findings for one visible tooth, read from that tooth alone.

    grade_from_model=True (models retrained with graded teeth): remaining structure comes from the
    lesion model's own grade, so "Very low" can be set, and a decayed tooth graded "Very low" with a
    clear cavity is called a root remnant. Otherwise the older small model on the scores is used.
    """
    quadrant, position = divmod(tooth["fdi"], 10)
    tooth_type = "Anterior" if position <= 3 else "Premolar" if position <= 5 else "Molar"
    status = tooth_status(tooth, cutoffs)
    features = tooth_features(tooth).reshape(1, -1)
    sound = status == "Sound"
    if sound:
        remaining = "High"
    elif grade_from_model:
        grades = tooth["remaining"]
        remaining = max(grades, key=grades.get)
        if status == "Crowned":
            remaining = "Low"   # a crown is placed on a tooth that has lost most of its own structure
        elif (status == "Carious" and remaining == "Very low" and grades["Very low"] >= root_remnant_cutoff
              and tooth["cavity"] >= cutoffs["cavity"]):
            status = "Root remnant"
        elif remaining == "High" and status == "Carious" and tooth["cavity"] >= cutoffs["cavity"]:
            remaining = "Medium"   # an open cavity always costs some structure
    else:
        remaining = str(stackers["Remaining_Structure"].predict(features)[0])
    return {
        "Arch": "Maxillary" if quadrant in (1, 2) else "Mandibular",
        "Tooth_Type": tooth_type,
        "Tooth_Status": status,
        "Remaining_Structure": remaining,
        "Cusp_Involvement": (
            "No" if sound or tooth_type == "Anterior"
            else "Yes" if status == "Root remnant"
            else str(stackers["Cusp_Involvement"].predict(features)[0])
        ),
        "Crack_Lines": "Present" if tooth["crack"] >= crack_cutoff else "None",
        # A visible tooth is not a gap: span and abutment teeth apply only to a missing tooth.
        "Missing_Span": "None",
        "Adjacent_Teeth": "NA",
        "Esthetic_Concern": "Yes" if position <= 3 and not sound else "No",
    }


def finding_confidence(tooth, cutoffs, crack_cutoff) -> dict[str, str]:
    """How firmly each automatic finding stands: High, Moderate or Low.

    This is the distance of the deciding score from its cut-off, not a measured probability:
    a score close to the cut-off could have fallen either way, so it is marked Low.
    """
    def level(score, cutoff):
        if score >= cutoff:   # flagged: how far above the cut-off, as a share of the room above it
            share = (score - cutoff) / max(1e-6, 1 - cutoff)
            return "High" if share >= 0.5 else "Moderate" if share >= 0.15 else "Low"
        share = score / max(1e-6, cutoff)   # not flagged: how far below
        return "High" if share <= 0.4 else "Moderate" if share <= 0.75 else "Low"

    order = {"Low": 0, "Moderate": 1, "High": 2}
    status = tooth_status(tooth, cutoffs)
    keys = ("caries", "cavity", "filling", "crown")
    if status == "Sound":   # every finding must be clearly absent
        status_level = min((level(tooth[k], cutoffs[k]) for k in keys), key=order.get)
    else:
        deciding = "crown" if status == "Crowned" else "filling" if status == "Restored" else max(
            ("caries", "cavity"), key=lambda k: tooth[k] / cutoffs[k])
        status_level = level(tooth[deciding], cutoffs[deciding])
    grades = sorted(tooth["remaining"].values(), reverse=True)
    grade_level = "High" if grades[0] >= 0.8 else "Moderate" if grades[0] - grades[1] >= 0.2 else "Low"
    return {
        "Arch": "High", "Tooth_Type": "High", "Missing_Span": "High", "Adjacent_Teeth": "High",
        "Tooth_Status": status_level,
        "Remaining_Structure": "High" if status == "Sound" and status_level == "High" else min(status_level, grade_level, key=order.get),
        "Cusp_Involvement": status_level if status == "Sound" else "Moderate" if status_level != "Low" else "Low",
        "Crack_Lines": level(tooth["crack"], crack_cutoff),
        "Esthetic_Concern": status_level,
    }
