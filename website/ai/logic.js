"use strict";
/* The decisions of Oral Insight in JavaScript: tooth numbers, missing teeth, findings, treatment and report.
   A line-by-line translation of tooth_pipeline.py, treatment_rules.py and web/engine.py; the numbers come from
   rules.json, which build_site.py writes from the same model files. tests/test_browser_logic.py runs both
   versions on thousands of cases and compares every value, so change the two together. */
(function (root) {

/* ---------------------------------------------------------------- Python habits */
function argBest(items, key, better) {            // like max()/min() with a key: the first of equals wins
  let best = null, value = null;
  for (const item of items) {
    const current = key(item);
    if (best === null || better(current, value)) { best = item; value = current; }
  }
  return best;
}
const maxBy = (items, key) => argBest(items, key, (a, b) => a > b);
const minBy = (items, key) => argBest(items, key, (a, b) => a < b);
const range = (from, to) => Array.from({ length: Math.max(0, to - from) }, (_, i) => from + i);
function pyRound(value) {                          // halves go to the even number
  const floor = Math.floor(value), rest = value - floor;
  return rest > 0.5 || (rest === 0.5 && floor % 2 !== 0) ? floor + 1 : floor;
}
const words = (field) => field.replaceAll("_", " ");
const quadrantOf = (fdi) => Math.floor(fdi / 10);

/* ---------------------------------------------------------------- teeth along a row */
const FDI = [1, 2, 3, 4].flatMap((quadrant) => range(1, 9).map((tooth) => quadrant * 10 + tooth));
const isUpper = (fdi) => fdi < 30;
const rightTooth = (fdi) => [1, 4].includes(quadrantOf(fdi));
const archSlot = (fdi) => ([1, 4].includes(quadrantOf(fdi)) ? 8 - (fdi % 10) : 7 + (fdi % 10));
const slotFdi = (slot, upper) => (slot < 8 ? (upper ? 1 : 4) * 10 + 8 - slot : (upper ? 2 : 3) * 10 + slot - 7);
const swapSide = (fdi) => ({ 1: 2, 2: 1, 3: 4, 4: 3 })[quadrantOf(fdi)] * 10 + (fdi % 10);
const centre = ([x1, y1, x2, y2]) => [(x1 + x2) / 2, (y1 + y2) / 2];
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function iou(a, b) {
  const width = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), height = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (width <= 0 || height <= 0) return 0;
  const inter = width * height;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

/* A box is {fdi, box: [x1, y1, x2, y2], score}. */
function rowPath(teeth) {
  const left = [...teeth];
  const path = [maxBy(left, (t) => t.score)];
  left.splice(left.indexOf(path[0]), 1);
  while (left.length) {
    const ends = [centre(path[0].box), centre(path[path.length - 1].box)];
    const nearest = minBy(left, (t) => Math.min(distance(ends[0], centre(t.box)), distance(ends[1], centre(t.box))));
    left.splice(left.indexOf(nearest), 1);
    const point = centre(nearest.box);
    if (path.length > 1 && distance(ends[0], point) < distance(ends[1], point)) path.unshift(nearest);
    else path.push(nearest);
  }
  const slots = path.map((t) => archSlot(t.fdi));
  let rising = 0, falling = 0;
  for (let i = 1; i < slots.length; i++) { rising += slots[i] > slots[i - 1]; falling += slots[i] < slots[i - 1]; }
  return rising >= falling ? path : path.reverse();
}

function orderRows(boxes) {
  const result = [];
  for (const upper of [true, false]) {
    const teeth = boxes.filter((t) => isUpper(t.fdi) === upper);
    if (teeth.length < 3 || teeth.length > 16) { result.push(...teeth); continue; }
    const path = rowPath(teeth), n = path.length, slots = path.map((t) => archSlot(t.fdi));
    if (slots.every((slot, i) => !i || slot > slots[i - 1])) { result.push(...teeth); continue; }
    const best = path.map(() => Array(16).fill(Infinity)), back = path.map(() => Array(16).fill(-1));
    for (let s = 0; s < 16; s++) best[0][s] = path[0].score * Math.abs(s - slots[0]);
    for (let i = 1; i < n; i++) {
      for (let s = i; s < 16; s++) {
        const p = minBy(range(i - 1, s), (k) => best[i - 1][k]);
        if (best[i - 1][p] < Infinity) {
          best[i][s] = best[i - 1][p] + path[i].score * Math.abs(s - slots[i]);
          back[i][s] = p;
        }
      }
    }
    let s = minBy(range(0, 16), (k) => best[n - 1][k]);
    const chosen = Array(n);
    for (let i = n - 1; i >= 0; i--) { chosen[i] = s; s = back[i][s]; }
    path.forEach((t, i) => result.push({ ...t, fdi: slotFdi(chosen[i], upper) }));
  }
  return result;
}

function settleSides(boxes) {
  const x = (t) => (t.box[0] + t.box[2]) / 2;
  let best = null;
  for (const rightFirst of [true, false]) {
    let cost = 0;
    const splits = {};
    for (const upper of [true, false]) {
      const arch = boxes.filter((t) => isUpper(t.fdi) === upper).sort((a, b) => x(a) - x(b));
      let wrongest = null;
      for (let k = 0; k <= arch.length; k++) {
        if (k > 0 && k < arch.length && Math.max(arch[k - 1].fdi % 10, arch[k].fdi % 10) > 3) continue;
        let wrong = 0;
        arch.forEach((t, i) => { if (rightTooth(t.fdi) !== ((i < k) === rightFirst)) wrong += t.score; });
        if (wrongest === null || wrong < wrongest[0]) wrongest = [wrong, k];
      }
      const [wrong, k] = wrongest;
      cost += wrong;
      splits[upper] = k === 0 ? -Infinity : k === arch.length ? Infinity : (x(arch[k - 1]) + x(arch[k])) / 2;
    }
    if (best === null || cost < best.cost - 1e-9) best = { cost, rightFirst, splits };
  }
  const { cost, rightFirst, splits } = best;
  return (t) => {
    const split = splits[isUpper(t.fdi)];
    if (cost <= 0 && !Number.isFinite(split)) return t;
    const shouldBeRight = (x(t) < split) === rightFirst;
    return rightTooth(t.fdi) === shouldBeRight ? t : { ...t, fdi: swapSide(t.fdi) };
  };
}

const otherJaw = (fdi) => ({ 1: 4, 2: 3, 3: 2, 4: 1 })[quadrantOf(fdi)] * 10 + (fdi % 10);

/** In a photo of one jaw, a single tooth with a number of the other: 26 between 35 and 37 is 36 (stray_jaw in tooth_pipeline.py). */
function strayJaw(boxes) {
  const byFdi = new Map(boxes.map((t) => [t.fdi, t]));
  for (const t of boxes) {
    if (boxes.filter((other) => isUpper(other.fdi) === isUpper(t.fdi)).length > 1) continue;
    const number = otherJaw(t.fdi), slot = archSlot(number), upper = isUpper(number);
    if (byFdi.has(number) || slot <= 0 || slot >= 15) continue;
    const [a, b] = [slot - 1, slot + 1].map((s) => byFdi.get(slotFdi(s, upper)));
    if (!a || !b) continue;
    const [ax, ay] = centre(a.box), [bx, by] = centre(b.box), [x, y] = centre(t.box);
    if ((x - ax) * (x - bx) + (y - ay) * (y - by) < 0) {
      byFdi.delete(t.fdi);
      byFdi.set(number, { ...t, fdi: number });
    }
  }
  return [...byFdi.values()];
}

/** An 8 without its 7 is the 7, unless the space in front of it is large (last_molars in tooth_pipeline.py). */
const EIGHT_SPACE = { 6: 0.5, 5: 1.5, 4: 2.5, 3: 1.5 };
function lastMolars(boxes) {
  const byFdi = new Map(boxes.map((t) => [t.fdi, t])), size = ([x1, y1, x2, y2]) => Math.sqrt((x2 - x1) * (y2 - y1));
  for (const quadrant of [10, 20, 30, 40]) {
    const before = [6, 5, 4, 3, 2, 1].map((n) => quadrant + n).find((n) => byFdi.has(n));
    if (!byFdi.has(quadrant + 8) || byFdi.has(quadrant + 7) || before === undefined) continue;
    const molar = byFdi.get(quadrant + 8), other = byFdi.get(before);
    const space = distance(centre(molar.box), centre(other.box)) - (size(molar.box) + size(other.box)) / 2;
    if (space < (EIGHT_SPACE[before % 10] ?? 0) * size(molar.box)) {
      byFdi.delete(quadrant + 8);
      byFdi.set(quadrant + 7, { ...molar, fdi: quadrant + 7 });
    }
  }
  return [...byFdi.values()];
}

function cleanDetections(boxes, confidence = 0.4, weakConfidence = 0.2) {
  let ordered = boxes.filter((t) => t.box[2] > t.box[0] && t.box[3] > t.box[1]).sort((a, b) => b.score - a.score);
  let kept = [];
  for (const t of ordered) {
    if (t.score >= confidence && !kept.some((other) => iou(t.box, other.box) > 0.7)) kept.push(t);
  }
  if (kept.length) {
    const settled = settleSides(kept);
    kept = kept.map(settled);
    ordered = ordered.map(settled);
  }
  const byFdi = new Map(), repeated = [];
  for (const t of kept) { if (byFdi.has(t.fdi)) repeated.push(t); else byFdi.set(t.fdi, t); }

  for (const t of repeated) {
    const { fdi } = t, upper = isUpper(fdi), slot = archSlot(fdi), first = byFdi.get(fdi);
    const taken = (s) => byFdi.has(slotFdi(s, upper));
    const free = [slot - 1, slot + 1].filter((other) => other >= 0 && other < 16 && !taken(other));
    const sameArch = [...byFdi].filter(([number]) => isUpper(number) === upper && number !== fdi)
      .map(([number, box]) => [archSlot(number), centre(box.box)]);
    if (!sameArch.length) continue;
    const [guideSlot, guide] = minBy(sameArch, (item) => Math.abs(item[0] - slot));
    const here = centre(first.box), there = centre(t.box);
    const toward = (there[0] - here[0]) * (guide[0] - here[0]) + (there[1] - here[1]) * (guide[1] - here[1]) > 0;
    const step = (guideSlot > slot ? 1 : -1) * (toward ? 1 : -1);
    if (!free.length) {
      for (const far of [2, 3]) {
        const target = slot + far * step;
        if (target < 0 || target >= 16) break;
        if (taken(target)) continue;
        const passed = byFdi.get(slotFdi(target - step, upper));
        if (passed && distance(there, centre(passed.box)) < distance(there, here)) {
          byFdi.set(slotFdi(target, upper), { ...t, fdi: slotFdi(target, upper) });
        }
        break;
      }
      continue;
    }
    if (free.includes(slot + step)) byFdi.set(slotFdi(slot + step, upper), { ...t, fdi: slotFdi(slot + step, upper) });
    else if (free.includes(slot - step)) {
      byFdi.set(slotFdi(slot - step, upper), { ...first, fdi: slotFdi(slot - step, upper) });
      byFdi.set(fdi, t);
    }
  }

  for (const t of ordered) {
    const { fdi } = t;
    if (!(weakConfidence <= t.score && t.score < confidence) || byFdi.has(fdi)) continue;
    const upper = isUpper(fdi), slot = archSlot(fdi);
    let besideFound = [slot - 1, slot + 1].some((other) => other >= 0 && other < 16 && byFdi.has(slotFdi(other, upper)));
    if (!besideFound) {
      const quadrant = [...byFdi].filter(([n]) => quadrantOf(n) === quadrantOf(fdi)).sort((a, b) => a[0] - b[0]);
      if (quadrant.length >= 2 && quadrant.every(([n]) => n % 10 < fdi % 10)) {
        const front = centre(quadrant[0][1].box), last = centre(quadrant[quadrant.length - 1][1].box);
        besideFound = distance(front, centre(t.box)) > distance(front, last);
      }
    }
    if (besideFound && ![...byFdi.values()].some((other) => iou(t.box, other.box) > 0.3)) byFdi.set(fdi, t);
  }
  return lastMolars(strayJaw(orderRows([...byFdi.values()]))).sort((a, b) => a.fdi - b.fdi);
}

/** Boxes of several looks at one photo; the surer one stays (join_looks in tooth_pipeline.py). */
function joinLooks(...looks) {
  const kept = [];
  for (const t of looks.flat().sort((a, b) => b.score - a.score)) {
    if (!kept.some((other) => other.fdi === t.fdi && iou(t.box, other.box) > 0.5)) kept.push(t);
  }
  return kept;
}

/** Does a photo of one jaw carry numbers of both? (jaws_mixed in tooth_pipeline.py) */
function jawsMixed(boxes, confidence = 0.4) {
  const teeth = [];
  for (const t of [...boxes].sort((a, b) => b.score - a.score)) {
    if (t.score >= confidence && !teeth.some((other) => iou(t.box, other.box) > 0.7)) teeth.push(t);
  }
  const upper = teeth.filter((t) => isUpper(t.fdi)).map((t) => t.box), lower = teeth.filter((t) => !isUpper(t.fdi)).map((t) => t.box);
  if (teeth.length < 4 || !upper.length || !lower.length) return false;
  let above = 0;
  for (const u of upper) {
    for (const l of lower) {
      above += Math.min(u[2], l[2]) - Math.max(u[0], l[0]) > 0.3 * Math.min(u[2] - u[0], l[2] - l[0]) && u[1] + u[3] < l[1] + l[3];
    }
  }
  return above < 0.5 * Math.min(upper.length, lower.length);
}

/** All boxes with numbers of the jaw that the detector speaks for more (one_jaw in tooth_pipeline.py). */
function oneJaw(boxes) {
  const upper = boxes.reduce((sum, t) => sum + (isUpper(t.fdi) ? t.score : -t.score), 0) >= 0;
  return joinLooks(boxes.map((t) => (isUpper(t.fdi) === upper ? t : { ...t, fdi: otherJaw(t.fdi) })));
}

/** The part of the photo that holds these boxes, with some margin. */
function around(teeth, width, height) {
  const x1 = Math.min(...teeth.map((b) => b[0])), y1 = Math.min(...teeth.map((b) => b[1]));
  const x2 = Math.max(...teeth.map((b) => b[2])), y2 = Math.max(...teeth.map((b) => b[3]));
  const moreX = 0.2 * (x2 - x1) + 10, moreY = 0.2 * (y2 - y1) + 10;
  return [Math.max(0, Math.trunc(x1 - moreX)), Math.max(0, Math.trunc(y1 - moreY)),
    Math.min(width, Math.trunc(x2 + moreX)), Math.min(height, Math.trunc(y2 + moreY))];
}

/** How clearly the detector speaks for the numbers of a photo (evidence in tooth_pipeline.py). */
const evidence = (teeth) => teeth.reduce((sum, t) => sum + Math.max(0, t.support), 0);

/** Teeth much larger or smaller than in ordinary photos: "smaller", the part to enlarge, or null (second_look in tooth_pipeline.py). */
function secondLook(boxes, width, height, limits, weak = 0.2) {
  const teeth = boxes.filter((b) => b.score >= weak).map((b) => b.box), longer = Math.max(width, height);
  if (!teeth.length) return "smaller";
  const widths = teeth.map((b) => b[2] - b[0]).sort((a, b) => a - b), middle = widths.length >> 1;
  if ((widths.length % 2 ? widths[middle] : (widths[middle - 1] + widths[middle]) / 2) > limits.large_tooth * longer) return "smaller";
  const part = around(teeth, width, height);
  return Math.max(part[2] - part[0], part[3] - part[1]) < limits.small_mouth * longer ? part : null;
}

/** How clearly the detector speaks for this number at this place (number_support in tooth_pipeline.py). */
function numberSupport(tooth, boxes) {
  let own = 0, other = 0;
  for (const b of boxes) {
    if (iou(tooth.box, b.box) <= 0.5) continue;
    if (b.fdi === tooth.fdi) own = Math.max(own, b.score); else other = Math.max(other, b.score);
  }
  return own - other;
}

/* ---------------------------------------------------------------- left and right of the whole photo (side_view.py) */
function viewOf(teeth) {
  if (teeth.length < 4) return "plain";
  const upper = teeth.filter((t) => isUpper(t.fdi)).length;
  if (upper > 1 && upper < teeth.length - 1) {
    const right = teeth.filter((t) => rightTooth(t.fdi)), left = teeth.filter((t) => !rightTooth(t.fdi));
    const [larger, smaller] = right.length >= left.length ? [right, left] : [left, right];
    const back = (side) => side.some((t) => t.fdi % 10 >= 5) || new Set(side.filter((t) => t.fdi % 10 === 4).map((t) => t.fdi)).size > 1;
    return back(larger) && !back(smaller) && larger.length >= 0.55 * teeth.length ? "side" : "plain";
  }
  const heights = (those) => those.map((t) => (t.box[1] + t.box[3]) / 2), mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const front = heights(teeth.filter((t) => t.fdi % 10 <= 2)), rear = heights(teeth.filter((t) => t.fdi % 10 >= 5));
  if (!front.length || !rear.length) return "plain";
  return (mean(front) < mean(rear)) === (2 * upper > teeth.length) ? "plain" : "upside down";
}

/** features: the detector's description of the photo; side: { weights, bias, swap, sure } from rules.json, or null. */
function settleSidesOfPhoto(teeth, features, side) {
  const view = side ? viewOf(teeth) : "plain";
  if (view !== "side") return { teeth, uncertain: view === "upside down" };
  const reversed = 1 / (1 + Math.exp(-side.weights.reduce((sum, value, i) => sum + value * features[i], side.bias)));
  return { uncertain: reversed > 1 - side.sure, teeth: reversed < side.swap ? teeth : teeth.map((t) => ({ ...t, fdi: swapSide(t.fdi) })).sort((a, b) => a.fdi - b.fdi) };
}

/* ---------------------------------------------------------------- missing teeth */
function findGaps(teeth, faint = [], minSpace = 1.5) {
  const gaps = [];
  for (const upper of [true, false]) {
    const arch = teeth.filter((t) => isUpper(t.fdi) === upper).sort((a, b) => archSlot(a.fdi) - archSlot(b.fdi));
    for (let i = 1; i < arch.length; i++) {
      const before = arch[i - 1], after = arch[i];
      const first = archSlot(before.fdi), missing = archSlot(after.fdi) - first - 1;
      if (missing < 1) continue;
      const [ax, ay] = centre(before.box), [bx, by] = centre(after.box);
      const side = ([x1, y1, x2, y2]) => Math.sqrt((x2 - x1) * (y2 - y1));
      const size = (side(before.box) + side(after.box)) / 2;
      const length = Math.hypot(bx - ax, by - ay);
      if (length < minSpace * size) continue;
      const seen = faint.filter((box) => Math.max(iou(box, before.box), iou(box, after.box)) < 0.5).map((box) => ({ fdi: 0, box }));
      let occupied = false;
      for (const other of [...teeth, ...seen]) {
        if (other === before || other === after) continue;
        if (other.fdi && isUpper(other.fdi) !== upper) {
          const mx = (ax + bx) / 2, my = (ay + by) / 2, [x1, y1, x2, y2] = other.box;
          if (!(x1 <= mx && mx <= x2 && y1 <= my && my <= y2)) continue;
          occupied = true;
          break;
        }
        const [ox, oy] = centre(other.box);
        const along = ((ox - ax) * (bx - ax) + (oy - ay) * (by - ay)) / (length * length);
        const across = Math.abs((ox - ax) * (by - ay) - (oy - ay) * (bx - ax)) / length;
        if (along > 0.15 && along < 0.85 && across < 0.6 * size) { occupied = true; break; }
      }
      if (occupied) continue;
      for (let step = 1; step <= missing; step++) {
        const share = step / (missing + 1), cx = ax + (bx - ax) * share, cy = ay + (by - ay) * share, half = size * 0.4;
        gaps.push({ fdi: slotFdi(first + step, upper), box: [cx - half, cy - half, cx + half, cy + half],
          span: missing, neighbours: [before.fdi, after.fdi] });
      }
    }
  }
  return gaps;
}

const toothType = (position) => (position <= 3 ? "Anterior" : position <= 5 ? "Premolar" : "Molar");

function gapFindings(gap, statusByFdi) {
  const position = gap.fdi % 10;
  const restored = gap.neighbours.some((fdi) => ["Restored", "Crowned"].includes(statusByFdi[fdi]));
  return {
    Arch: isUpper(gap.fdi) ? "Maxillary" : "Mandibular", Tooth_Type: toothType(position), Tooth_Status: "Missing",
    Remaining_Structure: "NA", Cusp_Involvement: "NA", Crack_Lines: "NA",
    Missing_Span: gap.span === 1 ? "Bounded-single" : "Bounded-multiple",
    Adjacent_Teeth: restored ? "Restored" : "Intact", Esthetic_Concern: position <= 3 ? "Yes" : "No",
  };
}

/* ---------------------------------------------------------------- findings of one tooth */
const STATUS_KEYS = ["caries", "cavity", "filling", "crown"];

/** A fitted scikit-learn pipeline (StandardScaler, LogisticRegression): class probabilities. */
function probabilities(model, values) {
  const x = values.map((value, i) => (value - model.mean[i]) / model.scale[i]);
  let scores = model.coef.map((row, k) => row.reduce((sum, weight, i) => sum + weight * x[i], model.intercept[k]));
  if (scores.length === 1) scores = [0, scores[0]];      // two classes are stored as one row
  const top = Math.max(...scores), raised = scores.map((s) => Math.exp(s - top)), total = raised.reduce((a, b) => a + b);
  return raised.map((value) => value / total);
}
function predict(model, values) {
  const p = probabilities(model, values);
  return model.classes[p.indexOf(Math.max(...p))];
}

function findingMargin(tooth, cutoffs) {
  let best = -1;
  for (const key of STATUS_KEYS) {
    const score = tooth[key], cutoff = cutoffs[key];
    best = Math.max(best, score >= cutoff ? (score - cutoff) / Math.max(1e-6, 1 - cutoff) : score / Math.max(1e-6, cutoff) - 1);
  }
  return best;
}

function toothStatus(tooth, cutoffs) {
  if (tooth.crown >= cutoffs.crown) return "Crowned";
  const clear = (key) => (tooth[key] - cutoffs[key]) / Math.max(1e-6, 1 - cutoffs[key]);
  const filling = clear("filling"), decay = Math.max(clear("caries"), clear("cavity"));
  if (filling >= 0 && filling >= decay) return "Restored";
  return decay >= 0 ? "Carious" : "Sound";
}

const GRADES = ["High", "Medium", "Low", "Very low"];

function toothFindings(tooth, rules) {
  const { cutoffs } = rules, position = tooth.fdi % 10, type = toothType(position);
  let status = toothStatus(tooth, cutoffs), remaining = "High";
  const sound = status === "Sound";
  if (!sound) {
    remaining = maxBy(GRADES, (grade) => tooth.remaining[grade]);
    if (status === "Crowned") remaining = "Low";
    else if (status === "Carious" && remaining === "Very low" && tooth.remaining["Very low"] >= 0.5 && tooth.cavity >= cutoffs.cavity) status = "Root remnant";
    else if (remaining === "High" && status === "Carious" && tooth.cavity >= cutoffs.cavity) remaining = "Medium";
  }
  const features = [...rules.lesion_keys.map((key) => tooth[key]), ...GRADES.map((grade) => tooth.remaining[grade]),
    ...["Anterior", "Premolar", "Molar"].map((name) => Number(type === name))];
  return {
    Arch: isUpper(tooth.fdi) ? "Maxillary" : "Mandibular", Tooth_Type: type, Tooth_Status: status, Remaining_Structure: remaining,
    Cusp_Involvement: sound || type === "Anterior" ? "No" : status === "Root remnant" ? "Yes" : predict(rules.cusp_model, features),
    Crack_Lines: tooth.crack >= rules.crack_cutoff ? "Present" : "None",
    Missing_Span: "None", Adjacent_Teeth: "NA", Esthetic_Concern: position <= 3 && !sound ? "Yes" : "No",
  };
}

const ORDER = { Low: 0, Moderate: 1, High: 2 };
const lowest = (levels) => minBy(levels, (level) => ORDER[level]);

function findingConfidence(tooth, rules) {
  const { cutoffs } = rules;
  const level = (score, cutoff) => {
    if (score >= cutoff) {
      const share = (score - cutoff) / Math.max(1e-6, 1 - cutoff);
      return share >= 0.5 ? "High" : share >= 0.15 ? "Moderate" : "Low";
    }
    const share = score / Math.max(1e-6, cutoff);
    return share <= 0.4 ? "High" : share <= 0.75 ? "Moderate" : "Low";
  };
  const status = toothStatus(tooth, cutoffs);
  let statusLevel;
  if (status === "Sound") statusLevel = lowest(STATUS_KEYS.map((key) => level(tooth[key], cutoffs[key])));
  else {
    const deciding = status === "Crowned" ? "crown" : status === "Restored" ? "filling"
      : maxBy(["caries", "cavity"], (key) => tooth[key] / cutoffs[key]);
    statusLevel = level(tooth[deciding], cutoffs[deciding]);
  }
  const grades = Object.values(tooth.remaining).sort((a, b) => b - a);
  const gradeLevel = grades[0] >= 0.8 ? "High" : grades[0] - grades[1] >= 0.2 ? "Moderate" : "Low";
  return {
    Arch: "High", Tooth_Type: "High", Missing_Span: "High", Adjacent_Teeth: "High", Tooth_Status: statusLevel,
    Remaining_Structure: status === "Sound" && statusLevel === "High" ? "High" : lowest([statusLevel, gradeLevel]),
    Cusp_Involvement: status === "Sound" ? statusLevel : statusLevel !== "Low" ? "Moderate" : "Low",
    Crack_Lines: level(tooth.crack, rules.crack_cutoff), Esthetic_Concern: statusLevel,
  };
}

/* ---------------------------------------------------------------- treatment */
function recommend(f) {
  const status = f.Tooth_Status, span = f.Missing_Span, structure = f.Remaining_Structure, type = f.Tooth_Type,
    pulp = f.Pulp_Status, depth = f.Caries_Depth;
  const posterior = ["Premolar", "Molar"].includes(type), rootFilled = ["Non-vital", "Endo-treated"].includes(pulp);
  if (status === "Missing" || span !== "None") {
    if (span === "Free-end") return ["Denture", ["Missing span: Free-end (no tooth behind the gap to carry a bridge)"]];
    if (f.Adjacent_Teeth === "Restored") return ["Dental bridge", [`Missing span: ${span}`, "Adjacent teeth: Restored (they gain from being crowned as bridge supports)"]];
    return ["Implant-supported crown", [`Missing span: ${span}`, `Adjacent teeth: ${f.Adjacent_Teeth} (kept untouched)`]];
  }
  if (status === "Root remnant" || ["Very low", "None"].includes(structure)) {
    return ["Post-and-core with crown", [`Tooth status: ${status}`, `Remaining structure: ${structure}`]];
  }
  if (rootFilled) {
    if (structure === "Low") {
      if (type === "Molar") return ["Endocrown", [`Pulp status: ${pulp}`, "Remaining structure: Low", "Tooth type: Molar (pulp chamber holds the restoration)"]];
      return ["Post-and-core with crown", [`Pulp status: ${pulp}`, "Remaining structure: Low", `Tooth type: ${type}`]];
    }
    if (posterior) return ["Onlay", [`Pulp status: ${pulp}`, "Back tooth: cusps need covering after root treatment"]];
    return ["Composite restoration", [`Pulp status: ${pulp}`, `Remaining structure: ${structure}`]];
  }
  if (structure === "Low" || status === "Crowned") return ["Crown", [`Tooth status: ${status}`, `Remaining structure: ${structure}`]];
  const sound = status === "Sound" && ["None", "NA"].includes(depth);
  if (f.Cusp_Involvement === "Yes" && !sound) return ["Onlay", ["Cusp involvement: Yes", `Remaining structure: ${structure}`]];
  if (f.Crack_Lines === "Present" && posterior) return ["Onlay", ["Crack lines: Present (cusp coverage holds a cracked back tooth together)"]];
  if (structure === "Medium" && posterior && !sound) return ["Inlay", ["Remaining structure: Medium", "Cusp involvement: No", `Tooth type: ${type}`]];
  if (posterior && ["Moderate", "Deep"].includes(depth) && f.Occlusal_Load === "High") {
    return ["Inlay", [`Caries depth: ${depth}`, "Occlusal load: High (a lab-made filling lasts longer under a heavy bite)", `Tooth type: ${type}`]];
  }
  if (type === "Anterior" && f.Esthetic_Concern === "Yes" && ["Sound", "Restored"].includes(status)) {
    return ["Veneer", ["Esthetic concern: Yes", `Tooth status: ${status}`, "Tooth type: Anterior"]];
  }
  if (status === "Carious" || ["Shallow", "Moderate", "Deep"].includes(depth)) {
    return ["Composite restoration", [`Tooth status: ${status}`, `Caries depth: ${depth}`, `Remaining structure: ${structure}`]];
  }
  return ["No treatment", [`Tooth status: ${status}`, `Caries depth: ${depth}`]];
}

function estimateExam(f) {
  const status = f.Tooth_Status, load = { Molar: "High", Premolar: "Moderate" }[f.Tooth_Type] ?? "Low";
  if (status === "Missing") return { Caries_Depth: "NA", Pulp_Status: "NA", Occlusal_Load: load };
  if (status === "Root remnant") return { Caries_Depth: "Deep", Pulp_Status: "Non-vital", Occlusal_Load: load };
  const depth = status === "Carious" ? { High: "Shallow", Medium: "Moderate" }[f.Remaining_Structure] ?? "Deep" : "None";
  return { Caries_Depth: depth, Pulp_Status: "Vital", Occlusal_Load: load };
}

function consistencyNotes(f) {
  const status = f.Tooth_Status, depth = f.Caries_Depth, pulp = f.Pulp_Status, structure = f.Remaining_Structure,
    span = f.Missing_Span, cusp = f.Cusp_Involvement, missing = status === "Missing", notes = [];
  const note = (when, text) => { if (when) notes.push(text); };
  note(status === "Sound" && ["Shallow", "Moderate", "Deep"].includes(depth), `Tooth status is Sound but caries depth is ${depth}.`);
  note(status === "Sound" && structure !== "High", `Tooth status is Sound but remaining structure is ${structure}.`);
  note(status === "Sound" && cusp === "Yes", "Tooth status is Sound but a cusp is marked as involved.");
  note(status === "Carious" && ["None", "NA"].includes(depth), "Tooth status is Carious but caries depth is None.");
  note(missing && span === "None", "Tooth status is Missing but no missing span is given.");
  note(!missing && span !== "None", `A missing span (${span}) is given for a tooth that is present.`);
  note(missing && ["Vital", "Non-vital", "Endo-treated"].includes(pulp), `Tooth status is Missing but pulp status is ${pulp}.`);
  note(!missing && pulp === "NA", "Pulp status is NA for a tooth that is present.");
  note(status === "Root remnant" && ["High", "Medium"].includes(structure), `Tooth status is Root remnant but remaining structure is ${structure}.`);
  note(f.Tooth_Type === "Anterior" && cusp === "Yes", "Cusp involvement is Yes on a front tooth, which has no cusps.");
  note(depth === "Deep" && pulp === "Vital" && structure === "High", "Deep caries with a vital pulp and high remaining structure: confirm the depth on the X-ray.");
  return notes;
}

const percent = (share) => `${pyRound(share * 100)}%`;

function planConfidence(plan, top, probability, levels, edited, notes, estimated) {
  const reasons = [];
  let score = 2;
  if (plan === top) reasons.push(`The statistical recommender independently chose the same plan (${percent(probability)}).`);
  else {
    score -= 1;
    reasons.push(`The statistical recommender would choose ${top} (${percent(probability)}); it was trained on computer-made labels, so the rules take precedence.`);
  }
  const weak = Object.entries(levels).filter(([name, level]) => level === "Low" && !edited.includes(name)).map(([name]) => words(name));
  if (weak.length) { score -= 1; reasons.push(`Automatic findings close to their cut-off: ${weak.join(", ")}.`); }
  else if (Object.keys(levels).length) reasons.push("Automatic findings were clear of their cut-offs or set by the dentist.");
  if (notes.length) { score -= 1; reasons.push("Some findings contradict each other (listed below)."); }
  if (estimated.length) {
    score = Math.min(score, 1) - (estimated.includes("Pulp_Status") ? 1 : 0);
    reasons.push(`Exam values filled in from the photo: ${estimated.map((name) => words(name).toLowerCase()).join(", ")}. Enter the exam results for a final plan.`);
  }
  return [score >= 2 ? "High" : score === 1 ? "Moderate" : "Low", reasons];
}

const materialOf = (rules, plan) => { const name = rules.material_map[plan] ?? ""; return name === "None" ? "" : name; };

function createPlan(rules, { inputs, edited = [], estimated = [], confidence = {} }) {
  const model = rules.recommender;
  const p = probabilities(model, rules.onehot_columns.map((column) => Number(rules.input_order.some((f) => `${f}_${inputs[f]}` === column))));
  const ranked = p.map((value, i) => [model.classes[i], value]).sort((a, b) => b[1] - a[1]);
  const [plan, reasons] = recommend(inputs);
  const notes = consistencyNotes(inputs);
  const [level, levelReasons] = planConfidence(plan, ranked[0][0], ranked[0][1], confidence, edited, notes,
    rules.manual.map(({ field }) => field).filter((field) => estimated.includes(field)));
  return {
    plan, probability: ranked.find(([name]) => name === plan)?.[1] ?? 0, material: materialOf(rules, plan),
    reasons: reasons.slice(0, 4),
    alternatives: ranked.filter(([name]) => name !== plan).slice(0, 2).map(([name, probability]) => ({ plan: name, probability })),
    confidence: level, confidence_reasons: levelReasons, notes,
  };
}

/* ---------------------------------------------------------------- the whole answer for one photo */
/** teeth: [{fdi, box, score}]; scores: one {caries, ..., remaining} per tooth, in the same order. */
function describeMouth(rules, teeth, faint, scores) {
  const read = teeth.map((t, i) => ({ fdi: t.fdi, ...scores[i] }));
  const findings = {}, confidence = {}, status = {};
  for (const tooth of read) {
    findings[tooth.fdi] = toothFindings(tooth, rules);
    confidence[tooth.fdi] = findingConfidence(tooth, rules);
    status[tooth.fdi] = findings[tooth.fdi].Tooth_Status;
  }
  const affected = (tooth) => (status[tooth.fdi] !== "Sound" ? 10 : 0) + findingMargin(tooth, rules.cutoffs);
  const gaps = findGaps(teeth, faint).filter((gap) => !(gap.fdi in findings))
    .map((gap) => ({ ...gap, findings: gapFindings(gap, status) }));
  const rows = [];
  let untouched = 0;
  for (const [fdi, found, isGap] of [...read.map((t) => [t.fdi, findings[t.fdi], false]), ...gaps.map((g) => [g.fdi, g.findings, true])]
    .sort((a, b) => a[0] - b[0])) {
    const [plan, reasons] = recommend({ ...found, ...estimateExam(found) });
    if (plan === "No treatment") { untouched += 1; continue; }
    let finding = isGap ? `Missing (${found.Missing_Span} span)` : found.Tooth_Status;
    if (!isGap && found.Tooth_Status !== "Sound") finding += `, ${found.Remaining_Structure.toLowerCase()} structure left`;
    if (!isGap && found.Crack_Lines === "Present") finding += ", crack";
    rows.push({ fdi, gap: isGap, finding, plan, material: materialOf(rules, plan), why: reasons.slice(0, 2).join("; "),
      check: !isGap && Object.values(confidence[fdi]).includes("Low") });
  }
  const count = (...names) => Object.values(status).filter((value) => names.includes(value)).length;
  return {
    teeth: teeth.map(({ support = 1, ...t }) => ({ ...t, number_uncertain: support < rules.number_sure, findings: findings[t.fdi], confidence: confidence[t.fdi] })),
    gaps: gaps.map((gap) => ({ ...gap, confidence: Object.fromEntries(Object.keys(gap.findings).map((field) => [field, "Moderate"])) })),
    default_fdi: maxBy(read, affected).fdi,
    suggestions: { rows, untouched, counts: { checked: teeth.length, sound: count("Sound"), decayed: count("Carious", "Root remnant"),
      filled: count("Restored"), crowned: count("Crowned"), missing: gaps.length } },
  };
}

const confidenceLevel = (probability) => (probability >= 0.85 ? "High" : probability >= 0.6 ? "Moderate" : "Low");

/* ---------------------------------------------------------------- report */
const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#x27;" })[c]);

/** The page of the report; template is the one in rules.json, taken from web/engine.py. */
function reportHtml(rules, { inputs, plan, fdi }, photoUrl, date = new Date()) {
  const listing = (items) => items.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  const day = `${String(date.getDate()).padStart(2, "0")} ${date.toLocaleString("en-GB", { month: "short" }).slice(0, 3)} ${date.getFullYear()}`;
  const values = {
    DATE: day,
    TOOTH: fdi != null ? `<p class="tooth">Tooth ${escapeHtml(fdi)} (FDI)</p>` : "",
    PLAN: escapeHtml(plan.plan), MATERIAL: escapeHtml(plan.material || "-"),
    WHY: plan.reasons.length ? `<h2>Based on</h2><ul>${listing(plan.reasons)}</ul>` : "",
    SURE: plan.confidence ? `<h2>Confidence: ${escapeHtml(plan.confidence)}</h2><ul>${listing(plan.confidence_reasons)}</ul>` : "",
    RECHECK: plan.notes.length ? `<h2>Please re-check</h2><ul>${listing(plan.notes)}</ul>` : "",
    ALTERNATIVES: plan.alternatives.map((item) => `<span class="alternative">${escapeHtml(item.plan)}</span>`).join(""),
    ROWS: rules.input_order.map((f) => `<tr><th>${escapeHtml(words(f))}</th><td>${escapeHtml(inputs[f])}</td></tr>`).join(""),
    PHOTO: photoUrl,
  };
  return rules.report_template.replace(/\{\{([A-Z]+)\}\}/g, (_, name) => values[name]);
}

const api = { FDI, iou, pyRound, cleanDetections, joinLooks, jawsMixed, oneJaw, around, evidence, secondLook, numberSupport, viewOf, settleSidesOfPhoto, findGaps, gapFindings, toothStatus, toothFindings, findingConfidence, findingMargin,
  recommend, estimateExam, consistencyNotes, createPlan, describeMouth, confidenceLevel, reportHtml, probabilities };
if (typeof module !== "undefined" && module.exports) module.exports = api;
else root.OralInsightLogic = api;
})(typeof self !== "undefined" ? self : this);
