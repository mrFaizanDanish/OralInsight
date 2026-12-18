"use strict";
/* Oral Insight page. The whole case lives here, in `state`; the AI only answers questions about it. The AI is
   either the server (web/server.py) or, in the website version, local.js in this same browser.
   Every tooth (and every gap) is one object that keeps its own findings, edits and clinical exam, so
   choosing another tooth only changes `state.tooth`, and swapping sides only changes the numbers. */

const MAX_PHOTO = 20 * 1024 * 1024;
const $ = (id) => document.getElementById(id);
const label = (field) => field.replaceAll("_", " ");
const COLOURS = { tooth: "#0F6B66", gap: "#7B8794", check: "#A86200", selected: "#FACC15", selectedText: "#1F2933" };

const emptyState = () => ({
  photo: null,     // the file as uploaded
  image: null,     // width and height of the full photo; boxes are in its pixels
  teeth: [],       // teeth and gaps, by number; empty when no teeth were found
  tooth: null,     // the one being assessed (the whole photo when no teeth were found)
  rows: null,      // whole-mouth suggestions: {tooth, finding, plan, ...}
  counts: null,
  untouched: 0,
  result: null,    // the last plan: {tooth, inputs, plan}
  sideUncertain: false,   // left and right could not be told from the photo, and the user has not settled it yet
  jawUncertain: false,    // the same for upper and lower
});
let state = emptyState();
let setup = null;         // options, groups and exam fields, sent by the server with each analysis
let running = null;       // AbortController of the photo being analysed

/* ---------------------------------------------------------------- small helpers */
function element(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(options)) {
    if (name === "class") node.className = value;
    else if (name === "text") node.textContent = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

function showMessage(text) {
  $("message-text").textContent = text;
  $("message").hidden = !text;
  if (text) $("message").scrollIntoView({ block: "nearest" });
}

function showBusy(text) {
  $("busy-text").textContent = text || "";
  $("busy").hidden = !text;
}

function toView(node) {
  const { top } = node.getBoundingClientRect();
  if (top < 0 || top > window.innerHeight * 0.75) node.scrollIntoView({ block: "start" });
}

/** Ask the AI; every failure becomes an Error with a message that can be shown. */
async function ask(path, body, signal) {
  if (window.OralInsightLocal) return window.OralInsightLocal.ask(path, body, signal, showBusy);
  const isForm = body instanceof FormData;
  let response;
  try {
    response = await fetch(path, {
      method: "POST", signal,
      headers: isForm ? {} : { "Content-Type": "application/json" },
      body: isForm ? body : JSON.stringify(body),
    });
  } catch (problem) {
    if (problem.name === "AbortError") throw problem;
    throw new Error("Oral Insight is not answering. Check that the server is still running, then try again.");
  }
  if (response.ok) return response;
  let message = "Something went wrong. Please try again.";
  try { message = (await response.json()).error || message; } catch { /* not JSON: keep the general message */ }
  throw new Error(message);
}

/* ---------------------------------------------------------------- photo in */
async function samePhoto(a, b) {
  if (!a || a.size !== b.size) return false;
  const [x, y] = (await Promise.all([a.arrayBuffer(), b.arrayBuffer()])).map((buffer) => new Uint8Array(buffer));
  return x.every((value, index) => value === y[index]);
}

async function openPhoto(file) {
  if (!file) return;
  showMessage("");
  if (file.size > MAX_PHOTO) return showMessage("This photo is larger than 20 MB. Please use a smaller copy.");
  running?.abort();
  const request = running = new AbortController();
  showBusy("Analysing the photo");
  try {
    if (await samePhoto(state.photo, file)) return showMessage("This photo is already open.");
    const form = new FormData();
    form.append("photo", file, file.name || "photo");
    const answer = await (await ask("api/analyse", form, request.signal)).json();
    const image = $("photo-image");
    image.src = answer.image.preview;
    await image.decode().catch(() => {});
    if (request.signal.aborted) return;
    startCase(file, answer);
  } catch (problem) {
    if (problem.name !== "AbortError" && !request.signal.aborted) showMessage(problem.message);
  } finally {
    if (running === request) { running = null; showBusy(""); }
  }
}

function newTooth(answer, fields, isGap) {
  const exam = Object.fromEntries(answer.manual.map(({ field }) => [field, null]));
  return {
    fdi: fields.fdi ?? null, isGap, box: fields.box ?? null,
    detected: fields.findings, confidence: fields.confidence,
    numberUncertain: Boolean(fields.number_uncertain),
    values: { ...fields.findings, ...exam },
    estimate: {},          // exam values filled in from the photo, to tell them from examined ones
  };
}

function startCase(file, answer) {
  setup = { options: answer.options, groups: answer.groups, manual: answer.manual };
  state = emptyState();
  state.photo = file;
  state.image = answer.image;
  state.teeth = [
    ...answer.teeth.map((tooth) => newTooth(answer, tooth, false)),
    ...answer.gaps.map((gap) => newTooth(answer, gap, true)),
  ].sort((a, b) => a.fdi - b.fdi);
  const byNumber = new Map(state.teeth.map((tooth) => [tooth.fdi, tooth]));
  state.tooth = byNumber.get(answer.default_fdi) ?? newTooth(answer, answer.whole, false);
  state.sideUncertain = Boolean(answer.side_uncertain);
  state.jawUncertain = Boolean(answer.jaw_uncertain);
  if (answer.suggestions) {
    state.rows = answer.suggestions.rows.map((row) => ({ ...row, tooth: byNumber.get(row.fdi) }));
    state.counts = answer.suggestions.counts;
    state.untouched = answer.suggestions.untouched;
  }
  render();
  window.scrollTo({ top: 0 });
}

function newCase() {
  running?.abort();
  running = null;
  state = emptyState();
  $("photo-image").removeAttribute("src");
  showBusy("");
  showMessage("");
  render();
  window.scrollTo({ top: 0 });
}

/* ---------------------------------------------------------------- what the dentist does */
function selectTooth(tooth, scroll = false) {
  if (tooth !== state.tooth) { state.tooth = tooth; render(); }
  if (scroll) toView($("photo-card"));
}

/** The same tooth on the other side of the mouth (11 <-> 21, 36 <-> 46). */
const swapSide = (fdi) => ({ 1: 2, 2: 1, 3: 4, 4: 3 })[Math.floor(fdi / 10)] * 10 + (fdi % 10);

function swapLeftRight() {
  for (const tooth of state.teeth) tooth.fdi = swapSide(tooth.fdi);
  state.teeth.sort((a, b) => a.fdi - b.fdi);
  state.sideUncertain = false;
  render();
}

/** The same tooth in the other jaw (11 <-> 41, 26 <-> 36). */
const otherJaw = (fdi) => ({ 1: 4, 2: 3, 3: 2, 4: 1 })[Math.floor(fdi / 10)] * 10 + (fdi % 10);

function swapUpperLower() {
  for (const tooth of state.teeth) {
    const untouched = tooth.values.Arch === tooth.detected.Arch;
    tooth.fdi = otherJaw(tooth.fdi);
    tooth.detected.Arch = tooth.fdi < 30 ? "Maxillary" : "Mandibular";
    if (untouched) tooth.values.Arch = tooth.detected.Arch;
  }
  state.teeth.sort((a, b) => a.fdi - b.fdi);
  state.jawUncertain = false;
  render();
}

const allFields = () => [...Object.values(setup.groups).flat(), ...setup.manual.map(({ field }) => field)];
const isEdited = (field) => field in state.tooth.detected && state.tooth.values[field] !== state.tooth.detected[field];
const isReady = () => allFields().every((field) => state.tooth.values[field] != null);

function isFresh() {
  const { result, tooth } = state;
  return Boolean(result) && result.tooth === tooth && allFields().every((field) => result.inputs[field] === tooth.values[field]);
}

async function estimateExam() {
  const tooth = state.tooth;
  const findings = Object.fromEntries(Object.keys(tooth.detected).map((field) => [field, tooth.values[field]]));
  showMessage("");
  try {
    const estimate = await (await ask("api/estimate", { findings })).json();
    Object.assign(tooth.values, estimate);
    tooth.estimate = estimate;
    render();
  } catch (problem) { showMessage(problem.message); }
}

async function createPlan() {
  const tooth = state.tooth;
  const current = state;      // a new photo replaces `state`; an answer that comes later belongs to the old one
  const inputs = { ...tooth.values };
  const button = $("create-plan");
  showMessage("");
  button.disabled = true;
  try {
    const plan = await (await ask("api/plan", {
      inputs,
      edited: Object.keys(tooth.detected).filter((field) => inputs[field] !== tooth.detected[field]),
      estimated: Object.keys(tooth.estimate).filter((field) => inputs[field] === tooth.estimate[field]),
      confidence: tooth.confidence,
    })).json();
    if (state !== current) return;
    state.result = { tooth, inputs, plan };
    render();
    if (isFresh()) toView($("plan-card"));
  } catch (problem) {
    showMessage(problem.message);
  } finally {
    if (state.tooth) button.disabled = !isReady();
  }
}

async function downloadReport() {
  if (!isFresh()) return;
  const { tooth, inputs, plan } = state.result;
  const place = ({ fdi, box }) => ({ fdi, box });
  const form = new FormData();
  form.append("photo", state.photo, state.photo.name || "photo");
  form.append("data", JSON.stringify({
    inputs, plan, fdi: tooth.fdi,
    teeth: state.teeth.filter((item) => !item.isGap).map(place),
    gaps: state.teeth.filter((item) => item.isGap).map(place),
  }));
  showMessage("");
  $("download").disabled = true;
  try {
    const url = URL.createObjectURL(await (await ask("api/report", form)).blob());
    const link = element("a", { href: url, download: "oral_insight_treatment_plan.html" });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  } catch (problem) {
    showMessage(problem.message);
  } finally {
    $("download").disabled = false;
  }
}

/* ---------------------------------------------------------------- drawing the photo */
const photoScale = () => $("photo-boxes").clientWidth / state.image.width;

function drawBoxes() {
  const canvas = $("photo-boxes");
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!state.image || !width) return;
  const density = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  const pen = canvas.getContext("2d");
  pen.scale(density, density);
  const scale = photoScale();
  const size = Math.min(15, Math.max(9, width * 0.02));
  const pad = size < 11 ? 2 : 3;
  pen.font = `700 ${size}px "Hanken Grotesk", "Segoe UI", Roboto, Arial, sans-serif`;
  pen.textBaseline = "middle";
  // the selected tooth last, so that nothing covers it; all frames before all numbers, so that every number stays readable
  const ordered = [...state.teeth].sort((a, b) => (a === state.tooth) - (b === state.tooth));
  const colour = (tooth) => (tooth === state.tooth ? COLOURS.selected : tooth.isGap ? COLOURS.gap : tooth.numberUncertain ? COLOURS.check : COLOURS.tooth);
  for (const tooth of ordered) {
    const [x1, y1, x2, y2] = tooth.box.map((value) => value * scale);
    pen.strokeStyle = colour(tooth);
    pen.lineWidth = tooth === state.tooth ? 3.5 : 2;
    pen.beginPath();
    pen.roundRect(x1, y1, x2 - x1, y2 - y1, 4);
    pen.stroke();
  }
  for (const tooth of ordered) {
    const [x1, y1, x2] = tooth.box.map((value) => value * scale);
    const text = tooth.isGap ? `${tooth.fdi}?` : String(tooth.fdi);
    const w = pen.measureText(text).width + 2 * pad, h = size + 2 * pad;
    const left = Math.min(Math.max(0, (x1 + x2) / 2 - w / 2), width - w), top = Math.max(0, y1 - h - 1);
    pen.fillStyle = colour(tooth);
    pen.beginPath();
    pen.roundRect(left, top, w, h, 3);
    pen.fill();
    pen.fillStyle = tooth === state.tooth ? COLOURS.selectedText : "#FFFFFF";
    pen.fillText(text, left + pad, top + h / 2 + 0.5);
  }
}

/** The tooth under the pointer; where boxes overlap, the one whose middle is nearest for its size. */
function toothAt(event) {
  const area = $("photo-boxes").getBoundingClientRect(), scale = photoScale();
  const x = (event.clientX - area.left) / scale, y = (event.clientY - area.top) / scale;
  const slack = 4 / scale;
  let best = null, nearest = Infinity;
  for (const tooth of state.teeth) {
    const [x1, y1, x2, y2] = tooth.box;
    if (x < x1 - slack || x > x2 + slack || y < y1 - slack || y > y2 + slack) continue;
    const distance = Math.hypot((x - (x1 + x2) / 2) / (x2 - x1 || 1), (y - (y1 + y2) / 2) / (y2 - y1 || 1));
    if (distance < nearest) [best, nearest] = [tooth, distance];
  }
  return best;
}

/* ---------------------------------------------------------------- page */
const toothName = (tooth) => `${tooth.isGap ? "Gap" : "Tooth"} ${tooth.fdi}`;

function renderPhoto() {
  const found = state.teeth.length > 0;
  $("photo").style.setProperty("--ratio", state.image.width / state.image.height);
  $("tooth-tools").hidden = !found;
  $("swap").hidden = !found;
  $("swap-jaw").hidden = !found || new Set(state.teeth.map((tooth) => tooth.fdi < 30)).size > 1;   // only for photos of one jaw
  $("no-teeth").hidden = found;
  $("photo-boxes").hidden = !found;
  $("findings-title").textContent = "Findings: whole photo";
  if (!found) return;
  $("photo-boxes").setAttribute("aria-label", `Numbered teeth. Selected: ${toothName(state.tooth)}. Use the buttons below to choose another.`);
  $("chips").replaceChildren(...state.teeth.map((tooth) => element("button", {
    type: "button", class: `chip${tooth.isGap ? " gap" : tooth.numberUncertain ? " uncertain" : ""}`, "aria-pressed": tooth === state.tooth,
    text: toothName(tooth), onclick: () => selectTooth(tooth),
  })));
  $("photo-caption").textContent = "Teeth are numbered using the FDI system."
    + (state.teeth.some((tooth) => tooth.isGap) ? " A grey box with “?” marks a missing tooth." : "")
    + (state.teeth.some((tooth) => tooth.numberUncertain) ? " An amber number is uncertain – please check." : "");
  $("side-note").hidden = !state.sideUncertain;
  $("jaw-note").hidden = !state.jawUncertain;
  $("findings-title").textContent = `Findings: ${toothName(state.tooth).toLowerCase()}`
    + (state.tooth.numberUncertain ? " (number uncertain)" : "");
  drawBoxes();
}

function renderFindings() {
  const { tooth } = state;
  const parts = [];
  for (const [group, fields] of Object.entries(setup.groups)) {
    parts.push(element("h3", { text: group }));
    parts.push(element("div", { class: "fields" }, ...fields.map((field) => {
      const select = element("select", {
        id: `field-${field}`, onchange: (event) => { tooth.values[field] = event.target.value; render(); },
      }, ...setup.options[field].map((option) => element("option", { value: option, text: option })));
      select.value = tooth.values[field];
      const edited = isEdited(field), low = !edited && tooth.confidence[field] === "Low";
      return element("div", { class: "field" },
        element("label", { for: select.id, text: label(field) }), select,
        element("div", { class: `field-mark${low ? " low" : ""}`,
          text: edited ? "Edited" : low ? "Low confidence – please check" : "" }));
    })));
  }
  $("findings").replaceChildren(...parts);
  $("exam").replaceChildren(...setup.manual.map(({ field, help }) => element("div", { class: "exam-row" },
    element("div", {},
      element("div", { class: "field-label", id: `exam-${field}`, text: label(field) }),
      element("p", { class: "note", text: help })),
    element("div", { class: "segments", role: "group", "aria-labelledby": `exam-${field}` },
      ...setup.options[field].map((option) => element("button", {
        type: "button", class: "segment", "aria-pressed": tooth.values[field] === option, text: option,
        onclick: () => { tooth.values[field] = tooth.values[field] === option ? null : option; render(); },
      }))))));
  $("estimate").hidden = !state.teeth.length;
}

/* The dental chart: every tooth as a small drawing, upper teeth with the roots up, seen as the dentist sees the patient. */
const SHAPES = {        // width, crown, root
  front: [28, "M8 34C6 42 5 52 5 58q0 3 3 3h12q3 0 3-3c0-6-1-16-3-24q-6-3-12 0z", "M9 36C9 24 12 9 14 3c2 6 5 21 5 33z"],
  canine: [28, "M7 34c-2 8-3 16-2 20q4 5 9 9 5-4 9-9c1-4 0-12-2-20q-7-3-14 0z", "M9 36C8 22 12 6 14 0c2 6 6 22 5 36z"],
  premolar: [30, "M7 35c-3 7-4 15-2 20q5 3 10 7 5-4 10-7c2-5 1-13-2-20q-8-3-16 0z", "M10 37C9 23 12 9 15 4c3 5 6 19 5 33z"],
  molar: [42, "M7 35c-4 7-5 16-3 22q4 4 8 4 5 0 9-4 4 4 9 4 4 0 8-4c2-6 1-15-3-22q-14-5-28 0z", "M8 37C7 25 8 11 11 5c4 6 7 16 8 23q2 3 4 0c1-7 4-17 8-23 3 6 4 20 3 32z"],
};
const SIDES = { upper: [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28], lower: [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38] };
const statusClass = (tooth) => (tooth ? `is-${tooth.detected.Tooth_Status.toLowerCase().replace(" ", "-")}` : "is-absent");

function drawing(fdi) {
  const place = fdi % 10, [wide, crown, root] = SHAPES[place < 3 ? "front" : place === 3 ? "canine" : place < 6 ? "premolar" : "molar"];
  const part = (tag, options) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(options)) node.setAttribute(name, value);
    return node;
  };
  const svg = part("svg", { viewBox: `0 0 ${wide} 64`, "aria-hidden": "true", class: fdi > 30 ? "lower" : "" });
  svg.append(part("path", { d: root, class: "root" }), part("path", { d: crown, class: "crown" }));
  return [svg, wide];
}

function renderChart() {
  const found = new Map(state.teeth.map((tooth) => [tooth.fdi, tooth]));
  $("chart").replaceChildren(...Object.entries(SIDES).filter(([, numbers]) => numbers.some((fdi) => found.has(fdi))).map(([side, numbers]) =>
    element("div", { class: `chart-row ${side}` }, ...numbers.map((fdi) => {
      const tooth = found.get(fdi), [svg, wide] = drawing(fdi);
      const options = { type: "button", class: `${statusClass(tooth)} w${wide}`, "aria-pressed": tooth === state.tooth,
        "aria-label": tooth ? `Chart: ${toothName(tooth)}, ${tooth.detected.Tooth_Status}` : `Chart: ${fdi}, not in the photo`,
        title: tooth ? `${fdi}: ${tooth.detected.Tooth_Status}` : `${fdi}: not in the photo`, onclick: () => tooth && selectTooth(tooth) };
      if (!tooth) options.disabled = "";
      return element("button", options, svg, element("span", { text: fdi }));
    }))));
}

function renderMouth() {
  $("mouth-card").hidden = !state.rows;
  if (!state.rows) return;
  renderChart();
  const { counts, untouched } = state;
  $("stats").replaceChildren(...[
    ["Teeth checked", counts.checked, ""], ["Sound", counts.sound, "is-sound"], ["Decayed", counts.decayed, "is-carious"],
    ["Filled", counts.filled, "is-restored"], ["Crowned", counts.crowned, "is-crowned"], ["Missing", counts.missing, "is-missing"],
  ].map(([name, number, kind]) => element("div", { class: `stat ${kind}` },
    element("dt", { text: name }), element("dd", { text: number }))));

  if (!state.rows.length) {
    const allSound = counts.sound === counts.checked;
    $("suggestions").replaceChildren(element("p", { class: "clear", text: "No treatment needed" }), element("p", { class: "note",
      text: allSound ? `No decay, filling, crown, crack or gap was found on the ${untouched} teeth in this photo.`
        : `None of the ${untouched} teeth in this photo needs treatment according to the automatic findings.` }));
    return;
  }
  const rows = [...state.rows].sort((a, b) => a.tooth.fdi - b.tooth.fdi).map((row) => {
    const finding = element("td", { text: row.finding });
    if (row.check) finding.append(" ", element("span", { class: "check", title: "At least one finding of this tooth has low confidence", text: "check" }));
    return element("tr", { class: `${statusClass(row.tooth)}${row.tooth === state.tooth ? " selected" : ""}`, onclick: () => selectTooth(row.tooth, true) },
      element("td", {}, element("button", { type: "button", class: `tooth-link${row.gap ? " gap" : ""}`,
        "aria-label": `Select ${toothName(row.tooth)}`, text: row.tooth.fdi })),
      finding,
      element("td", { class: "plan-cell", text: row.plan }),
      element("td", { class: row.material ? "" : "none", text: row.material || "-" }),
      element("td", { class: "why", text: row.why }));
  });
  const head = ["Tooth", "Finding", "Suggested treatment", "Material", "Reason"];
  const parts = [element("table", { class: "table" },
    element("thead", {}, element("tr", {}, ...head.map((text) => element("th", { scope: "col", text })))),
    element("tbody", {}, ...rows))];
  if (untouched) {
    parts.push(element("p", { class: "note", text: untouched === 1
      ? "1 other tooth needs no treatment according to the automatic findings."
      : `${untouched} other teeth need no treatment according to the automatic findings.` }));
  }
  $("suggestions").replaceChildren(...parts);
}

function renderPlan() {
  const ready = isReady(), fresh = isFresh();
  $("create-plan").disabled = !ready;
  const hints = [];
  if (!ready) hints.push("Complete the clinical exam to continue.");
  if (state.result && !fresh) hints.push("Findings changed – update the plan.");
  $("plan-hint").textContent = hints.join(" ");
  $("plan-hint").hidden = !hints.length;
  $("plan-card").hidden = !fresh;
  if (!fresh) return;
  const { tooth, inputs, plan } = state.result;
  const list = (id, items) => $(id).replaceChildren(...items.map((text) => element("li", { text })));
  $("plan-context").textContent = (tooth.fdi ? `Tooth ${tooth.fdi} · ` : "") + `${inputs.Arch} ${inputs.Tooth_Type.toLowerCase()}`;
  $("plan-title").textContent = plan.plan;
  $("plan-material").textContent = plan.material ? `Material: ${plan.material}` : "";
  list("plan-reasons", plan.reasons);
  $("plan-confidence").textContent = plan.confidence;
  $("plan-confidence").className = `level ${plan.confidence}`;
  $("plan-meter").className = `meter ${plan.confidence}`;
  list("plan-confidence-reasons", plan.confidence_reasons);
  $("plan-notes-box").hidden = !plan.notes.length;
  list("plan-notes", plan.notes);
  $("plan-alternatives").textContent = plan.alternatives.map((item) => item.plan).join(", ");
}

/** Redraw everything from `state`, keeping the keyboard focus where it was. */
function render() {
  const focused = focusKey(document.activeElement);
  const open = Boolean(state.photo);
  $("start").hidden = open;
  $("workspace").hidden = !open;
  document.body.classList.toggle("home", !open);
  if (!open) return;
  renderPhoto();
  renderFindings();
  renderMouth();
  renderPlan();
  focused?.()?.focus({ preventScroll: true });
}

/** Redrawn controls are new elements: remember which one had the focus by its place. */
function focusKey(node) {
  if (node?.id?.startsWith("field-")) return () => $(node.id);
  for (const id of ["chips", "exam", "chart", "suggestions"]) {
    const index = [...$(id).querySelectorAll("button")].indexOf(node);
    if (index >= 0) return () => $(id).querySelectorAll("button")[index];
  }
  return null;
}

/* ---------------------------------------------------------------- events */
$("new-case").addEventListener("click", newCase);
$("message-close").addEventListener("click", () => showMessage(""));
$("swap").addEventListener("click", swapLeftRight);
$("swap-jaw").addEventListener("click", swapUpperLower);
$("jaw-ok").addEventListener("click", () => { state.jawUncertain = false; render(); });
$("side-ok").addEventListener("click", () => { state.sideUncertain = false; render(); });
$("estimate").addEventListener("click", estimateExam);
$("create-plan").addEventListener("click", createPlan);
$("download").addEventListener("click", downloadReport);
$("photo-boxes").addEventListener("click", (event) => { const tooth = toothAt(event); if (tooth) selectTooth(tooth); });
$("photo-boxes").addEventListener("mousemove", (event) => {
  const tooth = toothAt(event);
  event.target.classList.toggle("pointing", Boolean(tooth));
  event.target.title = tooth ? toothName(tooth) : "";
});
for (const input of document.querySelectorAll(".file-input")) {
  input.addEventListener("change", () => {
    const [file] = input.files;
    input.value = "";          // so that the same file can be chosen again
    openPhoto(file);
  });
}

document.addEventListener("paste", (event) => {
  const files = [...(event.clipboardData?.files ?? [])];
  const photo = files.find((file) => file.type.startsWith("image/")) ?? files[0];
  event.preventDefault();
  if (photo) openPhoto(photo);
  else showMessage("There is no photo in the clipboard. Copy a photo first, then press Ctrl+V.");
});

let dragDepth = 0;             // dragenter and dragleave also fire for every element inside the page
const holdsFile = (event) => [...(event.dataTransfer?.types ?? [])].includes("Files");
const endDrag = () => { dragDepth = 0; $("drop-hint").hidden = true; };
document.addEventListener("dragenter", (event) => { if (holdsFile(event)) { dragDepth += 1; $("drop-hint").hidden = false; } });
document.addEventListener("dragleave", (event) => { if (holdsFile(event) && --dragDepth <= 0) endDrag(); });
document.addEventListener("dragover", (event) => { if (holdsFile(event)) event.preventDefault(); });
document.addEventListener("drop", (event) => {
  if (!holdsFile(event)) return;
  event.preventDefault();
  endDrag();
  openPhoto(event.dataTransfer.files[0]);
});

document.fonts?.ready.then(() => { if (state.teeth.length) drawBoxes(); });
new ResizeObserver(() => { if (state.teeth.length) drawBoxes(); }).observe($("photo"));
render();
