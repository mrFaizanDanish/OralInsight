"use strict";
/* The AI of the website version. It runs in the visitor's own browser, in the background of the page, so no
   photo is ever sent anywhere. It answers the same questions as web/server.py: analyse, estimate, plan, report. */
importScripts("logic.js", "pixels.js");
const L = self.OralInsightLogic, P = self.OralInsightPixels;
const MAX_PIXELS = 120e6, MIN_SIDE = 32, PREVIEW_SIDE = 1600, WEAK = 0.2, BATCH = 8;
const useGpu = new URL(self.location).searchParams.get("gpu") === "1";
class PhotoError extends Error {}

const tell = (text) => self.postMessage({ progress: text });
const file = (name) => new URL(name, self.location).href;
const getJson = async (name) => {
  const answer = await fetch(file(name), { cache: "no-cache" });
  if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
  return answer.json();
};

/* ---------------------------------------------------------------- models */
let settings = null, engine = null;
const sessions = new Map();
const loadSettings = () => (settings ??= Promise.all([getJson("rules.json"), getJson("models.json")])
  .then(([rules, models]) => ({ rules, models })).catch((problem) => { settings = null; throw problem; }));

function loadEngine() {
  if (engine) return engine;
  importScripts(useGpu ? "ort/ort.webgpu.min.js" : "ort/ort.wasm.min.js");
  const build = useGpu ? "ort/ort-wasm-simd-threaded.asyncify" : "ort/ort-wasm-simd-threaded";
  ort.env.wasm.wasmPaths = { mjs: file(`${build}.js`), wasm: file(`${build}.wasm`) };
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, Math.max(1, navigator.hardwareConcurrency || 1)) : 1;
  return (engine = ort);
}

/** A model file: from this browser's store after the first visit, otherwise downloaded with its progress shown. */
async function modelBytes(about) {
  const address = `${file(`models/${about.file}`)}?v=${about.sha256.slice(0, 16)}`;
  const store = await self.caches?.open("oral-insight-models").catch(() => null);
  const kept = await store?.match(address);
  if (kept) {
    const bytes = new Uint8Array(await kept.arrayBuffer());
    if (bytes.length === about.bytes) return bytes;
  }
  const answer = await fetch(address);
  if (!answer.ok || !answer.body) throw new Error(`${about.file}: ${answer.status}`);
  const bytes = new Uint8Array(about.bytes), reader = answer.body.getReader(), mega = (n) => Math.round(n / 1e6);
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (size + value.length > bytes.length) throw new Error(`${about.file} is larger than expected`);
    bytes.set(value, size);
    size += value.length;
    tell(`Downloading the AI, only needed once: ${mega(size)} of ${mega(about.bytes)} MB`);
  }
  if (size !== about.bytes) throw new Error(`${about.file} did not arrive completely`);
  if (store) {
    for (const old of await store.keys()) if (old.url.split("?")[0] === address.split("?")[0]) await store.delete(old);
    await store.put(address, new Response(bytes)).catch(() => {});      // no room: it is downloaded again next time
  }
  return bytes;
}

async function session(about) {
  if (!sessions.has(about.file)) {
    const bytes = await modelBytes(about);
    tell("Starting the AI");
    const ort = loadEngine();
    sessions.set(about.file, await ort.InferenceSession.create(bytes, {
      executionProviders: useGpu ? ["webgpu", "wasm"] : ["wasm"], graphOptimizationLevel: "all" }));
  }
  return sessions.get(about.file);
}

async function run(about, feeds) {
  const model = await session(about), ort = loadEngine();
  const given = Object.fromEntries(Object.entries(feeds).map(([name, [data, shape]]) => [name, new ort.Tensor("float32", data, shape)]));
  const answer = await model.run(given), result = answer[model.outputNames[0]];
  return { data: result.data, dims: result.dims, features: answer.features?.data };
}

/* ---------------------------------------------------------------- photo */
async function openPhoto(blob) {
  if (!blob?.size) throw new PhotoError("This file is empty. Please choose another photo.");
  const start = String.fromCharCode(...new Uint8Array(await blob.slice(4, 12).arrayBuffer()));
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: "from-image", colorSpaceConversion: "none", premultiplyAlpha: "none" });
  } catch {
    throw new PhotoError(/^ftyp(heic|heix|hevc|mif1|msf1)/.test(start)
      ? "HEIC photos cannot be opened. Please save or export the photo as JPG first."
      : "This file is not a photo that can be opened. Please use a JPG or PNG.");
  }
  if (bitmap.width * bitmap.height > MAX_PIXELS) throw new PhotoError("This photo has too many pixels. Please use a smaller copy.");
  if (Math.min(bitmap.width, bitmap.height) < MIN_SIDE) throw new PhotoError("This photo is too small to show teeth. Please use a larger one.");
  return bitmap;
}

function pixelsOf(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.drawImage(bitmap, 0, 0);
  return P.fromRgba(pen.getImageData(0, 0, bitmap.width, bitmap.height).data, bitmap.width, bitmap.height);
}

async function jpeg(canvas, quality) {
  return new FileReaderSync().readAsDataURL(await canvas.convertToBlob({ type: "image/jpeg", quality }));
}

async function preview(bitmap) {
  const scale = Math.min(1, PREVIEW_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = new OffscreenCanvas(Math.max(1, Math.round(bitmap.width * scale)), Math.max(1, Math.round(bitmap.height * scale)));
  const pen = canvas.getContext("2d");
  pen.imageSmoothingQuality = "high";
  pen.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return jpeg(canvas, 0.88);
}

/* ---------------------------------------------------------------- analysis */
async function look(photo, about, size) {
  const input = P.detectorInput(photo, size);
  const { data, dims, features } = await run(about, { [about.input]: [input.tensor, [1, 3, input.height, input.width]] });
  return { boxes: P.detectorBoxes(data, dims[1], dims[2], input, photo, about.classes), features };
}

const TWO_THIRDS = 2 / 3, HALF = 0.5, SMALL = 0.4;        // shares of the detector's full picture size

/** The numbered teeth of a photo and the detector's description of it (detector_detections and photo_features in tooth_pipeline.py). */
async function findTeeth(photo, about, limits) {
  const done = new Map(), cut = new Map();
  let features = null;
  /** The whole photo, or a part of it, at this share of the full picture size; in coordinates of the photo. */
  const see = async (share, part = null) => {
    const key = `${share} ${part}`;
    if (!done.has(key)) {
      if (part && !cut.has(String(part))) cut.set(String(part), P.crop(photo, ...part));
      const [x, y] = part ?? [0, 0], size = Math.trunc((about.size * share) / 32 + 1e-6) * 32;
      const seen = await look(part ? cut.get(String(part)) : photo, about, size);
      if (!part && share === TWO_THIRDS) features = Array.from(seen.features);
      done.set(key, seen.boxes.map((b) => ({ ...b, box: [b.box[0] + x, b.box[1] + y, b.box[2] + x, b.box[3] + y] })));
    }
    return done.get(key);
  };
  const join = async (shares, part) => {
    const looks = [];
    for (const share of shares) looks.push(await see(share, part));
    return L.joinLooks(...looks);
  };
  const number = async (boxes, onlyOneJaw = false) => {
    let seen = boxes;
    const jawUncertain = onlyOneJaw || L.jawsMixed(boxes);
    if (jawUncertain) {
      seen = L.joinLooks(boxes, await see(HALF));
      boxes = L.oneJaw(seen);
    }
    const teeth = L.cleanDetections(boxes.filter((b) => b.score >= WEAK)).map((t) => ({ ...t, support: L.numberSupport(t, seen) }));
    return { teeth, faint: boxes.filter((b) => b.score < WEAK).map((b) => b.box), jawUncertain };
  };

  let boxes = await join([TWO_THIRDS, 1]);
  const again = L.secondLook(boxes, photo.width, photo.height, limits);
  if (again === "smaller") boxes = await join([TWO_THIRDS, SMALL, HALF]);
  else if (again) boxes = await join([TWO_THIRDS, 1], again);
  let found = await number(boxes);
  if (L.evidence(found.teeth) < limits.little_evidence) {
    const one = found.jawUncertain;              // a photo of one jaw stays one, however it is looked at
    const ways = [await number(await join([SMALL, HALF]), one)];
    const teeth = (await join([TWO_THIRDS, 1, SMALL, HALF])).filter((b) => b.score >= 0.25).map((b) => b.box);
    if (teeth.length) {
      const part = L.around(teeth, photo.width, photo.height);
      ways.push(await number(await join([1, TWO_THIRDS], part), one), await number(await join([HALF, SMALL], part), one));
    }
    for (const way of ways) if (L.evidence(way.teeth) > L.evidence(found.teeth)) found = way;
  }
  return { ...found, features };
}

async function readTeeth(photo, teeth, models, rules) {
  const crops = teeth.map((tooth) => P.toothCrop(photo, tooth.box)), read = teeth.map(() => ({ sums: {}, seen: {}, remaining: null }));
  for (const about of models) {
    for (let start = 0; start < teeth.length; start += BATCH) {
      const part = teeth.slice(start, start + BATCH), n = part.length;
      const pictures = crops.slice(start, start + BATCH).map((crop) => P.resize(crop, about.size, about.size, "bilinear"));
      const types = Float32Array.from(part.flatMap(({ fdi }) => {
        const place = fdi % 10, kind = place <= 3 ? 0 : place <= 5 ? 1 : 2;
        return [0, 1, 2].map((k) => Number(k === kind));
      }));
      const { data, dims } = await run(about, { images: [P.batch(pictures, about.size), [n, 3, about.size, about.size]], types: [types, [n, 3]] });
      for (let row = 0; row < n; row++) {
        const values = data.subarray(row * dims[1], (row + 1) * dims[1]), tooth = read[start + row];
        about.names.forEach((name, i) => { tooth.sums[name] = (tooth.sums[name] ?? 0) + values[i]; tooth.seen[name] = (tooth.seen[name] ?? 0) + 1; });
        tooth.remaining ??= Object.fromEntries(about.grades.map((grade, i) => [grade, values[about.names.length + i]]));
      }
    }
  }
  return read.map(({ sums, seen, remaining }) => ({ ...Object.fromEntries(rules.lesion_keys.map((key) => [key, sums[key] / seen[key]])), remaining }));
}

async function readWholePhoto(photo, about) {
  const { data } = await run(about, { images: [P.batch([P.square(photo, about.size)], about.size), [1, 3, about.size, about.size]] });
  const findings = {}, confidence = {};
  let at = 0;
  for (const [field, options] of Object.entries(about.fields)) {
    const values = Array.from(data.subarray(at, at += options.length)), best = values.indexOf(Math.max(...values));
    findings[field] = options[best];
    confidence[field] = L.confidenceLevel(values[best]);
  }
  return { findings, confidence };
}

async function analyse({ photo: blob }) {
  const bitmap = await openPhoto(blob), { rules, models } = await loadSettings(), photo = pixelsOf(bitmap);
  await session(models.detector);
  tell("Finding the teeth");
  const { teeth: found, faint, jawUncertain, features } = await findTeeth(photo, models.detector, rules.looks);
  const answer = {
    image: { width: bitmap.width, height: bitmap.height, preview: await preview(bitmap) },
    whole: null, teeth: [], gaps: [], default_fdi: null, suggestions: null, side_uncertain: false, jaw_uncertain: false,
    options: rules.options, groups: rules.groups, manual: rules.manual,
  };
  bitmap.close();
  if (!found.length) return { ...answer, whole: await readWholePhoto(photo, models.photo) };
  const { teeth, uncertain } = L.settleSidesOfPhoto(found, features, rules.side);
  for (const about of models.lesions) await session(about);
  tell(`Checking ${teeth.length} teeth`);
  return { ...answer, ...L.describeMouth(rules, teeth, faint, await readTeeth(photo, teeth, models.lesions, rules)), side_uncertain: uncertain, jaw_uncertain: jawUncertain };
}

/* ---------------------------------------------------------------- report */
async function report({ photo: blob, data }) {
  const { rules } = await loadSettings(), bitmap = await openPhoto(blob);
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), pen = canvas.getContext("2d");
  pen.fillStyle = "#FFFFFF";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.drawImage(bitmap, 0, 0);
  const size = Math.max(12, Math.round(canvas.width / 55)), line = Math.max(2, Math.round(canvas.width / 450));
  const items = [...data.gaps.map((gap) => ({ ...gap, gap: true })), ...data.teeth].sort((a, b) => (a.fdi === data.fdi) - (b.fdi === data.fdi));
  const colour = (item) => (item.fdi === data.fdi ? "#FACC15" : item.gap ? "#7B8794" : "#0F6B66");
  pen.font = `700 ${size}px "Segoe UI", Roboto, Arial, sans-serif`;
  pen.textBaseline = "middle";
  for (const item of items) {
    const [x1, y1, x2, y2] = item.box;
    pen.strokeStyle = colour(item);
    pen.lineWidth = item.fdi === data.fdi ? line * 2 : line;
    pen.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }
  for (const item of items) {
    const [x1, y1, x2] = item.box, text = item.gap ? `${item.fdi}?` : String(item.fdi), wide = pen.measureText(text).width + size * 0.6, high = size * 1.4;
    const left = Math.min(Math.max(0, (x1 + x2 - wide) / 2), canvas.width - wide), top = Math.max(0, y1 - high);
    pen.fillStyle = colour(item);
    pen.fillRect(left, top, wide, high);
    pen.fillStyle = item.fdi === data.fdi ? "#1F2933" : "#FFFFFF";
    pen.fillText(text, left + size * 0.3, top + high / 2);
  }
  return L.reportHtml(rules, data, await jpeg(canvas, 0.9));
}

/* ---------------------------------------------------------------- questions from the page, one at a time */
const work = {
  "api/analyse": analyse, "api/report": report,
  "api/estimate": async ({ findings }) => L.estimateExam(findings),
  "api/plan": async (request) => L.createPlan((await loadSettings()).rules, request),
};
const cancelled = new Set();
let queue = Promise.resolve();
self.onmessage = ({ data: { id, path, body, cancel } }) => {
  if (cancel) return void cancelled.add(cancel);
  queue = queue.then(async () => {
    if (cancelled.delete(id)) return;
    try {
      self.postMessage({ id, answer: await work[path](body) });
    } catch (problem) {
      console.error(problem);
      self.postMessage({ id, error: String(problem?.message ?? problem), forUser: problem instanceof PhotoError });
    }
  });
};
