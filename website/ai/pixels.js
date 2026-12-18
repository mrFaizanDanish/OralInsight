"use strict";
/* Photo preparation, the same to the pixel as Pillow and OpenCV do it for the Python app.
   A picture is {width, height, data}: three bytes (red, green, blue) for each pixel. */
(function (root) {

const FILTERS = {
  bilinear: [1, (x) => { x = Math.abs(x); return x < 1 ? 1 - x : 0; }],
  bicubic: [2, (x) => {
    x = Math.abs(x);
    return x < 1 ? ((-0.5 + 2) * x - (-0.5 + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0;
  }],
  lanczos: [3, (x) => {
    if (x < -3 || x >= 3) return 0;
    const sinc = (v) => (v === 0 ? 1 : Math.sin(v * Math.PI) / (v * Math.PI));
    return sinc(x) * sinc(x / 3);
  }],
};
const ONE = 1 << 22;                              // Pillow's fixed-point weights
const halfEven = (v) => { const f = Math.floor(v), r = v - f; return r > 0.5 || (r === 0.5 && f % 2) ? f + 1 : f; };

function weights(inSize, span, outSize, [support, filter]) {
  const scale = span / outSize, stretch = Math.max(scale, 1), reach = support * stretch, result = [];
  for (let i = 0; i < outSize; i++) {
    const middle = (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(middle - reach + 0.5)), last = Math.min(inSize, Math.trunc(middle + reach + 0.5));
    const raw = [];
    for (let x = first; x < last; x++) raw.push(filter((x - middle + 0.5) / stretch));
    const total = raw.reduce((a, b) => a + b, 0);
    result.push([first, Int32Array.from(raw, (w) => { const v = (total ? w / total : w) * ONE; return Math.trunc(v < 0 ? v - 0.5 : v + 0.5); })]);
  }
  return result;
}

/** Image.resize(); spanX and spanY are the part of the source that is used (all of it unless given). */
function resize(source, width, height, filterName, spanX = source.width, spanY = source.height) {
  const filter = FILTERS[filterName], { width: w, height: h } = source;
  let data = source.data;
  if (width !== w || spanX !== w) {
    const out = new Uint8ClampedArray(width * h * 3), columns = weights(w, spanX, width, filter);
    for (let x = 0; x < width; x++) {
      const [first, k] = columns[x];
      for (let y = 0; y < h; y++) {
        let r = ONE / 2, g = r, b = r, at = (y * w + first) * 3;
        for (let i = 0; i < k.length; i++, at += 3) { r += data[at] * k[i]; g += data[at + 1] * k[i]; b += data[at + 2] * k[i]; }
        const to = (y * width + x) * 3;
        out[to] = Math.floor(r / ONE); out[to + 1] = Math.floor(g / ONE); out[to + 2] = Math.floor(b / ONE);
      }
    }
    data = out;
  }
  if (height !== h || spanY !== h) {
    const out = new Uint8ClampedArray(width * height * 3), rows = weights(h, spanY, height, filter), step = width * 3;
    const sum = new Float64Array(step);
    for (let y = 0; y < height; y++) {
      const [first, k] = rows[y];
      sum.fill(ONE / 2);
      for (let i = 0; i < k.length; i++) {
        const weight = k[i], from = (first + i) * step;
        for (let x = 0; x < step; x++) sum[x] += data[from + x] * weight;
      }
      for (let x = 0, to = y * step; x < step; x++) out[to + x] = Math.floor(sum[x] / ONE);
    }
    data = out;
  }
  return { width, height, data };
}

/** Image.reduce(): averages whole blocks of pixels. */
function reduce(source, fx, fy) {
  const width = Math.ceil(source.width / fx), height = Math.ceil(source.height / fy), data = new Uint8ClampedArray(width * height * 3);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const x1 = Math.min(source.width, (x + 1) * fx), y1 = Math.min(source.height, (y + 1) * fy);
    const count = (x1 - x * fx) * (y1 - y * fy), share = Math.floor(2 ** 24 / count);
    for (let c = 0; c < 3; c++) {
      let sum = Math.floor(count / 2);
      for (let v = y * fy; v < y1; v++) for (let u = x * fx; u < x1; u++) sum += source.data[(v * source.width + u) * 3 + c];
      data[(y * width + x) * 3 + c] = Math.floor(sum * share / 2 ** 24);
    }
  }
  return { width, height, data };
}

/** Image.thumbnail(): fits inside side x side, never enlarges. */
function thumbnail(source, side, filterName) {
  const { width: w, height: h } = source, aspect = w / h;
  if (side >= w && side >= h) return source;
  const nearest = (value, error) => Math.max(1, error(Math.ceil(value)) < error(Math.floor(value)) ? Math.ceil(value) : Math.floor(value));
  let x = side, y = side;
  if (1 >= aspect) x = nearest(side * aspect, (n) => Math.abs(aspect - n / side));
  else y = nearest(side / aspect, (n) => (n === 0 ? 0 : Math.abs(aspect - side / n)));
  const fx = Math.max(1, Math.trunc(w / x / 2)), fy = Math.max(1, Math.trunc(h / y / 2));
  if (fx === 1 && fy === 1) return resize(source, x, y, filterName);
  return resize(reduce(source, fx, fy), x, y, filterName, w / fx, h / fy);
}

function crop(source, left, top, right, bottom) {
  const width = right - left, height = bottom - top, data = new Uint8ClampedArray(width * height * 3);
  for (let y = 0; y < height; y++) {
    const from = ((top + y) * source.width + left) * 3;
    data.set(source.data.subarray(from, from + width * 3), y * width * 3);
  }
  return { width, height, data };
}

/** One tooth close-up (tooth_pipeline.tooth_crop): 15% margin, longest side 256. */
function toothCrop(source, [x1, y1, x2, y2]) {
  const px = (x2 - x1) * 0.15, py = (y2 - y1) * 0.15;
  const close = crop(source, Math.max(0, Math.floor(x1 - px)), Math.max(0, Math.floor(y1 - py)),
    Math.min(source.width, Math.ceil(x2 + px)), Math.min(source.height, Math.ceil(y2 + py)));
  const longest = Math.max(close.width, close.height);
  if (longest === 256) return close;
  const scale = 256 / longest;
  return resize(close, Math.max(1, halfEven(close.width * scale)), Math.max(1, halfEven(close.height * scale)), "lanczos");
}

/** cv2.resize(INTER_LINEAR) for bytes. */
function cvLinear(source, width, height) {
  const { width: w, height: h, data } = source;
  if (w === width && h === height) return source;
  const out = new Uint8ClampedArray(width * height * 3);
  if (w === width * 2 && h === height * 2) {      // OpenCV averages 2 x 2 blocks here
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 3; c++) {
      const a = (2 * y * w + 2 * x) * 3 + c;
      out[(y * width + x) * 3 + c] = (data[a] + data[a + 3] + data[a + w * 3] + data[a + w * 3 + 3] + 2) >> 2;
    }
    return { width, height, data: out };
  }
  const places = (from, to) => Array.from({ length: to }, (_, i) => {
    let at = Math.fround((i + 0.5) * (from / to) - 0.5), low = Math.floor(at), part = at - low;
    if (low < 0) { low = 0; part = 0; }
    if (low >= from - 1) { low = from - 1; part = 0; }
    return [low, Math.min(low + 1, from - 1), halfEven((1 - part) * 2048), halfEven(part * 2048)];
  });
  const columns = places(w, width), rows = places(h, height), ready = new Map();
  const line = (y) => {
    let sums = ready.get(y);
    if (!sums) {
      sums = new Int32Array(width * 3);
      for (let x = 0, to = 0; x < width; x++) {
        const [a, b, ka, kb] = columns[x], p = (y * w + a) * 3, q = (y * w + b) * 3;
        for (let c = 0; c < 3; c++) sums[to++] = data[p + c] * ka + data[q + c] * kb;
      }
      if (ready.size > 3) ready.delete(ready.keys().next().value);
      ready.set(y, sums);
    }
    return sums;
  };
  for (let y = 0, to = 0; y < height; y++) {
    const [a, b, ka, kb] = rows[y], top = line(a), low = line(b);
    for (let x = 0; x < width * 3; x++) out[to++] = (((ka * (top[x] >> 4)) >> 16) + ((kb * (low[x] >> 4)) >> 16) + 2) >> 2;
  }
  return { width, height, data: out };
}

/** The photo as the tooth finder sees it: fitted into size x size, sides filled up to a multiple of 32 with grey. */
function detectorInput(source, size) {
  const gain = Math.min(size / source.height, size / source.width);
  const w = Math.max(1, halfEven(source.width * gain)), h = Math.max(1, halfEven(source.height * gain));
  const spareX = (size - w) % 32, spareY = (size - h) % 32;
  const left = halfEven(spareX / 2 - 0.1), top = halfEven(spareY / 2 - 0.1), width = w + spareX, height = h + spareY;
  const small = cvLinear(source, w, h), tensor = new Float32Array(3 * width * height).fill(114 / 255);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const from = (y * w + x) * 3, to = (y + top) * width + x + left;
    for (let c = 0; c < 3; c++) tensor[c * width * height + to] = small.data[from + c] / 255;
  }
  return { tensor, width, height, left, top, gainX: w / source.width, gainY: h / source.height };
}

/** Raw detector output to boxes in photo pixels: best class of each place, then non-maximum suppression. */
function detectorBoxes(output, channels, count, input, source, classes, minimum = 0.05, overlap = 0.7) {
  const found = [];
  for (let i = 0; i < count; i++) {
    let best = 0, kind = -1;
    for (let c = 0; c < classes.length; c++) { const s = output[(4 + c) * count + i]; if (s > best) { best = s; kind = c; } }
    if (best <= minimum) continue;
    const x = output[i], y = output[count + i], w = output[2 * count + i] / 2, h = output[3 * count + i] / 2;
    found.push({ kind, score: best, raw: [x - w, y - h, x + w, y + h] });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const item of found) {
    if (kept.length >= 300) break;
    if (!kept.some((other) => other.kind === item.kind && iou(other.raw, item.raw) > overlap)) kept.push(item);
  }
  const fit = (value, pad, gain, limit) => Math.min(limit, Math.max(0, (value - pad) / gain));
  return kept.map(({ kind, score, raw }) => ({ fdi: classes[kind], score, box: [
    fit(raw[0], input.left, input.gainX, source.width), fit(raw[1], input.top, input.gainY, source.height),
    fit(raw[2], input.left, input.gainX, source.width), fit(raw[3], input.top, input.gainY, source.height)] }));
}
function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h);
}

/** Pictures of one size as a batch of 0-255 numbers, colours apart, as the models expect. */
function batch(pictures, size) {
  const area = size * size, tensor = new Float32Array(pictures.length * 3 * area);
  pictures.forEach(({ data }, n) => {
    for (let i = 0; i < area; i++) for (let c = 0; c < 3; c++) tensor[(n * 3 + c) * area + i] = data[i * 3 + c];
  });
  return tensor;
}

/** The whole photo inside a black square (train_photo_model.Letterbox), as normalising makes of it. */
function square(source, size) {
  const small = thumbnail(source, size, "bicubic"), data = new Uint8ClampedArray(size * size * 3);
  const left = Math.floor((size - small.width) / 2), top = Math.floor((size - small.height) / 2);
  for (let y = 0; y < small.height; y++) data.set(small.data.subarray(y * small.width * 3, (y + 1) * small.width * 3), ((y + top) * size + left) * 3);
  return { width: size, height: size, data };
}

function fromRgba(rgba, width, height) {
  const data = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, j = 0; j < data.length; i += 4) { data[j++] = rgba[i]; data[j++] = rgba[i + 1]; data[j++] = rgba[i + 2]; }
  return { width, height, data };
}

const api = { crop, resize, thumbnail, toothCrop, cvLinear, detectorInput, detectorBoxes, batch, square, fromRgba };
if (typeof module !== "undefined" && module.exports) module.exports = api;
else root.OralInsightPixels = api;
})(typeof self !== "undefined" ? self : this);
