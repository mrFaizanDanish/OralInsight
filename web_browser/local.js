"use strict";
/* Connects the page (app.js) to the AI in this browser (ai/worker.js) instead of a server. */
(() => {
  const base = new URL("../", document.currentScript.src);
  const waiting = new Map();
  let worker = null, gpu = false, number = 0, showBusy = () => {};

  async function hasGpu() {
    if (new URLSearchParams(location.search).get("ai") === "cpu") return false;
    try { const card = await navigator.gpu?.requestAdapter(); return Boolean(card) && !card.info?.isFallbackAdapter; } catch { return false; }
  }

  function start() {
    worker = new Worker(new URL(`ai/worker.js?gpu=${gpu ? 1 : 0}`, base));
    worker.onmessage = ({ data }) => {
      if (data.progress) { if ([...waiting.values()].some((item) => item.path === "api/analyse")) showBusy(data.progress); return; }
      const item = waiting.get(data.id);
      if (!item) return;
      if (data.error && !data.forUser && gpu) return withoutGpu();
      waiting.delete(data.id);
      if (data.error) item.reject(new Error(data.forUser ? data.error : "The AI could not be started or did not finish. Check the internet connection, reload the page and try again."));
      else item.resolve(new Response(typeof data.answer === "string" ? data.answer : JSON.stringify(data.answer),
        { headers: { "Content-Type": typeof data.answer === "string" ? "text/html" : "application/json" } }));
    };
    worker.onerror = (event) => {
      event.preventDefault?.();
      if (gpu) return withoutGpu();
      for (const item of waiting.values()) item.reject(new Error("The AI stopped. Please reload the page and try again."));
      waiting.clear();
      worker = ready = null;
    };
  }

  /** Some graphics cards cannot run a model: do the open questions again on the processor. */
  function withoutGpu() {
    worker?.terminate();
    gpu = false;
    start();
    for (const [id, { path, body }] of waiting) worker.postMessage({ id, path, body });
  }

  let ready = null;
  const prepare = () => (ready ??= hasGpu().then((found) => { gpu = found; start(); }));

  async function ask(path, body, signal, busy) {
    showBusy = busy;
    await prepare();
    if (signal?.aborted) throw new DOMException("Stopped", "AbortError");
    if (body instanceof FormData) {
      const data = body.get("data");
      body = { photo: body.get("photo"), data: data ? JSON.parse(data) : null };
    }
    return new Promise((resolve, reject) => {
      const id = ++number;
      waiting.set(id, { path, body, resolve, reject });
      signal?.addEventListener("abort", () => {
        if (!waiting.delete(id)) return;
        worker?.postMessage({ cancel: id });
        reject(new DOMException("Stopped", "AbortError"));
      });
      worker.postMessage({ id, path, body });
    });
  }
  window.OralInsightLocal = { ask, about: () => ({ gpu, isolated: window.crossOriginIsolated }) };

  // Browsers let a page use all processor cores only with two special headers. If the web space does not send
  // them, sw.js adds them; the page reloads once for it, before anything has been opened.
  if (!window.crossOriginIsolated && window.isSecureContext && navigator.serviceWorker && !sessionStorage.getItem("oral-insight-headers")) {
    navigator.serviceWorker.register(new URL("sw.js", base)).then(() => navigator.serviceWorker.ready).then(() => {
      sessionStorage.setItem("oral-insight-headers", "1");
      if (!document.getElementById("start").hidden && !waiting.size) location.reload();
    }).catch(() => {});
  }
})();
