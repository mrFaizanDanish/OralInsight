"use strict";
/* Adds the two headers that allow the AI to use all processor cores, for web spaces that cannot send them. */
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || new URL(request.url).origin !== self.location.origin) return;
  event.respondWith(fetch(request).then((answer) => {
    if (!answer.status || answer.status === 304) return answer;
    const headers = new Headers(answer.headers);
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    return new Response([204, 205].includes(answer.status) ? null : answer.body, { status: answer.status, statusText: answer.statusText, headers });
  }));
});
