const CACHE_NAME = "pulse-cloud-trainer-shell-v1";
const APP_SHELL = [
  "./",
  "./index.html",
  "./pulse-laptop-trainer.mjs",
  "./pulse-laptop-github-publisher.mjs",
  "./pulse-huggingface-intake.mjs",
  "./pulse-webdataset-loader.mjs",
  "./pulse-webdataset-core.mjs",
  "./pulse-cloud-dashboard.mjs",
  "./pulse-file-worker.mjs",
  "./pulse-cloud-runtime.mjs",
  "./manifest.webmanifest",
  "./pulse-icon.svg"
];

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    const urls = APP_SHELL.map(path => new URL(path, self.registration.scope).href);
    await cache.addAll(urls);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys
      .filter(key => key.startsWith("pulse-cloud-trainer-shell-") && key !== CACHE_NAME)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.mode === "navigate") {
    event.respondWith((async () => {
      try {
        const response = await fetch(request);
        if (response && response.ok) {
          const cache = await caches.open(CACHE_NAME);
          await cache.put(new URL("./index.html", self.registration.scope).href, response.clone());
        }
        return response;
      } catch (_) {
        const cached = await caches.match(new URL("./index.html", self.registration.scope).href);
        return cached || new Response("PULSE Cloud Trainer is unavailable offline.", {
          status: 503,
          headers: { "Content-Type": "text/plain; charset=utf-8" }
        });
      }
    })());
    return;
  }

  const isAppAsset = /\.(?:mjs|js|svg|webmanifest)$/i.test(url.pathname) || url.pathname.endsWith("/");
  if (!isAppAsset) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    const cached = await cache.match(request);
    if (cached) return cached;
    try {
      const response = await fetch(request);
      if (response && response.ok) await cache.put(request, response.clone());
      return response;
    } catch (_) {
      return new Response("PULSE asset is not cached yet.", {
        status: 503,
        headers: { "Content-Type": "text/plain; charset=utf-8" }
      });
    }
  })());
});
