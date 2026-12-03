/* Offline cache: after one online visit the lab (runtime, UI, bundled models) works without a network. */
const CACHE = "pico2-lab-v2";
const CORE = ["./", "index.html", "app.js", "env.js", "minimal.html", "models/models.json",
  "../runtime/wasm/pico2.wasm", "../runtime/wasm/pico2_loader.js"];
self.addEventListener("install", (e) => {
  e.waitUntil((async () => {
    const c = await caches.open(CACHE);
    await c.addAll(CORE);
    try {
      const m = await (await fetch("models/models.json")).json();
      await c.addAll(m.models.map((x) => "models/" + x.file));
    } catch (_) { /* models are cached lazily on first use */ }
  })());
  self.skipWaiting();
});
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  e.respondWith((async () => {
    const c = await caches.open(CACHE);
    const hit = await c.match(e.request);
    if (hit) return hit;
    const r = await fetch(e.request);
    if (r.ok && new URL(e.request.url).origin === location.origin) c.put(e.request, r.clone());
    return r;
  })());
});
