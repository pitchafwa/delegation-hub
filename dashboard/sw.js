/* Delegation home-screen app: network first, last good copy when offline.
   Every same-site page and data file is fetched fresh when there is signal (so the plan is never stale), and the copy is kept; with no signal, or if the
   network takes longer than 6 seconds, the last copy is shown instead. Live data (raw.githubusercontent.com) and GitHub API calls are never cached. */
const CACHE = "delegation-v1";

self.addEventListener("install", e => { self.skipWaiting(); });
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE && k !== "delegation-push").map(k => caches.delete(k)))).then(() => self.clients.claim()));
});

// phone alerts (web push): show it; a tap opens the app, which reads the tapped alert and offers its buttons (push.js)
self.addEventListener("push", e => {
  let m = {};
  try { m = e.data.json(); } catch (err) {}
  e.waitUntil(self.registration.showNotification(m.title || "Delegation", { body: m.body || "", icon: "icon-192.png", data: m }));
});
self.addEventListener("notificationclick", e => {
  e.notification.close();
  e.waitUntil((async () => {
    const cache = await caches.open("delegation-push");
    await cache.put("/push-tapped", new Response(JSON.stringify(e.notification.data || {})));
    const open = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    if (open.length) { await open[0].focus().catch(() => {}); open[0].postMessage("push-tapped"); }
    else await self.clients.openWindow("./#week");
  })());
});

self.addEventListener("fetch", e => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  const sameSite = url.origin === self.location.origin;
  const fonts = url.hostname === "fonts.googleapis.com" || url.hostname === "fonts.gstatic.com";
  if (!sameSite && !fonts) return;                       // live data, GitHub API, ESPN images: always straight from the network
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const key = sameSite ? url.origin + url.pathname : req.url;   // ignore cache-busting query strings
    try {
      const net = await Promise.race([fetch(req), new Promise((_, rej) => setTimeout(() => rej(new Error("slow")), 6000))]);
      if (net && net.ok) cache.put(key, net.clone());
      return net;
    } catch (err) {
      const hit = await cache.match(key);
      if (hit) return hit;
      if (req.mode === "navigate") { const home = await cache.match(url.origin + url.pathname.replace(/[^/]*$/, "") + "index.html"); if (home) return home; }
      throw err;
    }
  })());
});
