// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Service worker for a phone on the anywhere address (spec 211). Registered
// only there (https), never in the computer's own window.
//
// 1. Notifications: the computer sends web push encrypted to this phone's
//    keys; the browser decrypts it and hands us {title, body, data}. A tap
//    opens that project (and session).
// 2. The app shell: when the computer is asleep the relay closes the
//    connection, so a fresh load would show the browser's own error page.
//    The last good page and its assets are kept, the page loads from them, and
//    it then says "Your computer is not connected" and recovers by itself.
//    The page is always tried on the network first, so an update shows up on
//    the next load the computer answers. Nothing else (the API, the event
//    socket, uploads) is ever touched here.

const SHELL_CACHE = "orbital-shell-v1";
const ASSET_CACHE = "orbital-assets-v1";
const SHELL_KEY = "/";

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((names) =>
        Promise.all(
          names
            .filter((n) => n.startsWith("orbital-") && n !== SHELL_CACHE && n !== ASSET_CACHE)
            .map((n) => caches.delete(n)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

async function pageFromNetwork(request) {
  try {
    const response = await fetch(request);
    if (response.ok && response.type === "basic") {
      const copy = response.clone();
      const text = await copy.text();
      const shell = await caches.open(SHELL_CACHE);
      const previous = await shell.match(SHELL_KEY);
      if (!previous || (await previous.text()) !== text) {
        // A new build: the old assets are no longer referenced.
        await caches.delete(ASSET_CACHE);
        await shell.put(
          SHELL_KEY,
          new Response(text, { headers: { "Content-Type": "text/html; charset=utf-8" } }),
        );
      }
    }
    return response;
  } catch (err) {
    const cached = await caches.match(SHELL_KEY, { cacheName: SHELL_CACHE });
    if (cached) return cached;
    throw err;
  }
}

async function assetCacheFirst(request) {
  const cache = await caches.open(ASSET_CACHE);
  const hit = await cache.match(request);
  if (hit) return hit;
  const response = await fetch(request);
  if (response.ok && response.type === "basic") cache.put(request, response.clone());
  return response;
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (request.mode === "navigate") {
    event.respondWith(pageFromNetwork(request));
    return;
  }
  // Build output (hashed names) and the self-hosted fonts; both are dropped
  // with the old page when a new build arrives.
  if (url.pathname.startsWith("/assets/") || url.pathname.startsWith("/fonts/")) {
    event.respondWith(assetCacheFirst(request));
  }
});

self.addEventListener("push", (event) => {
  if (!event.data) return;

  let data;
  try {
    data = event.data.json();
  } catch {
    data = { title: "Orbital", body: event.data.text() };
  }

  const info = data.data || {};
  const title = data.title || "Orbital";
  const options = {
    body: data.body || "",
    icon: "/icon-192.png",
    badge: "/icon-192.png",
    tag: info.project_id || "general",
    renotify: true,
    data: info,
  };

  event.waitUntil(self.registration.showNotification(title, options));
});

function targetUrl(info) {
  if (!info || !info.project_id) return "/";
  const params = new URLSearchParams({ project: info.project_id });
  if (info.session_id) params.set("session", info.session_id);
  return "/?" + params.toString();
}

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const info = event.notification.data || {};

  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((windowClients) => {
      for (const client of windowClients) {
        if (new URL(client.url).origin === self.location.origin) {
          client.postMessage({
            type: "navigate",
            projectId: info.project_id,
            sessionId: info.session_id,
          });
          return client.focus();
        }
      }
      return self.clients.openWindow(targetUrl(info));
    }),
  );
});
