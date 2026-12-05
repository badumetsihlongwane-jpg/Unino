// Unibo PWA Service Worker — Offline-first app shell, 360° tour/buildings/timetable cache & persistent avatar cache
const SW_SHELL_CACHE = 'unibo-shell-v16';
const SW_ASSET_CACHE = 'unibo-assets-v3';
const SW_AVATAR_CACHE = 'unibo-avatars-v1';
const MAX_AVATAR_CACHE_ENTRIES = 180;

const PRECACHE_URLS = [
  './',
  './index.html',
  './manifest.json',
  './new_logo.png',
  './unino-icon.png',
  './favicon.png',
  './css/styles.css?v=83',
  './css/unibo-redesign.css?v=16',
  './js/firebase-config.js?v=71',
  './js/launch-showcase.js?v=2',
  './js/app.js?v=106',
  './NWUCAMP.geojson',
  './data/campus360_default_config.json',
  './data/approved_residences.json',
  './data/nwu_timetable_weekly.json',
  './data/nwu_courses_quick_suggest.json',
  './assets/tour360/library_aerial_preview.webp',
  './assets/tour360/main_gate_preview.webp',
  './assets/tour360/north_east_aerial_preview.webp',
  './assets/tour360/north_west_aerial_preview.webp',
  './assets/tour360/north_eastern_overview_preview.webp',
  './assets/tour360/north_eastern_high_preview.webp'
];

function isAvatarImageUrl(url) {
  const href = url.href || '';
  if (url.hostname.endsWith('.blob.core.windows.net') && url.pathname.startsWith('/profile-pictures/')) return true;
  if (url.hostname.endsWith('.appwrite.run') && (url.pathname.startsWith('/avatar/') || url.pathname.startsWith('/profile-picture/'))) return true;
  if (url.hostname.includes('app-media.badumetsihlongwane.workers.dev') && /\/profile\//i.test(url.pathname)) return true;
  if (/\/storage\/buckets\/6b06c81b00165508f719\/files\//i.test(href)) return true;
  return false;
}

function isCacheableCdnAsset(url) {
  return (
    url.hostname === 'www.gstatic.com' ||
    url.hostname === 'unpkg.com' ||
    url.hostname === 'cdn.jsdelivr.net' ||
    url.hostname === 'cdnjs.cloudflare.com' ||
    url.hostname === 'fonts.googleapis.com' ||
    url.hostname === 'fonts.gstatic.com'
  );
}

function isHeavyStaticCampusAsset(url) {
  if (url.origin !== self.location.origin) return false;
  return (
    url.pathname.includes('/assets/tour360/') ||
    url.pathname.endsWith('.geojson') ||
    url.pathname.includes('/data/') ||
    /\.(png|jpg|jpeg|webp|svg|ico|woff2?)$/i.test(url.pathname)
  );
}

async function trimCache(cacheName, maxEntries) {
  try {
    const cache = await caches.open(cacheName);
    const keys = await cache.keys();
    if (keys.length <= maxEntries) return;
    const excess = keys.length - maxEntries;
    await Promise.all(keys.slice(0, excess).map(k => cache.delete(k)));
  } catch (_) {}
}

self.addEventListener('install', event => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(SW_SHELL_CACHE).then(cache =>
      Promise.allSettled(
        PRECACHE_URLS.map(u =>
          fetch(u, { cache: 'reload' }).then(resp => {
            if (resp && resp.ok) return cache.put(u, resp);
          }).catch(() => {})
        )
      )
    )
  );
});

self.addEventListener('activate', event => {
  const keep = new Set([SW_SHELL_CACHE, SW_ASSET_CACHE, SW_AVATAR_CACHE]);
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => !keep.has(k)).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const req = event.request;
  // Never intercept non-GET or HTTP byte-range requests (critical for HTML5 video streaming)
  if (req.method !== 'GET' || req.headers.has('range')) return;

  let url;
  try {
    url = new URL(req.url);
  } catch (_) {
    return;
  }

  // 1. Profile pictures (Azure Blob SAS / Appwrite proxy / legacy R2): Cache-First so avatars load in 0ms
  //    and never re-download unless the user uploads a new profile picture (new versioned URL).
  if (isAvatarImageUrl(url)) {
    event.respondWith(
      caches.open(SW_AVATAR_CACHE).then(async cache => {
        const hit = await cache.match(req);
        if (hit) return hit;
        const resp = await fetch(req);
        if (resp && (resp.ok || resp.type === 'opaque')) {
          cache.put(req, resp.clone()).then(() => trimCache(SW_AVATAR_CACHE, MAX_AVATAR_CACHE_ENTRIES)).catch(() => {});
        }
        return resp;
      }).catch(() => caches.match(req))
    );
    return;
  }

  // 2. External CDN libraries & fonts (Firebase SDK, Leaflet, MapLibre, Fonts): Cache-First + background refresh
  if (isCacheableCdnAsset(url)) {
    event.respondWith(
      caches.open(SW_ASSET_CACHE).then(async cache => {
        const hit = await cache.match(req);
        const networkPromise = fetch(req).then(resp => {
          if (resp && (resp.ok || resp.type === 'opaque')) {
            cache.put(req, resp.clone()).catch(() => {});
          }
          return resp;
        }).catch(() => null);
        if (hit) return hit;
        const fresh = await networkPromise;
        return fresh || new Response('', { status: 504 });
      })
    );
    return;
  }

  // Never intercept other cross-origin APIs (Firestore, Firebase Auth, Appwrite bridge APIs, R2 uploads, map tiles)
  if (url.origin !== self.location.origin) return;

  // 3. Static local campus assets (360° WebPs, NWUCAMP.geojson, residences/timetable JSON, icons): Cache-First + background refresh
  if (isHeavyStaticCampusAsset(url)) {
    event.respondWith(
      caches.open(SW_SHELL_CACHE).then(async cache => {
        const hit = await cache.match(req, { ignoreSearch: false }) || await cache.match(url.pathname);
        const net = fetch(req).then(resp => {
          if (resp && resp.ok) cache.put(req, resp.clone()).catch(() => {});
          return resp;
        }).catch(() => null);
        if (hit) return hit;
        const fresh = await net;
        return fresh || new Response('', { status: 504 });
      })
    );
    return;
  }

  // 4. HTML navigations (index.html, landlord.html, verify.html): Network-First so deploys take effect immediately,
  //    falling back to cache when offline or slow.
  if (req.mode === 'navigate') {
    event.respondWith(
      caches.open(SW_SHELL_CACHE).then(async cache => {
        try {
          const fresh = await fetch(req);
          if (fresh && fresh.ok) {
            cache.put(req, fresh.clone()).catch(() => {});
            return fresh;
          }
        } catch (_) {}
        const exactCached = await cache.match(req);
        if (exactCached) return exactCached;
        if (url.pathname === '/' || url.pathname.endsWith('/index.html')) {
          return (await cache.match('./index.html')) || (await cache.match('./')) || new Response('Offline', { status: 503 });
        }
        return new Response('Offline', { status: 503 });
      })
    );
    return;
  }

  // 5. Versioned app shell assets (js/*, css/*): Stale-While-Revalidate so app boots instantly
  //    even offline or on flaky campus Wi-Fi, while staying fresh in the background.
  event.respondWith(
    caches.open(SW_SHELL_CACHE).then(async cache => {
      const cached = await cache.match(req);
      const netPromise = fetch(req).then(resp => {
        if (resp && resp.ok) cache.put(req, resp.clone()).catch(() => {});
        return resp;
      }).catch(() => null);

      if (cached) {
        event.waitUntil(netPromise);
        return cached;
      }
      const fresh = await netPromise;
      if (fresh) return fresh;
      return new Response('', { status: 504 });
    })
  );
});

// Ready for iOS 16.4+ & desktop Web Push notifications
self.addEventListener('push', event => {
  let payload = {};
  try {
    payload = event.data ? event.data.json() : {};
  } catch (_) {
    payload = { title: 'Unibo', body: event.data ? event.data.text() : 'New campus notification' };
  }
  const title = payload.title || 'Unibo';
  const options = {
    body: payload.body || 'You have a new campus update',
    icon: payload.senderPhoto || '/unino-icon.png',
    badge: '/favicon.png',
    data: payload.data || {}
  };
  event.waitUntil(self.registration.showNotification(title, options));
});

self.addEventListener('notificationclick', event => {
  const extra = (event.notification && event.notification.data && typeof event.notification.data === 'object')
    ? event.notification.data
    : {};
  event.notification.close();
  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then(clientList => {
      for (const client of clientList) {
        if ('focus' in client) {
          try { client.postMessage({ type: 'UNIBO_NOTIFICATION_OPEN', extra }); } catch (_) {}
          return client.focus();
        }
      }
      if (self.clients.openWindow) {
        const hasExtra = Object.keys(extra).length > 0;
        const target = hasExtra ? `/?notif_payload=${encodeURIComponent(JSON.stringify(extra))}` : '/';
        return self.clients.openWindow(target);
      }
    })
  );
});
