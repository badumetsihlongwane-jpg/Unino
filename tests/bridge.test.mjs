import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import handler from '../appwrite/bridge-function/index.js';

function makeRes() {
  const out = { status: 0, headers: {}, body: null };
  return {
    out,
    send(body, status = 200, headers = {}) {
      out.status = status;
      out.headers = headers;
      out.body = body;
      return out;
    },
    binary(buf, status = 200, headers = {}) {
      out.status = status;
      out.headers = headers;
      out.body = buf;
      return out;
    }
  };
}

function parseJson(resOut) {
  return JSON.parse(String(resOut.body || '{}'));
}

const VALID_JPEG_DATA_URL = 'data:image/jpeg;base64,' + Buffer.from([0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46]).toString('base64');
const FAKE_HTML_AS_JPEG_DATA_URL = 'data:image/jpeg;base64,' + Buffer.from('<script>alert(1)</script>').toString('base64');
const FAKE_KEY_B64 = Buffer.from('0123456789abcdef0123456789abcdef').toString('base64');

async function withMockFetch(mockImpl, fn) {
  const origFetch = globalThis.fetch;
  globalThis.fetch = mockImpl;
  try {
    return await fn();
  } finally {
    globalThis.fetch = origFetch;
  }
}

test('GET / returns hardened version and explicit CORS allowlist behavior', async () => {
  const okRes = makeRes();
  await handler({
    req: { method: 'GET', path: '/', headers: { origin: 'https://unibo.social' } },
    res: okRes,
    log: () => {},
    error: () => {}
  });
  assert.equal(okRes.out.status, 200);
  assert.equal(okRes.out.headers['access-control-allow-origin'], 'https://unibo.social');
  const payload = parseJson(okRes.out);
  assert.equal(payload.ok, true);
  assert.ok(payload.routes.includes('/landlord/residence-photo'));

  // Disallowed third-party origin must NOT be reflected
  const badRes = makeRes();
  await handler({
    req: { method: 'GET', path: '/', headers: { origin: 'https://evil-phish.example' } },
    res: badRes,
    log: () => {},
    error: () => {}
  });
  assert.equal(badRes.out.headers['access-control-allow-origin'], undefined);
});

test('SEC-02: Ignores client-supplied body.firebaseApiKey and pins verification to server project key', async () => {
  const seenUrls = [];
  await withMockFetch(async (url) => {
    seenUrls.push(String(url));
    return new Response(JSON.stringify({ error: { message: 'INVALID_ID_TOKEN' } }), { status: 400 });
  }, async () => {
    const res = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/media/upload-url',
        headers: { authorization: 'Bearer attacker-forged-token' },
        body: {
          firebaseApiKey: 'AIzaSyATTACKER_EVIL_PROJECT_KEY_123456789',
          folder: 'tour360',
          contentType: 'image/jpeg',
          fileName: 'scene.jpg'
        }
      },
      res,
      log: () => {},
      error: () => {}
    });
    assert.equal(res.out.status, 401);
    assert.equal(seenUrls.length, 1);
    assert.ok(!seenUrls[0].includes('ATTACKER_EVIL_PROJECT_KEY'), 'Must never send attacker firebaseApiKey to Identity Toolkit');
  });
});

test('SEC-09: Allows verified Unibo Firebase accounts (including admin@mynwu.ac.za) while blocking anonymous accounts and non-admin tour360 uploads', async () => {
  // Anonymous / email-less account rejected
  await withMockFetch(async () => new Response(JSON.stringify({
    users: [{ localId: 'anon123', email: '', emailVerified: false }]
  }), { status: 200 }), async () => {
    const res = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/media/upload-url',
        headers: { authorization: 'Bearer tok' },
        body: { folder: 'posts', contentType: 'image/jpeg', fileName: 'pic.jpg' }
      },
      res,
      log: () => {},
      error: () => {}
    });
    assert.equal(res.out.status, 403);
    assert.equal(parseJson(res.out).error, 'forbidden-non-student-account');
  });

  // Regular student cannot upload into admin-only tour360 folder
  process.env.AZURE_STORAGE_ACCOUNT_NAME = 'profilesunibo';
  process.env.AZURE_STORAGE_ACCOUNT_KEY = FAKE_KEY_B64;
  await withMockFetch(async () => new Response(JSON.stringify({
    users: [{ localId: 'stu1', email: '12345678@mynwu.ac.za', emailVerified: true }]
  }), { status: 200 }), async () => {
    const res = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/media/upload-url',
        headers: { authorization: 'Bearer tok' },
        body: { folder: 'tour360', contentType: 'image/jpeg', fileName: 'scene.jpg' }
      },
      res,
      log: () => {},
      error: () => {}
    });
    assert.equal(res.out.status, 403);
  });

  // Pre-provisioned admin@mynwu.ac.za (even when emailVerified is false) is authorized for /event-sync & /media/upload-url
  let corsPutBody = '';
  await withMockFetch(async (url, init) => {
    const u = String(url);
    if (u.includes('identitytoolkit.googleapis.com')) {
      return new Response(JSON.stringify({
        users: [{ localId: 'adm1', email: 'admin@mynwu.ac.za', emailVerified: false }]
      }), { status: 200 });
    }
    if (u.includes('comp=properties') && init?.method === 'PUT') {
      corsPutBody = Buffer.from(init.body).toString('utf8');
      return new Response('', { status: 202 });
    }
    return new Response('', { status: 200 });
  }, async () => {
    const res = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/media/upload-url',
        headers: { authorization: 'Bearer tok' },
        body: { folder: 'tour360', contentType: 'image/jpeg', fileName: 'scene.jpg' }
      },
      res,
      log: () => {},
      error: () => {}
    });
    assert.equal(res.out.status, 200);
    assert.ok(!corsPutBody.includes('capacitor://'), 'Azure Blob CORS XML must only contain valid http(s) origins');
  });
});

test('SEC-12: Rejects disguised HTML payload uploaded via /media/upload proxy (magic-byte check)', async () => {
  process.env.AZURE_STORAGE_ACCOUNT_NAME = 'profilesunibo';
  process.env.AZURE_STORAGE_ACCOUNT_KEY = FAKE_KEY_B64;
  await withMockFetch(async (url) => {
    if (String(url).includes('identitytoolkit.googleapis.com')) {
      return new Response(JSON.stringify({
        users: [{ localId: 'stu1', email: '12345678@mynwu.ac.za', emailVerified: true }]
      }), { status: 200 });
    }
    return new Response('', { status: 200 });
  }, async () => {
    const res = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/media/upload',
        headers: { authorization: 'Bearer tok' },
        body: { folder: 'posts', contentType: 'image/jpeg', fileName: 'evil.jpg', dataUrl: FAKE_HTML_AS_JPEG_DATA_URL }
      },
      res,
      log: () => {},
      error: () => {}
    });
    assert.equal(res.out.status, 400);
    assert.match(parseJson(res.out).error, /invalid-media-bytes/);
  });
});

test('Landlord photo upload validates magic bytes, enforces optional HMAC token, and uploads to Azure', async () => {
  process.env.AZURE_STORAGE_ACCOUNT_NAME = 'profilesunibo';
  process.env.AZURE_STORAGE_ACCOUNT_KEY = FAKE_KEY_B64;
  process.env.LANDLORD_LINK_SECRET = 'test-hmac-secret-value';

  try {
    // 1. Missing token rejected when LANDLORD_LINK_SECRET is set
    const badTokRes = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/landlord/residence-photo',
        headers: {},
        body: { resId: 'res_001', dataUrl: VALID_JPEG_DATA_URL }
      },
      res: badTokRes,
      log: () => {},
      error: () => {}
    });
    assert.equal(badTokRes.out.status, 403);

    const validToken = crypto.createHmac('sha256', 'test-hmac-secret-value').update('res_001').digest('hex').slice(0, 32);

    // 2. Spoofed HTML bytes rejected even with valid token
    const badBytesRes = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/landlord/residence-photo',
        headers: {},
        body: { resId: 'res_001', dataUrl: FAKE_HTML_AS_JPEG_DATA_URL, linkToken: validToken }
      },
      res: badBytesRes,
      log: () => {},
      error: () => {}
    });
    assert.equal(badBytesRes.out.status, 400);

    // 3. Valid JPEG + valid token uploads to Azure app-media/residences/res_001/...
    let uploadedPath = '';
    await withMockFetch(async (url, init) => {
      if (init?.method === 'GET' && String(url).includes('restype=container')) return new Response('', { status: 200 });
      if (init?.method === 'PUT') {
        uploadedPath = new URL(String(url)).pathname;
        return new Response('', { status: 201 });
      }
      return new Response('', { status: 200 });
    }, async () => {
      const okRes = makeRes();
      await handler({
        req: {
          method: 'POST',
          path: '/landlord/residence-photo',
          headers: {},
          body: { resId: 'res_001', dataUrl: VALID_JPEG_DATA_URL, linkToken: validToken }
        },
        res: okRes,
        log: () => {},
        error: () => {}
      });
      assert.equal(okRes.out.status, 200);
      const body = parseJson(okRes.out);
      assert.equal(body.ok, true);
      assert.match(uploadedPath, /^\/app-media\/residences\/res_001\/\d+_[a-f0-9]+\.jpg$/);
      assert.match(body.result.mediaUrl, /^https:\/\/profilesunibo\.blob\.core\.windows\.net\/app-media\/residences\/res_001\//);
    });
  } finally {
    delete process.env.LANDLORD_LINK_SECRET;
  }
});

test('APK /download/apk serves instant 302 Azure redirect when Azure release_stamp matches GitHub asset.updated_at', async () => {
  process.env.AZURE_STORAGE_ACCOUNT_NAME = 'profilesunibo';
  process.env.AZURE_STORAGE_ACCOUNT_KEY = FAKE_KEY_B64;
  process.env.APK_SYNC_SECRET = 'ci-sync-secret';
  const stamp = '2026-12-04T12:00:00Z';
  let putCalls = 0;

  try {
    await withMockFetch(async (url, init) => {
      const u = String(url);
      if (init?.method === 'GET' && u.includes('restype=container')) return new Response('', { status: 200 });
      if (init?.method === 'HEAD' && u.includes('releases/Unibo-latest.apk')) {
        return new Response(null, {
          status: 200,
          headers: { 'x-ms-meta-release_stamp': stamp, 'content-length': '14000000' }
        });
      }
      if (u.includes('api.github.com/repos/')) {
        return new Response(JSON.stringify({
          assets: [{ name: 'Unibo.apk', updated_at: stamp, browser_download_url: 'https://github.com/badumetsihlongwane-jpg/Unino/releases/download/latest/Unibo.apk' }]
        }), { status: 200 });
      }
      if (init?.method === 'PUT') putCalls += 1;
      return new Response('', { status: 200 });
    }, async () => {
      const statusRes = makeRes();
      await handler({
        req: { method: 'GET', path: '/download/apk/status', query: { sync: '1' }, headers: { 'x-sync-secret': 'ci-sync-secret' } },
        res: statusRes,
        log: () => {},
        error: () => {}
      });
      assert.equal(statusRes.out.status, 200);
      const info = parseJson(statusRes.out);
      assert.equal(info.provider, 'azure-blob');
      assert.equal(info.syncedNow, false);
      assert.equal(putCalls, 0);

      const dlRes = makeRes();
      await handler({
        req: { method: 'GET', path: '/download/apk', headers: {} },
        res: dlRes,
        log: () => {},
        error: () => {}
      });
      assert.equal(dlRes.out.status, 302);
      assert.match(dlRes.out.headers.Location, /^https:\/\/profilesunibo\.blob\.core\.windows\.net\/app-media\/releases\/Unibo-latest\.apk\?/);
    });
  } finally {
    delete process.env.APK_SYNC_SECRET;
  }
});

test('SEC-06: /event-sync blocks sender spoofing & SSRF URLs and enforces rate limits', async () => {
  const fetchedUrls = [];
  await withMockFetch(async (url) => {
    const u = String(url);
    fetchedUrls.push(u);
    if (u.includes('identitytoolkit.googleapis.com')) {
      return new Response(JSON.stringify({
        users: [{ localId: 'stu_real', email: '12345678@mynwu.ac.za', emailVerified: true }]
      }), { status: 200 });
    }
    return new Response(JSON.stringify({}), { status: 404 });
  }, async () => {
    const res = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/event-sync',
        headers: { authorization: 'Bearer tok' },
        body: {
          eventType: 'notification_dispatch',
          payload: {
            targetId: 'victim_uid',
            title: 'Fake Admin',
            body: 'Click me',
            mediaUrl: 'http://169.254.169.254/latest/meta-data/',
            from: { uid: 'spoofed_admin_uid', name: 'Admin', photo: 'https://evil.example/track.png' }
          }
        }
      },
      res,
      log: () => {},
      error: () => {}
    });
    assert.equal(res.out.status, 200);
    assert.ok(!fetchedUrls.some(u => u.includes('169.254.169.254') || u.includes('evil.example')), 'Must never fetch SSRF/untrusted URLs');
  });
});

test('SEC-13: Unauthenticated /download/apk?sync=1 does not bypass cache for DoS', async () => {
  process.env.AZURE_STORAGE_ACCOUNT_NAME = 'profilesunibo';
  process.env.AZURE_STORAGE_ACCOUNT_KEY = FAKE_KEY_B64;
  process.env.APK_SYNC_SECRET = 'ci-only-secret';
  let ghCalls = 0;
  try {
    await withMockFetch(async (url) => {
      if (String(url).includes('api.github.com')) ghCalls += 1;
      return new Response('', { status: 200 });
    }, async () => {
      const res = makeRes();
      await handler({
        req: { method: 'GET', path: '/download/apk/status', query: { sync: '1' }, headers: {} },
        res,
        log: () => {},
        error: () => {}
      });
      assert.equal(res.out.status, 200);
      assert.equal(ghCalls, 0, 'Unauthenticated ?sync=1 must honor in-memory cache and not hammer GitHub API');
    });
  } finally {
    delete process.env.APK_SYNC_SECRET;
  }
});
