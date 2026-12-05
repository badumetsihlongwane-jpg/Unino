import crypto from 'node:crypto';
import {
  Client,
  Databases,
  ID,
  Messaging,
  MessagingProviderType,
  Query,
  Users
} from 'node-appwrite';
import { loadRankingConfig } from './feed-ranking-config.js';
import { rankFeed } from './feed-ranking-engine.js';
import {
  createAppwriteImpressionStore,
  getFeedDatabaseConfig,
  loadExposureContextForRanking,
  recordImpressionBatch
} from './feed-impressions.js';
import { feedTelemetry } from './feed-telemetry.js';

const JSON_HEADERS = { 'content-type': 'application/json; charset=utf-8' };
const FUNCTION_VERSION = '2026-12-05-feed-ranker-v21';
const GITHUB_APK_RELEASE_API = 'https://api.github.com/repos/badumetsihlongwane-jpg/Unino/releases/tags/latest';
const GITHUB_APK_DIRECT_URL = 'https://github.com/badumetsihlongwane-jpg/Unino/releases/latest/download/Unibo.apk';
const AZURE_APK_BLOB_NAME = 'releases/Unibo-latest.apk';
let _apkMetaCache = { checkedAt: 0, assetUpdatedAt: '', azureAssetStamp: '', azureSize: 0 };
const DEFAULT_PUSH_PROVIDER_ID = '69dd5e4600355126b5b0';
const DEFAULT_AVATAR_BUCKET_ID = '6b06c81b00165508f719';
const DEFAULT_BRIDGE_PUBLIC_URL = 'https://69dd474c000ed9db9d03.fra.appwrite.run';
const DEFAULT_AZURE_PROFILE_CONTAINER = 'profile-pictures';
const DEFAULT_AZURE_MEDIA_CONTAINER = 'app-media';
const AZURE_BLOB_API_VERSION = '2023-11-03';
const MAX_PROFILE_IMAGE_BYTES = 2 * 1024 * 1024;
const MAX_LANDLORD_IMAGE_BYTES = 3 * 1024 * 1024;
const MAX_MEDIA_PROXY_BYTES = 4 * 1024 * 1024;
const MAX_PUSH_TARGETS_PER_USER = 5;
const ADMIN_EMAIL = 'admin@mynwu.ac.za';
const STUDENT_EMAIL_RE = /^\d{7,8}@mynwu\.ac\.za$/i;
const ALLOWED_ORIGINS_DEFAULT = [
  'https://unibo.social',
  'https://www.unibo.social',
  'https://unino-b215f.web.app',
  'https://unino-b215f.firebaseapp.com',
  'https://badumetsihlongwane-jpg.github.io',
  'https://localhost',
  'http://localhost',
  'capacitor://localhost',
  'http://localhost:5173',
  'http://127.0.0.1:5173',
  'http://localhost:8080',
  'http://127.0.0.1:8080',
  'http://localhost:3000'
];
const _rateBuckets = new Map();
const ALLOWED_MEDIA_FOLDERS = new Set([
  'posts', 'images', 'videos', 'stories', 'comments', 'events',
  'listings', 'group-covers', 'voice', 'chat-images', 'residences', 'tour360', 'general'
]);
const _schemaCache = new Map();
const _avatarRefCache = new Map();
let _avatarBucketEnsured = false;
const _azureContainersEnsured = new Set();
let _azureMediaCorsEnsured = false;

function getAllowedOrigins() {
  const extra = String(process.env.ALLOWED_ORIGINS || '')
    .split(',')
    .map(s => s.trim())
    .filter(Boolean);
  return new Set([...ALLOWED_ORIGINS_DEFAULT, ...extra]);
}

function corsHeaders(req) {
  const origin = String(req?.headers?.origin || req?.headers?.Origin || '').trim();
  const allowed = getAllowedOrigins();
  const base = {
    'access-control-allow-methods': 'GET,POST,DELETE,OPTIONS',
    'access-control-allow-headers': 'Content-Type, Authorization, X-Requested-With, X-Sync-Secret, X-Landlord-Token',
    'access-control-max-age': '86400',
    vary: 'Origin'
  };
  if (origin && allowed.has(origin)) {
    return { 'access-control-allow-origin': origin, ...base };
  }
  if (!origin) {
    return { 'access-control-allow-origin': 'https://unibo.social', ...base };
  }
  return base;
}

function checkRateLimit(bucketKey, maxHits, windowMs) {
  const now = Date.now();
  const arr = (_rateBuckets.get(bucketKey) || []).filter(ts => now - ts < windowMs);
  if (arr.length >= maxHits) {
    _rateBuckets.set(bucketKey, arr);
    return false;
  }
  arr.push(now);
  _rateBuckets.set(bucketKey, arr);
  if (_rateBuckets.size > 2000) {
    const oldestKey = _rateBuckets.keys().next().value;
    if (oldestKey) _rateBuckets.delete(oldestKey);
  }
  return true;
}

function isAdminAuth(auth) {
  // admin@mynwu.ac.za is a pre-provisioned Firebase Auth account in unino-b215f (not an Outlook inbox);
  // token signature & project ownership are already verified server-side via verifyFirebaseToken().
  return Boolean(auth?.uid) && String(auth?.email || '').trim().toLowerCase() === ADMIN_EMAIL;
}

function isAuthorizedUniboAccount(auth) {
  // Every caller here has already passed verifyFirebaseToken() pinned to the unino-b215f Firebase project.
  // Allow all real (non-anonymous) Unibo Firebase accounts, including admin@mynwu.ac.za, students, and manually-verified accounts.
  if (!auth?.uid) return false;
  if (isAdminAuth(auth)) return true;
  const email = String(auth?.email || '').trim();
  return email.includes('@');
}

function verifyLandlordLinkToken(resId = '', token = '') {
  const secret = String(process.env.LANDLORD_LINK_SECRET || '').trim();
  if (!secret) return true; // Backwards-compatible until LANDLORD_LINK_SECRET is configured
  const provided = String(token || '').trim();
  if (!provided) return false;
  const expected = crypto.createHmac('sha256', secret).update(String(resId)).digest('hex').slice(0, 32);
  const a = Buffer.from(provided, 'utf8');
  const b = Buffer.from(expected, 'utf8');
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

function json(req, res, status, payload) {
  return res.send(JSON.stringify(payload), status, {
    ...JSON_HEADERS,
    ...corsHeaders(req)
  });
}

function routePath(req) {
  const raw = req.path || req.url || '/';
  try {
    const parsed = new URL(raw, 'http://localhost');
    return parsed.pathname || '/';
  } catch {
    return raw.split('?')[0] || '/';
  }
}

function extractBearerFromHeaders(headers = {}) {
  const keys = Object.keys(headers || {});
  const direct = headers.authorization || headers.Authorization || headers['x-authorization'] || '';
  if (typeof direct === 'string' && direct.startsWith('Bearer ')) return direct.slice(7);
  for (const key of keys) {
    const value = headers[key];
    if (typeof value === 'string' && value.startsWith('Bearer ')) return value.slice(7);
  }
  return '';
}

const DEFAULT_FIREBASE_WEB_API_KEY = 'AIzaSyClbenDcEzwjAiEO8x8-5atWsrFKrQpdgc';
const DEFAULT_APPWRITE_ENDPOINT = 'https://fra.cloud.appwrite.io/v1';
const DEFAULT_APPWRITE_PROJECT_ID = '69dd43b6002414cdfb70';

function resolveFirebaseApiKey() {
  // SECURITY: Never accept firebaseApiKey from untrusted client request bodies.
  // Always pin token verification to the server-configured Firebase project (`unino-b215f`).
  const candidate = String(process.env.FIREBASE_WEB_API_KEY || '').trim();
  if (candidate && !candidate.startsWith('http') && candidate.length > 20) {
    return candidate;
  }
  return DEFAULT_FIREBASE_WEB_API_KEY;
}

async function verifyFirebaseToken(idToken) {
  const firebaseApiKey = resolveFirebaseApiKey();
  if (!firebaseApiKey) throw new Error('Missing FIREBASE_WEB_API_KEY');
  const resp = await fetch(`https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=${encodeURIComponent(firebaseApiKey)}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ idToken })
  });
  if (!resp.ok) {
    let reason = '';
    try {
      const payload = await resp.json();
      reason = payload?.error?.message || payload?.error || '';
    } catch {
      reason = (await resp.text().catch(() => '')) || '';
    }
    throw new Error(`Firebase token lookup failed (${resp.status})${reason ? `: ${reason}` : ''}`);
  }
  const data = await resp.json();
  const user = data?.users?.[0];
  if (!user?.localId) throw new Error('Invalid Firebase token');
  return {
    uid: user.localId,
    email: user.email || '',
    emailVerified: Boolean(user.emailVerified)
  };
}

function getAppwriteConfig() {
  let endpoint = String(process.env.APPWRITE_ENDPOINT || process.env.APPWRITE_FUNCTION_API_ENDPOINT || DEFAULT_APPWRITE_ENDPOINT).trim();
  let project = String(process.env.APPWRITE_PROJECT_ID || process.env.APPWRITE_FUNCTION_PROJECT_ID || DEFAULT_APPWRITE_PROJECT_ID).trim();
  // Automatically sanitize legacy paused Sydney project to active Frankfurt project
  if (project === '69b4202c00370d4748d6' || endpoint.includes('syd.cloud.appwrite.io')) {
    endpoint = DEFAULT_APPWRITE_ENDPOINT;
    project = DEFAULT_APPWRITE_PROJECT_ID;
  }
  let key = String(process.env.APPWRITE_API_KEY || process.env.APPWRITE_FUNCTION_API_KEY || '').trim();
  key = key.replace(/^[<"']+|[>"']+$/g, '');
  return { endpoint, project, key };
}

function makeClient() {
  const { endpoint, project, key } = getAppwriteConfig();
  if (!endpoint || !project || !key) throw new Error('Missing Appwrite env (APPWRITE_ENDPOINT / APPWRITE_PROJECT_ID / APPWRITE_API_KEY)');
  const client = new Client().setEndpoint(endpoint).setProject(project).setKey(key);
  return client;
}

function getClientEnv() {
  return getAppwriteConfig();
}

async function fetchSchema(endpoint, project, key, path) {
  const url = `${endpoint.replace(/\/$/, '')}${path}`;
  const resp = await fetch(url, {
    method: 'GET',
    headers: {
      'X-Appwrite-Project': project,
      'X-Appwrite-Key': key,
      'content-type': 'application/json'
    }
  });
  if (!resp.ok) return null;
  return resp.json().catch(() => null);
}

async function getTableSchema(dbId, tableId) {
  const cacheKey = `${dbId}:${tableId}`;
  if (_schemaCache.has(cacheKey)) return _schemaCache.get(cacheKey);

  const { endpoint, project, key } = getClientEnv();
  if (!endpoint || !project || !key) return null;

  // Support both Appwrite Databases API generations.
  const candidates = [
    `/databases/${encodeURIComponent(dbId)}/tables/${encodeURIComponent(tableId)}/columns`,
    `/databases/${encodeURIComponent(dbId)}/collections/${encodeURIComponent(tableId)}/attributes`
  ];

  for (const path of candidates) {
    const data = await fetchSchema(endpoint, project, key, path);
    if (!data) continue;
    const columns = Array.isArray(data?.columns) ? data.columns : [];
    const attributes = Array.isArray(data?.attributes) ? data.attributes : [];
    const fields = columns.length ? columns : attributes;
    if (!fields.length) continue;
    const normalized = fields.map(field => ({
      key: String(field.key || field.$id || '').trim(),
      required: !!field.required,
      type: String(field.type || field.format || 'string').toLowerCase()
    })).filter(field => field.key);
    if (normalized.length) {
      _schemaCache.set(cacheKey, normalized);
      return normalized;
    }
  }

  return null;
}

function defaultForType(type) {
  if (type.includes('int') || type.includes('float') || type.includes('double') || type.includes('number')) return 0;
  if (type.includes('bool')) return false;
  if (type.includes('datetime') || type.includes('date') || type.includes('time')) return new Date().toISOString();
  return '';
}

async function normalizePayloadForTable(dbId, tableId, payload = {}) {
  const schema = await getTableSchema(dbId, tableId);
  if (!schema) return payload;

  const out = {};
  const keys = new Set(schema.map(field => field.key));
  for (const [key, value] of Object.entries(payload || {})) {
    if (!keys.has(key)) continue;
    out[key] = value;
  }

  // Ensure required keys are present when possible.
  for (const field of schema) {
    if (!field.required) continue;
    if (out[field.key] !== undefined && out[field.key] !== null) continue;
    out[field.key] = defaultForType(field.type);
  }

  return out;
}

async function upsertPushTarget({ userId, token, platform }) {
  const dbId = process.env.APPWRITE_DB_ID || '';
  const tableId = process.env.APPWRITE_PUSH_TABLE_ID || '';
  if (!dbId || !tableId) return { skipped: true, reason: 'missing-db-config' };

  const databases = new Databases(makeClient());
  const existing = await dbList(databases, dbId, tableId, [
    Query.equal('userId', userId),
    Query.equal('token', token),
    Query.limit(1)
  ]);
  const existingRows = extractItems(existing);

  if ((existing?.total || 0) > 0 && existingRows.length) {
    const row = existingRows[0];
    await dbUpdate(databases, dbId, tableId, row.$id, {
      platform: platform || 'android',
      updatedAt: new Date().toISOString(),
      active: true
    });
    return { upserted: true, rowId: row.$id, mode: 'update' };
  }

  const created = await dbCreate(databases, dbId, tableId, ID.unique(), {
    userId,
    token,
    platform: platform || 'android',
    active: true,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString()
  });
  return { upserted: true, rowId: created.$id, mode: 'create' };
}

function toAppwriteUserId(firebaseUid = '') {
  // Keep deterministic IDs under Appwrite max length constraints.
  return `f_${String(firebaseUid || '').replace(/[^a-zA-Z0-9_-]/g, '_')}`.slice(0, 36);
}

function buildTargetId(appwriteUserId = '', token = '', platform = 'android', salt = '') {
  // Scope targetId to BOTH user and device token so testing/switching accounts on the same phone never hits Appwrite's global 409 target ID conflict.
  const digest = crypto
    .createHash('sha1')
    .update(`${appwriteUserId}:${platform}:${token}${salt ? ':' + salt : ''}`)
    .digest('hex')
    .slice(0, 24);
  return `pt_${String(platform || 'android').slice(0, 6)}_${digest}`.slice(0, 36);
}

async function ensureMessagingUser(users, appwriteUserId, email = '') {
  try {
    await users.get(appwriteUserId);
    return { ok: true, mode: 'exists', userId: appwriteUserId };
  } catch (e) {
    if (Number(e?.code || 0) !== 404) throw e;
  }

  const normalizedEmail = String(email || '').trim();
  const fallbackEmail = `${appwriteUserId}@push.unino.local`;
  const createEmail = normalizedEmail && normalizedEmail.includes('@') ? normalizedEmail : fallbackEmail;

  try {
    await users.create(appwriteUserId, createEmail);
    return {
      ok: true,
      mode: createEmail === fallbackEmail ? 'created-fallback-email' : 'created',
      userId: appwriteUserId
    };
  } catch (e) {
    // If an older/recreated test account already claimed this email in Appwrite, create with unique fallback email so FCM target registration still succeeds.
    if (Number(e?.code || 0) === 409 && createEmail !== fallbackEmail) {
      try {
        await users.create(appwriteUserId, fallbackEmail);
        return { ok: true, mode: 'created-fallback-email-after-409', userId: appwriteUserId };
      } catch (e2) {
        if (Number(e2?.code || 0) === 409) {
          return { ok: true, mode: 'exists-after-race', userId: appwriteUserId };
        }
        throw e2;
      }
    }
    if (Number(e?.code || 0) === 409) {
      return { ok: true, mode: 'exists-after-race', userId: appwriteUserId };
    }
    throw e;
  }
}

async function ensureUserPushTarget({ firebaseUid, token, platform = 'android', email = '', providerId = '' }) {
  const users = new Users(makeClient());
  const appwriteUserId = toAppwriteUserId(firebaseUid);
  const userEnsure = await ensureMessagingUser(users, appwriteUserId, email);
  if (!userEnsure.ok) return { ok: false, skipped: true, reason: userEnsure.reason, appwriteUserId };

  const resolvedProviderId = String(providerId || process.env.APPWRITE_PUSH_PROVIDER_ID || DEFAULT_PUSH_PROVIDER_ID).trim();

  // Check if this user already has a push target for this exact FCM token
  let existingTargets = [];
  try {
    const list = await users.listTargets(appwriteUserId, [Query.limit(25)]);
    existingTargets = Array.isArray(list?.targets) ? list.targets : [];
  } catch (_) { }

  const alreadyMatching = existingTargets.find(t => String(t?.providerType || '') === 'push' && t.identifier === token);
  let target = alreadyMatching || null;
  let mode = alreadyMatching ? 'exists-verified' : 'create';
  let targetId = alreadyMatching?.$id || buildTargetId(appwriteUserId, token, platform);

  if (alreadyMatching) {
    try {
      target = await users.updateTarget(appwriteUserId, alreadyMatching.$id, token, resolvedProviderId, `unino-${platform}`);
      mode = 'updated-existing';
    } catch (_) {
      target = alreadyMatching;
    }
  } else {
    try {
      target = await users.createTarget(
        appwriteUserId,
        targetId,
        MessagingProviderType.Push,
        token,
        resolvedProviderId,
        `unino-${platform}`
      );
    } catch (e) {
      if (Number(e?.code || 0) === 409) {
        // Retry once with a salted unique targetId instead of silently swallowing a cross-user 409 collision
        targetId = buildTargetId(appwriteUserId, token, platform, String(Date.now()));
        target = await users.createTarget(
          appwriteUserId,
          targetId,
          MessagingProviderType.Push,
          token,
          resolvedProviderId,
          `unino-${platform}`
        );
        mode = 'created-salted';
      } else {
        throw e;
      }
    }
  }

  // Preserve multi-device logins: only prune oldest stale push targets if user exceeds MAX_PUSH_TARGETS_PER_USER
  try {
    const activeId = target?.$id || targetId;
    const otherPushTargets = existingTargets
      .filter(t => String(t?.providerType || '') === 'push' && t.$id !== activeId && t.identifier !== token)
      .sort((a, b) => String(b.$updatedAt || b.$createdAt || '').localeCompare(String(a.$updatedAt || a.$createdAt || '')));
    const staleToPrune = otherPushTargets.slice(Math.max(0, MAX_PUSH_TARGETS_PER_USER - 1));
    for (const t of staleToPrune) {
      await users.deleteTarget(appwriteUserId, t.$id).catch(() => { });
    }
  } catch (_) { }

  return { ok: true, mode, appwriteUserId, targetId: target?.$id || targetId, providerId: resolvedProviderId };
}

async function removeUserPushTarget({ firebaseUid, token = '' }) {
  const users = new Users(makeClient());
  const appwriteUserId = toAppwriteUserId(firebaseUid);
  let removed = 0;
  try {
    const list = await users.listTargets(appwriteUserId, [Query.limit(25)]);
    const targets = Array.isArray(list?.targets) ? list.targets : [];
    for (const t of targets) {
      if (String(t?.providerType || '') !== 'push') continue;
      if (!token || t.identifier === token) {
        await users.deleteTarget(appwriteUserId, t.$id).catch(() => { });
        removed += 1;
      }
    }
    return { ok: true, mode: 'deleted', appwriteUserId, removed };
  } catch (e) {
    if (Number(e?.code || 0) === 404) return { ok: true, mode: 'user-not-found', appwriteUserId, removed: 0 };
    return { ok: false, reason: 'delete-target-failed', detail: String(e?.message || e) };
  }
}

async function listPushTargetsForFirebaseUid(firebaseUid) {
  const users = new Users(makeClient());
  const appwriteUserId = toAppwriteUserId(firebaseUid);
  try {
    const list = await users.listTargets(appwriteUserId, [Query.limit(100)]);
    const targets = Array.isArray(list?.targets) ? list.targets : [];
    const pushTargets = targets.filter(target => String(target?.providerType || '') === 'push');
    return {
      ok: true,
      appwriteUserId,
      targets: pushTargets.map(target => ({ id: target.$id, identifier: target.identifier || '' }))
    };
  } catch (e) {
    if (Number(e?.code || 0) === 404) return { ok: true, appwriteUserId, targets: [] };
    throw e;
  }
}

async function ensureAvatarStorageBucket(endpoint, project, key, bucketId) {
  if (_avatarBucketEnsured) return true;
  const base = endpoint.replace(/\/$/, '');
  const headers = {
    'X-Appwrite-Project': project,
    'X-Appwrite-Key': key,
    'content-type': 'application/json'
  };
  try {
    const check = await fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}`, { method: 'GET', headers });
    if (check.ok) {
      // Best-effort: ensure public read("any") permission so direct Appwrite view URLs never 401 in-app
      try {
        const bucket = await check.json().catch(() => null);
        const perms = Array.isArray(bucket?.$permissions) ? bucket.$permissions : [];
        if (bucket && !perms.includes('read("any")')) {
          await fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}`, {
            method: 'PUT',
            headers,
            body: JSON.stringify({
              name: bucket.name || 'Push Avatars',
              permissions: [...perms, 'read("any")'],
              fileSecurity: false,
              enabled: bucket.enabled !== false,
              maximumFileSize: bucket.maximumFileSize || 1048576,
              allowedFileExtensions: Array.isArray(bucket.allowedFileExtensions) ? bucket.allowedFileExtensions : ['jpg', 'jpeg', 'png', 'webp'],
              compression: bucket.compression || 'none',
              encryption: !!bucket.encryption,
              antivirus: !!bucket.antivirus
            })
          }).catch(() => { });
        }
      } catch (_) { }
      _avatarBucketEnsured = true;
      return true;
    }
    if (check.status === 404) {
      const created = await fetch(`${base}/storage/buckets`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          bucketId,
          name: 'Push Avatars',
          permissions: ['read("any")'],
          fileSecurity: false,
          enabled: true,
          maximumFileSize: 1048576,
          allowedFileExtensions: ['jpg', 'jpeg', 'png', 'webp'],
          compression: 'none',
          encryption: false,
          antivirus: false
        })
      });
      if (created.ok || created.status === 409) {
        _avatarBucketEnsured = true;
        return true;
      }
    }
  } catch (_) { }
  return false;
}

function getBridgePublicBaseUrl(req) {
  const envUrl = String(process.env.APPWRITE_BRIDGE_PUBLIC_URL || '').trim();
  if (envUrl && /^https?:\/\//i.test(envUrl)) return envUrl.replace(/\/+$/, '');
  const host = String(req?.headers?.host || req?.headers?.Host || '').trim();
  if (host && /\.appwrite\.run$/i.test(host)) return `https://${host}`;
  return DEFAULT_BRIDGE_PUBLIC_URL;
}

function extractQueryParam(req, name) {
  if (req?.query && typeof req.query === 'object' && req.query[name]) {
    return String(req.query[name]).trim();
  }
  const rawUrl = String(req?.url || req?.path || '');
  try {
    const parsed = new URL(rawUrl, 'http://localhost');
    const v = parsed.searchParams.get(name);
    if (v) return v.trim();
  } catch { }
  if (req?.queryString) {
    try {
      const sp = new URLSearchParams(String(req.queryString));
      const v = sp.get(name);
      if (v) return v.trim();
    } catch { }
  }
  return '';
}

function extractAppwriteImageRefFromUrl(raw = '') {
  const m = String(raw || '').match(/\/storage\/buckets\/([a-zA-Z0-9_-]+)\/files\/([a-zA-Z0-9_-]+)(?:\/|$)/);
  if (m && m[1] && m[2]) return `${m[1]}:${m[2]}`;
  return '';
}

function resolvePublicAvatarUrl(raw = '', bridgeBase = DEFAULT_BRIDGE_PUBLIC_URL) {
  const safe = sanitizePushPhotoUrl(raw);
  if (!safe) return '';
  const avatarBucketId = String(process.env.APPWRITE_AVATAR_BUCKET_ID || DEFAULT_AVATAR_BUCKET_ID).trim();
  const m = safe.match(/\/storage\/buckets\/([a-zA-Z0-9_-]+)\/files\/([a-zA-Z0-9_-]+)\/(?:view|preview|download)/i);
  if (m && m[1] === avatarBucketId && m[2]) {
    return `${String(bridgeBase || DEFAULT_BRIDGE_PUBLIC_URL).replace(/\/+$/, '')}/avatar/${encodeURIComponent(m[2])}`;
  }
  return safe;
}

async function serveAvatarFromAppwriteStorage(req, res, fileId = '') {
  const cleanId = String(fileId || '').trim();
  if (!/^[a-zA-Z0-9_-]{4,36}$/.test(cleanId)) {
    return json(req, res, 400, { ok: false, error: 'invalid-file-id' });
  }
  const { endpoint, project, key } = getAppwriteConfig();
  if (!endpoint || !project || !key) {
    return json(req, res, 500, { ok: false, error: 'missing-appwrite-config' });
  }
  const bucketId = String(process.env.APPWRITE_AVATAR_BUCKET_ID || DEFAULT_AVATAR_BUCKET_ID).trim();
  const base = endpoint.replace(/\/$/, '');
  try {
    const resp = await fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}/files/${encodeURIComponent(cleanId)}/view`, {
      method: 'GET',
      headers: {
        'X-Appwrite-Project': project,
        'X-Appwrite-Key': key
      }
    });
    if (!resp.ok) {
      return json(req, res, resp.status === 404 ? 404 : 502, { ok: false, error: 'avatar-fetch-failed', status: resp.status });
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    const ct = String(resp.headers.get('content-type') || 'image/jpeg').split(';')[0].trim() || 'image/jpeg';
    const headers = {
      'content-type': ct,
      'cache-control': 'public, max-age=86400',
      ...corsHeaders(req)
    };
    if (typeof res.binary === 'function') {
      return res.binary(buf, 200, headers);
    }
    return res.send(buf, 200, headers);
  } catch (e) {
    return json(req, res, 502, { ok: false, error: 'avatar-proxy-error', detail: String(e?.message || e).slice(0, 120) });
  }
}

// ─── Azure Blob Storage — Profile Pictures ───────────────────────────────────

function parseAzureConnectionString(connStr = '') {
  const out = {};
  for (const part of String(connStr || '').split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const k = part.slice(0, idx).trim();
    const v = part.slice(idx + 1).trim();
    if (k && v) out[k] = v;
  }
  return out;
}

function getAzureBlobConfig() {
  const parsed = parseAzureConnectionString(process.env.AZURE_STORAGE_CONNECTION_STRING || '');
  const accountName = String(parsed.AccountName || process.env.AZURE_STORAGE_ACCOUNT_NAME || '').trim();
  const accountKey = String(parsed.AccountKey || process.env.AZURE_STORAGE_ACCOUNT_KEY || '').trim();
  const endpointSuffix = String(parsed.EndpointSuffix || process.env.AZURE_STORAGE_ENDPOINT_SUFFIX || 'core.windows.net').trim();
  const container = String(process.env.AZURE_STORAGE_CONTAINER || DEFAULT_AZURE_PROFILE_CONTAINER).trim().toLowerCase() || DEFAULT_AZURE_PROFILE_CONTAINER;
  const mediaContainer = String(process.env.AZURE_MEDIA_CONTAINER || DEFAULT_AZURE_MEDIA_CONTAINER).trim().toLowerCase() || DEFAULT_AZURE_MEDIA_CONTAINER;
  return {
    ready: Boolean(accountName && accountKey),
    accountName,
    accountKey,
    endpointSuffix,
    container,
    mediaContainer,
    blobHost: accountName ? `https://${accountName}.blob.${endpointSuffix}` : ''
  };
}

function signAzureSharedKey(cfg, method, pathAndQuery, headers = {}, contentLength = '') {
  const keyBuf = Buffer.from(cfg.accountKey, 'base64');
  const xmsDate = new Date().toUTCString();
  const hdrs = {
    'x-ms-date': xmsDate,
    'x-ms-version': AZURE_BLOB_API_VERSION,
    ...headers
  };
  const canonHeaders = Object.keys(hdrs)
    .filter(k => k.toLowerCase().startsWith('x-ms-'))
    .map(k => [k.toLowerCase(), String(hdrs[k]).trim()])
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([k, v]) => `${k}:${v}\n`)
    .join('');

  const parsedUrl = new URL(`${cfg.blobHost}${pathAndQuery}`);
  const params = Array.from(parsedUrl.searchParams.entries())
    .map(([k, v]) => [k.toLowerCase(), v])
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([k, v]) => `\n${k}:${v}`)
    .join('');
  const canonResource = `/${cfg.accountName}${parsedUrl.pathname}${params}`;
  const ct = hdrs['Content-Type'] || hdrs['content-type'] || '';
  const cl = (contentLength === 0 || contentLength === '0' || contentLength === '') ? '' : String(contentLength);
  const stringToSign = `${method.toUpperCase()}\n\n\n${cl}\n\n${ct}\n\n\n\n\n\n\n${canonHeaders}${canonResource}`;
  const sig = crypto.createHmac('sha256', keyBuf).update(stringToSign, 'utf8').digest('base64');
  return { ...hdrs, Authorization: `SharedKey ${cfg.accountName}:${sig}` };
}

function generateAzureBlobSasUrl(cfg, containerName, blobName, { permissions = 'r', ttlSeconds = 5 * 365 * 24 * 3600 } = {}) {
  const keyBuf = Buffer.from(cfg.accountKey, 'base64');
  const sv = AZURE_BLOB_API_VERSION;
  const sp = permissions;
  const st = new Date(Date.now() - 5 * 60 * 1000).toISOString().replace(/\.\d{3}Z$/, 'Z');
  const se = new Date(Date.now() + ttlSeconds * 1000).toISOString().replace(/\.\d{3}Z$/, 'Z');
  const spr = 'https';
  const sr = 'b';
  const canonicalizedResource = `/blob/${cfg.accountName}/${containerName}/${blobName}`;
  const stringToSign = [
    sp, st, se, canonicalizedResource,
    '', '', spr, sv, sr, '', '', '', '', '', '', ''
  ].join('\n');
  const sig = crypto.createHmac('sha256', keyBuf).update(stringToSign, 'utf8').digest('base64');
  const qs = new URLSearchParams({ sv, st, se, sr, sp, spr, sig }).toString();
  return `${cfg.blobHost}/${containerName}/${blobName}?${qs}`;
}

function generateAzureBlobReadSasUrl(cfg, blobName, years = 5) {
  return generateAzureBlobSasUrl(cfg, cfg.container, blobName, {
    permissions: 'r',
    ttlSeconds: years * 365 * 24 * 3600
  });
}

function sanitizeAzureUid(uid = '') {
  return String(uid || '').replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 64);
}

function validateProfileImageDataUrl(dataUrl = '', maxBytes = MAX_PROFILE_IMAGE_BYTES) {
  const raw = String(dataUrl || '').trim();
  const m = raw.match(/^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\s]+)$/i);
  if (!m) throw new Error('invalid-image-format: only JPEG, PNG, and WebP images are supported');
  const declaredMime = m[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : m[1].toLowerCase();
  const buf = Buffer.from(m[2].replace(/\s+/g, ''), 'base64');
  if (!buf.length) throw new Error('empty-image');
  if (buf.length > maxBytes) throw new Error(`image-too-large: max ${Math.round(maxBytes / (1024 * 1024))}MB after compression`);

  // Verify magic bytes so disguised/corrupt payloads are rejected server-side
  const isJpeg = buf.length >= 3 && buf[0] === 0xFF && buf[1] === 0xD8 && buf[2] === 0xFF;
  const isPng = buf.length >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4E && buf[3] === 0x47;
  const isWebp = buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP';

  if (isJpeg) return { buf, mime: 'image/jpeg', ext: 'jpg' };
  if (isPng) return { buf, mime: 'image/png', ext: 'png' };
  if (isWebp) return { buf, mime: 'image/webp', ext: 'webp' };
  throw new Error(`invalid-image-bytes: file signature does not match ${declaredMime}`);
}

function validateMediaBufferSignature(buf, spec) {
  if (!buf || !buf.length) throw new Error('empty-media-payload');
  if (spec.kind === 'image') {
    const isJpeg = buf.length >= 3 && buf[0] === 0xFF && buf[1] === 0xD8 && buf[2] === 0xFF;
    const isPng = buf.length >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4E && buf[3] === 0x47;
    const isGif = buf.length >= 6 && (buf.subarray(0, 6).toString('ascii') === 'GIF87a' || buf.subarray(0, 6).toString('ascii') === 'GIF89a');
    const isWebp = buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP';
    const isIsoBmff = buf.length >= 12 && buf.subarray(4, 8).toString('ascii') === 'ftyp'; // avif / heic
    if (isJpeg || isPng || isGif || isWebp || isIsoBmff) return true;
    throw new Error('invalid-media-bytes: image file signature mismatch');
  }
  if (spec.kind === 'audio' || spec.kind === 'video') {
    const isEbml = buf.length >= 4 && buf[0] === 0x1A && buf[1] === 0x45 && buf[2] === 0xDF && buf[3] === 0xA3; // webm/mkv
    const isIsoBmff = buf.length >= 8 && buf.subarray(4, 8).toString('ascii') === 'ftyp'; // mp4/m4a/mov/3gp
    const isOgg = buf.length >= 4 && buf.subarray(0, 4).toString('ascii') === 'OggS';
    const isRiff = buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF'; // wav
    const isId3 = buf.length >= 3 && buf.subarray(0, 3).toString('ascii') === 'ID3';
    const isMp3OrAacSync = buf.length >= 2 && buf[0] === 0xFF && (buf[1] & 0xE0) === 0xE0;
    if (isEbml || isIsoBmff || isOgg || isRiff || isId3 || isMp3OrAacSync) return true;
    throw new Error(`invalid-media-bytes: ${spec.kind} file signature mismatch`);
  }
  throw new Error('unsupported-media-kind');
}

function extractOwnedAzureBlobName(uid = '', prevBlobName = '', prevPhotoUrl = '', cfg = null) {
  const safeUid = sanitizeAzureUid(uid);
  if (!safeUid) return '';
  const container = cfg?.container || DEFAULT_AZURE_PROFILE_CONTAINER;
  const candidates = [];
  if (prevBlobName) candidates.push(String(prevBlobName).trim().replace(/^\/+/, ''));
  if (prevPhotoUrl) {
    try {
      const parsed = new URL(String(prevPhotoUrl).trim());
      if (parsed.hostname.endsWith('.blob.core.windows.net')) {
        const prefix = `/${container}/`;
        if (parsed.pathname.startsWith(prefix)) {
          candidates.push(decodeURIComponent(parsed.pathname.slice(prefix.length)));
        }
      }
    } catch (_) { }
  }
  for (const cand of candidates) {
    if (!cand || cand.includes('..') || cand.includes('\\')) continue;
    if (cand.startsWith(`${safeUid}/`) && /^[a-zA-Z0-9_-]+\/[a-zA-Z0-9._-]{4,120}$/.test(cand)) {
      return cand;
    }
  }
  return '';
}

async function ensureAzureContainer(cfg, containerName) {
  const target = String(containerName || cfg.container || DEFAULT_AZURE_PROFILE_CONTAINER).trim().toLowerCase();
  if (_azureContainersEnsured.has(target)) return true;
  const pq = `/${target}?restype=container`;
  const check = await fetch(`${cfg.blobHost}${pq}`, {
    method: 'GET',
    headers: signAzureSharedKey(cfg, 'GET', pq)
  });
  if (check.ok) {
    _azureContainersEnsured.add(target);
    return true;
  }
  if (check.status === 404) {
    const created = await fetch(`${cfg.blobHost}${pq}`, {
      method: 'PUT',
      headers: signAzureSharedKey(cfg, 'PUT', pq)
    });
    if (created.ok || created.status === 409) {
      _azureContainersEnsured.add(target);
      return true;
    }
    const detail = await created.text().catch(() => '');
    throw new Error(`azure-container-create-${created.status}: ${detail.slice(0, 140)}`);
  }
  const detail = await check.text().catch(() => '');
  throw new Error(`azure-container-check-${check.status}: ${detail.slice(0, 140)}`);
}

async function ensureAzureProfileContainer(cfg) {
  return ensureAzureContainer(cfg, cfg.container);
}

async function ensureAzureBlobServiceCorsForUploads(cfg) {
  if (_azureMediaCorsEnsured) return { ready: true, cached: true };
  try {
    // Azure Blob Storage CORS XML only accepts valid http(s) origins (non-HTTP schemes like capacitor:// cause HTTP 400 InvalidXmlDocument)
    const allowedOriginList = Array.from(getAllowedOrigins())
      .filter(o => /^https?:\/\//i.test(o))
      .join(',');
    // Official Azure Blob Storage Set Blob Service Properties XSD element order:
    // AllowedOrigins -> AllowedMethods -> MaxAgeInSeconds -> ExposedHeaders -> AllowedHeaders
    const xmlBody = [
      '<?xml version="1.0" encoding="utf-8"?>',
      '<StorageServiceProperties>',
      '  <Cors>',
      '    <CorsRule>',
      `      <AllowedOrigins>${allowedOriginList || 'https://unibo.social,https://localhost'}</AllowedOrigins>`,
      '      <AllowedMethods>GET,HEAD,OPTIONS,PUT,POST</AllowedMethods>',
      '      <MaxAgeInSeconds>86400</MaxAgeInSeconds>',
      '      <ExposedHeaders>Content-Length,Content-Range,Content-Type,ETag</ExposedHeaders>',
      '      <AllowedHeaders>*</AllowedHeaders>',
      '    </CorsRule>',
      '  </Cors>',
      '</StorageServiceProperties>'
    ].join('\n');
    const bodyBuf = Buffer.from(xmlBody, 'utf8');
    const pq = '/?restype=service&comp=properties';
    const resp = await fetch(`${cfg.blobHost}${pq}`, {
      method: 'PUT',
      headers: signAzureSharedKey(cfg, 'PUT', pq, {
        'Content-Type': 'application/xml',
        'Content-Length': String(bodyBuf.length)
      }, bodyBuf.length),
      body: bodyBuf
    });
    if (resp.ok || resp.status === 202) {
      _azureMediaCorsEnsured = true;
      return { ready: true, status: resp.status };
    }
    const detail = await resp.text().catch(() => '');
    return { ready: false, status: resp.status, detail: detail.slice(0, 180) };
  } catch (e) {
    return { ready: false, detail: String(e?.message || e).slice(0, 140) };
  }
}

function sanitizeMediaFolder(rawFolder = '') {
  const clean = String(rawFolder || 'general').trim().toLowerCase().replace(/[^a-z0-9_-]/g, '');
  if (ALLOWED_MEDIA_FOLDERS.has(clean)) return clean;
  return 'general';
}

function resolveAllowedMediaSpec(rawMime = '', fileName = '', folder = 'general') {
  const baseMime = String(rawMime || '').split(';')[0].trim().toLowerCase();
  const extMatch = String(fileName || '').toLowerCase().match(/\.([a-z0-9]{2,5})$/);
  const fileExt = extMatch ? extMatch[1] : '';

  const MIME_TABLE = {
    'image/jpeg': { mime: 'image/jpeg', ext: 'jpg', kind: 'image', maxBytes: folder === 'tour360' ? 25 * 1024 * 1024 : 12 * 1024 * 1024 },
    'image/jpg': { mime: 'image/jpeg', ext: 'jpg', kind: 'image', maxBytes: folder === 'tour360' ? 25 * 1024 * 1024 : 12 * 1024 * 1024 },
    'image/png': { mime: 'image/png', ext: 'png', kind: 'image', maxBytes: folder === 'tour360' ? 25 * 1024 * 1024 : 12 * 1024 * 1024 },
    'image/webp': { mime: 'image/webp', ext: 'webp', kind: 'image', maxBytes: folder === 'tour360' ? 25 * 1024 * 1024 : 12 * 1024 * 1024 },
    'image/gif': { mime: 'image/gif', ext: 'gif', kind: 'image', maxBytes: 12 * 1024 * 1024 },
    'image/avif': { mime: 'image/avif', ext: 'avif', kind: 'image', maxBytes: 12 * 1024 * 1024 },
    'image/heic': { mime: 'image/heic', ext: 'heic', kind: 'image', maxBytes: 12 * 1024 * 1024 },
    'audio/webm': { mime: 'audio/webm', ext: 'webm', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/ogg': { mime: 'audio/ogg', ext: 'ogg', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/mp4': { mime: 'audio/mp4', ext: 'm4a', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/x-m4a': { mime: 'audio/mp4', ext: 'm4a', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/mpeg': { mime: 'audio/mpeg', ext: 'mp3', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/wav': { mime: 'audio/wav', ext: 'wav', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/aac': { mime: 'audio/aac', ext: 'aac', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'audio/3gpp': { mime: 'audio/3gpp', ext: '3gp', kind: 'audio', maxBytes: 15 * 1024 * 1024 },
    'video/mp4': { mime: 'video/mp4', ext: 'mp4', kind: 'video', maxBytes: 100 * 1024 * 1024 },
    'video/webm': { mime: 'video/webm', ext: 'webm', kind: 'video', maxBytes: 100 * 1024 * 1024 },
    'video/quicktime': { mime: 'video/quicktime', ext: 'mov', kind: 'video', maxBytes: 100 * 1024 * 1024 },
    'video/x-matroska': { mime: 'video/x-matroska', ext: 'mkv', kind: 'video', maxBytes: 100 * 1024 * 1024 },
    'video/3gpp': { mime: 'video/3gpp', ext: '3gp', kind: 'video', maxBytes: 100 * 1024 * 1024 }
  };

  if (MIME_TABLE[baseMime]) return MIME_TABLE[baseMime];

  const EXT_FALLBACK = {
    jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp', gif: 'image/gif',
    mp4: folder === 'voice' ? 'audio/mp4' : 'video/mp4',
    m4a: 'audio/mp4', ogg: 'audio/ogg', mp3: 'audio/mpeg', wav: 'audio/wav', aac: 'audio/aac',
    webm: folder === 'voice' ? 'audio/webm' : 'video/webm',
    mov: 'video/quicktime', mkv: 'video/x-matroska'
  };
  if (fileExt && EXT_FALLBACK[fileExt]) return MIME_TABLE[EXT_FALLBACK[fileExt]];
  if (folder === 'voice') return MIME_TABLE['audio/webm'];
  throw new Error(`unsupported-media-type: ${baseMime || fileExt || 'unknown'}`);
}

async function createAzureMediaUploadSas(auth, { folder = 'general', contentType = '', fileName = '', sizeBytes = 0 } = {}) {
  const cfg = getAzureBlobConfig();
  if (!cfg.ready) throw new Error('missing-azure-storage-config');

  const safeUid = sanitizeAzureUid(auth?.uid || '');
  if (!safeUid) throw new Error('invalid-uid');

  const cleanFolder = sanitizeMediaFolder(folder);
  const isAdmin = isAdminAuth(auth);
  if (cleanFolder === 'tour360' && !isAdmin) {
    throw new Error('forbidden-admin-only');
  }

  const spec = resolveAllowedMediaSpec(contentType, fileName, cleanFolder);
  const declaredSize = Number(sizeBytes || 0);
  if (Number.isFinite(declaredSize) && declaredSize > spec.maxBytes) {
    throw new Error(`media-too-large: max ${Math.round(spec.maxBytes / (1024 * 1024))}MB for ${spec.kind}`);
  }

  await ensureAzureContainer(cfg, cfg.mediaContainer);
  const corsCheck = await ensureAzureBlobServiceCorsForUploads(cfg);

  let blobName = '';
  let mediaUrl = '';
  let proxyUrl = '';
  if (cleanFolder === 'tour360') {
    const safeFile = String(fileName || `scene_${Date.now()}.${spec.ext}`).replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 96);
    blobName = `tour360/${safeFile}`;
    // Direct 5-year signed Azure Blob URL avoids Appwrite Function response size caps for 5-25MB HD panoramas
    mediaUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
      permissions: 'r',
      ttlSeconds: 5 * 365 * 24 * 3600
    });
    proxyUrl = `${DEFAULT_BRIDGE_PUBLIC_URL}/media/tour360/${encodeURIComponent(safeFile)}`;
  } else {
    const rand = crypto.randomBytes(4).toString('hex');
    blobName = `${cleanFolder}/${safeUid}/${Date.now()}_${rand}.${spec.ext}`;
    mediaUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
      permissions: 'r',
      ttlSeconds: 5 * 365 * 24 * 3600
    });
  }

  const uploadUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
    permissions: 'cw',
    ttlSeconds: 5 * 60
  });

  return {
    ok: true,
    provider: 'azure-blob',
    accountName: cfg.accountName,
    container: cfg.mediaContainer,
    folder: cleanFolder,
    blobName,
    contentType: spec.mime,
    kind: spec.kind,
    uploadUrl,
    mediaUrl,
    ...(proxyUrl ? { proxyUrl } : {}),
    corsReady: !!corsCheck?.ready,
    ...(corsCheck?.ready ? {} : { corsDetail: corsCheck?.detail || `status-${corsCheck?.status || 'unknown'}` }),
    expiresInSeconds: 300
  };
}

async function uploadMediaViaAzureProxy(auth, { folder = 'general', contentType = '', fileName = '', dataUrl = '', dataBase64 = '' } = {}) {
  const cfg = getAzureBlobConfig();
  if (!cfg.ready) throw new Error('missing-azure-storage-config');

  const safeUid = sanitizeAzureUid(auth?.uid || '');
  if (!safeUid) throw new Error('invalid-uid');

  const cleanFolder = sanitizeMediaFolder(folder);
  const isAdmin = isAdminAuth(auth);
  if (cleanFolder === 'tour360' && !isAdmin) throw new Error('forbidden-admin-only');

  let rawBase64 = String(dataBase64 || '').trim();
  let inferredMime = contentType;
  if (!rawBase64 && dataUrl) {
    const m = String(dataUrl).trim().match(/^data:([^;,]+)(?:;[^,]*)?;base64,([A-Za-z0-9+/=\s]+)$/i);
    if (!m) throw new Error('invalid-media-data-url');
    inferredMime = inferredMime || m[1];
    rawBase64 = m[2];
  }
  if (!rawBase64) throw new Error('missing-media-payload');

  const spec = resolveAllowedMediaSpec(inferredMime, fileName, cleanFolder);
  const buf = Buffer.from(rawBase64.replace(/\s+/g, ''), 'base64');
  if (!buf.length) throw new Error('empty-media-payload');
  if (buf.length > MAX_MEDIA_PROXY_BYTES) {
    throw new Error('media-proxy-too-large: use /media/upload-url for files over 4MB');
  }
  validateMediaBufferSignature(buf, spec);

  await ensureAzureContainer(cfg, cfg.mediaContainer);

  let blobName = '';
  let mediaUrl = '';
  let proxyUrl = '';
  if (cleanFolder === 'tour360') {
    const safeFile = String(fileName || `scene_${Date.now()}.${spec.ext}`).replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 96);
    blobName = `tour360/${safeFile}`;
    mediaUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
      permissions: 'r',
      ttlSeconds: 5 * 365 * 24 * 3600
    });
    proxyUrl = `${DEFAULT_BRIDGE_PUBLIC_URL}/media/tour360/${encodeURIComponent(safeFile)}`;
  } else {
    const rand = crypto.randomBytes(4).toString('hex');
    blobName = `${cleanFolder}/${safeUid}/${Date.now()}_${rand}.${spec.ext}`;
    mediaUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
      permissions: 'r',
      ttlSeconds: 5 * 365 * 24 * 3600
    });
  }

  const blobPath = `/${cfg.mediaContainer}/${blobName}`;
  const putResp = await fetch(`${cfg.blobHost}${blobPath}`, {
    method: 'PUT',
    headers: signAzureSharedKey(cfg, 'PUT', blobPath, {
      'x-ms-blob-type': 'BlockBlob',
      'x-ms-blob-cache-control': 'public, max-age=31536000, immutable',
      'Content-Type': spec.mime,
      'Content-Length': String(buf.length)
    }, buf.length),
    body: buf
  });
  if (!putResp.ok) {
    const detail = await putResp.text().catch(() => '');
    throw new Error(`azure-media-upload-${putResp.status}: ${detail.slice(0, 160)}`);
  }

  return {
    ok: true,
    provider: 'azure-blob',
    accountName: cfg.accountName,
    container: cfg.mediaContainer,
    folder: cleanFolder,
    blobName,
    mediaUrl,
    ...(proxyUrl ? { proxyUrl } : {}),
    contentType: spec.mime,
    kind: spec.kind,
    sizeBytes: buf.length
  };
}

function extractOwnedAzureMediaBlobName(auth, blobName = '', mediaUrl = '', cfg = null) {
  const safeUid = sanitizeAzureUid(auth?.uid || '');
  if (!safeUid) return '';
  const isAdmin = isAdminAuth(auth);
  const container = cfg?.mediaContainer || DEFAULT_AZURE_MEDIA_CONTAINER;
  const candidates = [];
  if (blobName) candidates.push(String(blobName).trim().replace(/^\/+/, ''));
  if (mediaUrl) {
    try {
      const parsed = new URL(String(mediaUrl).trim());
      if (parsed.hostname.endsWith('.blob.core.windows.net')) {
        const prefix = `/${container}/`;
        if (parsed.pathname.startsWith(prefix)) {
          candidates.push(decodeURIComponent(parsed.pathname.slice(prefix.length)));
        }
      }
    } catch (_) { }
  }
  for (const cand of candidates) {
    if (!cand || cand.includes('..') || cand.includes('\\')) continue;
    const parts = cand.split('/');
    if (parts.length === 3 && ALLOWED_MEDIA_FOLDERS.has(parts[0]) && (parts[1] === safeUid || isAdmin) && /^[a-zA-Z0-9._-]{4,140}$/.test(parts[2])) {
      return cand;
    }
    if (isAdmin && parts.length === 2 && parts[0] === 'tour360' && /^[a-zA-Z0-9._-]{4,120}$/.test(parts[1])) {
      return cand;
    }
  }
  return '';
}

async function deleteAzureMediaBlob(cfg, auth, blobName = '', mediaUrl = '') {
  const owned = extractOwnedAzureMediaBlobName(auth, blobName, mediaUrl, cfg);
  if (!owned) return { deleted: false, reason: 'no-owned-media-blob' };
  const blobPath = `/${cfg.mediaContainer}/${owned}`;
  const resp = await fetch(`${cfg.blobHost}${blobPath}`, {
    method: 'DELETE',
    headers: signAzureSharedKey(cfg, 'DELETE', blobPath)
  });
  if (resp.ok || resp.status === 202 || resp.status === 404) {
    return { deleted: resp.status !== 404, existed: resp.status !== 404, blobName: owned, container: cfg.mediaContainer };
  }
  const detail = await resp.text().catch(() => '');
  throw new Error(`azure-media-delete-${resp.status}: ${detail.slice(0, 140)}`);
}

async function uploadLandlordResidencePhoto({ resId = '', dataUrl = '', linkToken = '' } = {}) {
  const cfg = getAzureBlobConfig();
  if (!cfg.ready) throw new Error('missing-azure-storage-config');

  const cleanResId = String(resId || '').trim().replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 80);
  if (!cleanResId || cleanResId.length < 2) throw new Error('invalid-residence-id');
  if (!verifyLandlordLinkToken(cleanResId, linkToken)) throw new Error('forbidden-invalid-landlord-link');

  const { buf, mime, ext } = validateProfileImageDataUrl(dataUrl, MAX_LANDLORD_IMAGE_BYTES);
  await ensureAzureContainer(cfg, cfg.mediaContainer);

  const rand = crypto.randomBytes(4).toString('hex');
  const blobName = `residences/${cleanResId}/${Date.now()}_${rand}.${ext}`;
  const blobPath = `/${cfg.mediaContainer}/${blobName}`;
  const putResp = await fetch(`${cfg.blobHost}${blobPath}`, {
    method: 'PUT',
    headers: signAzureSharedKey(cfg, 'PUT', blobPath, {
      'x-ms-blob-type': 'BlockBlob',
      'x-ms-blob-cache-control': 'public, max-age=31536000, immutable',
      'Content-Type': mime,
      'Content-Length': String(buf.length)
    }, buf.length),
    body: buf
  });
  if (!putResp.ok) {
    const detail = await putResp.text().catch(() => '');
    throw new Error(`azure-residence-upload-${putResp.status}: ${detail.slice(0, 160)}`);
  }

  const mediaUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
    permissions: 'r',
    ttlSeconds: 5 * 365 * 24 * 3600
  });
  return {
    ok: true,
    provider: 'azure-blob',
    container: cfg.mediaContainer,
    blobName,
    mediaUrl,
    contentType: mime,
    sizeBytes: buf.length
  };
}

async function ensureLatestApkInAzure(cfg, { forceCheck = false } = {}) {
  const now = Date.now();
  await ensureAzureContainer(cfg, cfg.mediaContainer);
  const blobPath = `/${cfg.mediaContainer}/${AZURE_APK_BLOB_NAME}`;

  // 1. Check existing Azure blob metadata (cached 5 min unless forceCheck)
  let azureStamp = _apkMetaCache.azureAssetStamp || '';
  let azureSize = _apkMetaCache.azureSize || 0;
  let azureExists = azureSize > 0;
  if (forceCheck || (now - _apkMetaCache.checkedAt) > 300000 || !azureExists) {
    try {
      const headResp = await fetch(`${cfg.blobHost}${blobPath}`, {
        method: 'HEAD',
        headers: signAzureSharedKey(cfg, 'HEAD', blobPath)
      });
      if (headResp.ok) {
        azureExists = true;
        azureStamp = String(
          headResp.headers.get('x-ms-meta-release_stamp')
          || headResp.headers.get('x-ms-meta-release_sha')
          || headResp.headers.get('x-ms-meta-release-stamp')
          || headResp.headers.get('x-ms-meta-release-sha')
          || ''
        ).trim();
        azureSize = Number(headResp.headers.get('content-length') || 0);
      } else {
        azureExists = false;
        azureStamp = '';
        azureSize = 0;
      }
    } catch (_) { }
  }

  // 2. Check official GitHub "latest" Release timestamp (hardcoded trusted repo URL only)
  let ghStamp = _apkMetaCache.assetUpdatedAt || '';
  let ghDownloadUrl = GITHUB_APK_DIRECT_URL;
  if (forceCheck || (now - _apkMetaCache.checkedAt) > 300000 || !azureExists) {
    try {
      const ghHeaders = { 'User-Agent': 'unibo-appwrite-bridge', Accept: 'application/vnd.github+json' };
      const ghToken = String(process.env.GITHUB_TOKEN || '').trim();
      if (ghToken) ghHeaders.Authorization = `Bearer ${ghToken}`;
      const relResp = await fetch(GITHUB_APK_RELEASE_API, { headers: ghHeaders });
      if (relResp.ok) {
        const rel = await relResp.json().catch(() => null);
        const asset = (rel?.assets || []).find(a => /unibo\.apk$/i.test(String(a?.name || ''))) || (rel?.assets || [])[0];
        if (asset?.browser_download_url) {
          ghStamp = String(asset.updated_at || asset.id || rel.published_at || '').trim();
          ghDownloadUrl = String(asset.browser_download_url);
        }
      }
    } catch (_) { }
    _apkMetaCache.checkedAt = now;
    _apkMetaCache.assetUpdatedAt = ghStamp;
  }

  // 3. Auto-sync the newest GitHub Release APK into Azure Blob Storage whenever Azure is missing or older
  const needsSync = !azureExists || (ghStamp && azureStamp !== ghStamp);
  let syncedNow = false;
  if (needsSync) {
    try {
      const apkResp = await fetch(ghDownloadUrl, {
        headers: { 'User-Agent': 'unibo-appwrite-bridge' },
        redirect: 'follow'
      });
      if (apkResp.ok) {
        const buf = Buffer.from(await apkResp.arrayBuffer());
        // Verify APK ZIP magic header (PK\x03\x04) & reasonable size (> 500 KB, < 90 MB)
        if (buf.length > 500 * 1024 && buf.length < 90 * 1024 * 1024 && buf[0] === 0x50 && buf[1] === 0x4B) {
          const stampToSave = ghStamp || new Date().toISOString();
          const putResp = await fetch(`${cfg.blobHost}${blobPath}`, {
            method: 'PUT',
            headers: signAzureSharedKey(cfg, 'PUT', blobPath, {
              'x-ms-blob-type': 'BlockBlob',
              'x-ms-blob-content-disposition': 'attachment; filename="Unibo.apk"',
              'x-ms-blob-cache-control': 'public, max-age=300',
              'x-ms-meta-release_stamp': stampToSave,
              'x-ms-meta-synced_at': new Date().toISOString(),
              'Content-Type': 'application/vnd.android.package-archive',
              'Content-Length': String(buf.length)
            }, buf.length),
            body: buf
          });
          if (putResp.ok || putResp.status === 201) {
            azureExists = true;
            azureStamp = stampToSave;
            azureSize = buf.length;
            syncedNow = true;
          }
        }
      }
    } catch (_) { }
  }

  _apkMetaCache.azureAssetStamp = azureStamp;
  _apkMetaCache.azureSize = azureSize;
  const azureSasUrl = azureExists
    ? generateAzureBlobSasUrl(cfg, cfg.mediaContainer, AZURE_APK_BLOB_NAME, { permissions: 'r', ttlSeconds: 3600 })
    : '';
  return {
    ready: azureExists,
    syncedNow,
    container: cfg.mediaContainer,
    blobName: AZURE_APK_BLOB_NAME,
    sizeBytes: azureSize,
    releaseStamp: azureStamp || ghStamp || '',
    downloadUrl: azureSasUrl || ghDownloadUrl,
    fallbackUrl: ghDownloadUrl,
    provider: azureExists ? 'azure-blob' : 'github-release'
  };
}

async function serveLatestApkDownload(req, res, { statusOnly = false } = {}) {
  const cfg = getAzureBlobConfig();
  const wantsForce = extractQueryParam(req, 'sync') === '1' || extractQueryParam(req, 'refresh') === '1';
  let force = false;
  if (wantsForce) {
    const expectedSecret = String(process.env.APK_SYNC_SECRET || '').trim();
    const providedSecret = String(req?.headers?.['x-sync-secret'] || req?.headers?.['X-Sync-Secret'] || '').trim();
    if (expectedSecret && providedSecret && providedSecret.length === expectedSecret.length && crypto.timingSafeEqual(Buffer.from(providedSecret), Buffer.from(expectedSecret))) {
      force = true;
    } else {
      const bearer = extractBearerFromHeaders(req?.headers || {});
      if (bearer) {
        try {
          const auth = await verifyFirebaseToken(bearer);
          if (isAdminAuth(auth)) force = true;
        } catch (_) { }
      }
    }
  }
  if (!cfg.ready) {
    if (statusOnly) return json(req, res, 200, { ok: true, provider: 'github-release', downloadUrl: GITHUB_APK_DIRECT_URL });
    return res.send('', 302, { Location: GITHUB_APK_DIRECT_URL, 'Cache-Control': 'no-store', ...corsHeaders(req) });
  }
  try {
    const info = await ensureLatestApkInAzure(cfg, { forceCheck: force });
    if (statusOnly) {
      return json(req, res, 200, { ok: true, ...info });
    }
    return res.send('', 302, {
      Location: info.downloadUrl || GITHUB_APK_DIRECT_URL,
      'Cache-Control': 'no-store',
      ...corsHeaders(req)
    });
  } catch (e) {
    if (statusOnly) {
      return json(req, res, 200, { ok: false, provider: 'github-release', downloadUrl: GITHUB_APK_DIRECT_URL, detail: String(e?.message || e).slice(0, 140) });
    }
    return res.send('', 302, { Location: GITHUB_APK_DIRECT_URL, 'Cache-Control': 'no-store', ...corsHeaders(req) });
  }
}

async function serveAzureTour360Proxy(req, res, fileName = '') {
  const clean = String(fileName || '').trim().replace(/^\/+/, '');
  if (!/^[a-zA-Z0-9._-]{4,120}$/.test(clean) || clean.includes('..')) {
    return json(req, res, 400, { ok: false, error: 'invalid-tour360-file' });
  }
  const cfg = getAzureBlobConfig();
  if (!cfg.ready) return json(req, res, 503, { ok: false, error: 'missing-azure-storage-config' });
  try {
    const blobName = `tour360/${clean}`;
    const blobPath = `/${cfg.mediaContainer}/${blobName}`;
    // Lightweight HEAD check + 302 redirect to direct Azure Read-SAS URL (supports up to 100MB HD panoramas with zero Appwrite body size cap)
    const headResp = await fetch(`${cfg.blobHost}${blobPath}`, {
      method: 'HEAD',
      headers: signAzureSharedKey(cfg, 'HEAD', blobPath)
    });
    if (!headResp.ok) {
      return json(req, res, headResp.status === 404 ? 404 : 502, { ok: false, error: 'tour360-fetch-failed', status: headResp.status });
    }
    const sasUrl = generateAzureBlobSasUrl(cfg, cfg.mediaContainer, blobName, {
      permissions: 'r',
      ttlSeconds: 24 * 3600
    });
    return res.send('', 302, {
      Location: sasUrl,
      'Cache-Control': 'public, max-age=3600',
      ...corsHeaders(req)
    });
  } catch (e) {
    return json(req, res, 502, { ok: false, error: 'tour360-proxy-error', detail: String(e?.message || e).slice(0, 120) });
  }
}

async function deleteAzureProfileBlob(cfg, uid = '', blobNameOrUrl = '', prevPhotoUrl = '') {
  const owned = extractOwnedAzureBlobName(uid, blobNameOrUrl, prevPhotoUrl, cfg);
  if (!owned) return { deleted: false, reason: 'no-owned-blob' };
  const blobPath = `/${cfg.container}/${owned}`;
  const resp = await fetch(`${cfg.blobHost}${blobPath}`, {
    method: 'DELETE',
    headers: signAzureSharedKey(cfg, 'DELETE', blobPath)
  });
  if (resp.ok || resp.status === 202 || resp.status === 404) {
    return { deleted: resp.status !== 404, existed: resp.status !== 404, blobName: owned };
  }
  const detail = await resp.text().catch(() => '');
  throw new Error(`azure-delete-${resp.status}: ${detail.slice(0, 140)}`);
}

async function uploadProfilePictureToAzureBlob(uid = '', dataUrl = '', prevBlobName = '', prevPhotoUrl = '') {
  const cfg = getAzureBlobConfig();
  if (!cfg.ready) throw new Error('missing-azure-storage-config');

  const safeUid = sanitizeAzureUid(uid);
  if (!safeUid) throw new Error('invalid-uid');

  const { buf, mime, ext } = validateProfileImageDataUrl(dataUrl);
  await ensureAzureProfileContainer(cfg);

  const rand = crypto.randomBytes(4).toString('hex');
  const blobName = `${safeUid}/${Date.now()}_${rand}.${ext}`;
  const blobPath = `/${cfg.container}/${blobName}`;

  const putResp = await fetch(`${cfg.blobHost}${blobPath}`, {
    method: 'PUT',
    headers: signAzureSharedKey(cfg, 'PUT', blobPath, {
      'x-ms-blob-type': 'BlockBlob',
      'x-ms-blob-cache-control': 'public, max-age=31536000, immutable',
      'Content-Type': mime,
      'Content-Length': String(buf.length)
    }, buf.length),
    body: buf
  });
  if (!putResp.ok) {
    const detail = await putResp.text().catch(() => '');
    throw new Error(`azure-upload-${putResp.status}: ${detail.slice(0, 160)}`);
  }

  // Delete previous profile picture blob AFTER the new upload succeeds so users never lose their avatar on error
  let previousDeleted = false;
  const oldOwned = extractOwnedAzureBlobName(safeUid, prevBlobName, prevPhotoUrl, cfg);
  if (oldOwned && oldOwned !== blobName) {
    try {
      const del = await deleteAzureProfileBlob(cfg, safeUid, oldOwned);
      previousDeleted = !!del.deleted;
    } catch (_) {
      previousDeleted = false;
    }
  }

  const photoURL = generateAzureBlobReadSasUrl(cfg, blobName, 5);
  return {
    ok: true,
    provider: 'azure-blob',
    accountName: cfg.accountName,
    container: cfg.container,
    blobName,
    photoURL,
    contentType: mime,
    sizeBytes: buf.length,
    previousDeleted
  };
}

async function serveAzureProfileBlobProxy(req, res, blobName = '') {
  const clean = String(blobName || '').trim().replace(/^\/+/, '');
  if (!/^[a-zA-Z0-9_-]+\/[a-zA-Z0-9._-]{4,120}$/.test(clean) || clean.includes('..')) {
    return json(req, res, 400, { ok: false, error: 'invalid-blob-path' });
  }
  const cfg = getAzureBlobConfig();
  if (!cfg.ready) return json(req, res, 503, { ok: false, error: 'missing-azure-storage-config' });
  try {
    const blobPath = `/${cfg.container}/${clean}`;
    const resp = await fetch(`${cfg.blobHost}${blobPath}`, {
      method: 'GET',
      headers: signAzureSharedKey(cfg, 'GET', blobPath)
    });
    if (!resp.ok) {
      return json(req, res, resp.status === 404 ? 404 : 502, { ok: false, error: 'azure-blob-fetch-failed', status: resp.status });
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    const ct = String(resp.headers.get('content-type') || 'image/jpeg').split(';')[0].trim() || 'image/jpeg';
    const headers = {
      'content-type': ct,
      'cache-control': 'public, max-age=31536000, immutable',
      ...corsHeaders(req)
    };
    if (typeof res.binary === 'function') return res.binary(buf, 200, headers);
    return res.send(buf, 200, headers);
  } catch (e) {
    return json(req, res, 502, { ok: false, error: 'azure-blob-proxy-error', detail: String(e?.message || e).slice(0, 120) });
  }
}

async function uploadAvatarBase64ToAppwriteStorage(uid = '', dataUrl = '', prevFileId = '', bridgeBase = DEFAULT_BRIDGE_PUBLIC_URL) {
  const m = String(dataUrl || '').match(/^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\s]+)$/i);
  if (!m) throw new Error('invalid-avatar-data-url');
  const mime = m[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : m[1].toLowerCase();
  const buf = Buffer.from(m[2].replace(/\s+/g, ''), 'base64');
  if (!buf.length || buf.length > 512 * 1024) throw new Error('avatar-too-large');

  const { endpoint, project, key } = getAppwriteConfig();
  if (!endpoint || !project || !key) throw new Error('missing-appwrite-config');
  const bucketId = String(process.env.APPWRITE_AVATAR_BUCKET_ID || DEFAULT_AVATAR_BUCKET_ID).trim();
  const base = endpoint.replace(/\/$/, '');
  const authHeaders = { 'X-Appwrite-Project': project, 'X-Appwrite-Key': key };

  await ensureAvatarStorageBucket(endpoint, project, key, bucketId).catch(() => { });

  const ext = mime.includes('png') ? 'png' : mime.includes('webp') ? 'webp' : 'jpg';
  const uidPrefix = crypto.createHash('sha1').update(String(uid || '')).digest('hex').slice(0, 8);
  const digest = crypto.createHash('sha1').update(`${uid}:${Date.now()}:${buf.length}`).digest('hex').slice(0, 18);
  const fileId = `av_${uidPrefix}_${digest}`;
  const form = new FormData();
  form.append('fileId', fileId);
  form.append('file', new Blob([buf], { type: mime }), `${fileId}.${ext}`);
  form.append('permissions[]', 'read("any")');

  const uploadResp = await fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}/files`, {
    method: 'POST',
    headers: authHeaders,
    body: form
  });
  if (!uploadResp.ok) {
    const detail = await uploadResp.text().catch(() => '');
    throw new Error(`avatar-upload-${uploadResp.status}: ${detail.slice(0, 160)}`);
  }

  // Only delete previous avatar file when its ID proves ownership by this exact user
  if (prevFileId && prevFileId !== fileId && prevFileId.startsWith(`av_${uidPrefix}_`) && /^[a-zA-Z0-9_-]{4,36}$/.test(prevFileId)) {
    fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}/files/${encodeURIComponent(prevFileId)}`, {
      method: 'DELETE',
      headers: authHeaders
    }).catch(() => { });
  }

  const avatarRef = `${bucketId}:${fileId}`;
  // Return the bridge /avatar/:fileId URL so it always renders publicly even if bucket permissions are private
  const photoURL = `${String(bridgeBase || DEFAULT_BRIDGE_PUBLIC_URL).replace(/\/+$/, '')}/avatar/${encodeURIComponent(fileId)}`;
  _avatarRefCache.set(fileId, avatarRef);
  return { ok: true, bucketId, fileId, avatarRef, photoURL };
}

function isAllowedMediaFetchUrl(rawUrl = '') {
  try {
    const u = new URL(String(rawUrl || '').trim());
    if (u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    const azureCfg = getAzureBlobConfig();
    if (azureCfg.accountName && host === `${azureCfg.accountName.toLowerCase()}.blob.${azureCfg.endpointSuffix.toLowerCase()}`) return true;
    if (host.endsWith('.blob.core.windows.net') && host.startsWith('profilesunibo.')) return true;
    if (host === '69dd474c000ed9db9d03.fra.appwrite.run') return true;
    if (host === 'fra.cloud.appwrite.io' || host === 'cloud.appwrite.io') return true;
    if (host === 'unibo.social' || host === 'www.unibo.social') return true;
    if (host === 'app-media.badumetsihlongwane.workers.dev') return true;
    if (host === 'firebasestorage.googleapis.com' || host === 'storage.googleapis.com' || host === 'lh3.googleusercontent.com') return true;
    if (host === 'images.unsplash.com') return true;
    return false;
  } catch {
    return false;
  }
}

async function syncMediaImageToAppwriteStorage(mediaUrl = '') {
  const safeUrl = sanitizePushPhotoUrl(mediaUrl);
  if (!safeUrl || !isAllowedMediaFetchUrl(safeUrl)) return '';
  const directRef = extractAppwriteImageRefFromUrl(safeUrl);
  if (directRef) return directRef;

  const { endpoint, project, key } = getAppwriteConfig();
  if (!endpoint || !project || !key) return '';

  const bucketId = String(process.env.APPWRITE_AVATAR_BUCKET_ID || DEFAULT_AVATAR_BUCKET_ID).trim();
  const digest = crypto.createHash('sha1').update(`media:${safeUrl}`).digest('hex').slice(0, 28);
  const fileId = `md_${digest}`;
  const ref = `${bucketId}:${fileId}`;

  if (_avatarRefCache.has(fileId)) return _avatarRefCache.get(fileId);

  const base = endpoint.replace(/\/$/, '');
  const authHeaders = {
    'X-Appwrite-Project': project,
    'X-Appwrite-Key': key
  };

  const bucketOk = await ensureAvatarStorageBucket(endpoint, project, key, bucketId);
  if (!bucketOk) return '';

  try {
    const existsResp = await fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}/files/${encodeURIComponent(fileId)}`, {
      method: 'GET',
      headers: authHeaders
    });
    if (existsResp.ok) {
      _avatarRefCache.set(fileId, ref);
      return ref;
    }
  } catch (_) { }

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    const imgResp = await fetch(safeUrl, { signal: controller.signal });
    clearTimeout(timer);
    if (!imgResp.ok) return '';
    const buf = Buffer.from(await imgResp.arrayBuffer());
    if (!buf.length || buf.length > 900 * 1024) return '';

    const ct = String(imgResp.headers.get('content-type') || 'image/jpeg').split(';')[0].trim().toLowerCase();
    const ext = ct.includes('png') ? 'png' : ct.includes('webp') ? 'webp' : 'jpg';
    const form = new FormData();
    form.append('fileId', fileId);
    form.append('file', new Blob([buf], { type: ct || 'image/jpeg' }), `${fileId}.${ext}`);

    const uploadResp = await fetch(`${base}/storage/buckets/${encodeURIComponent(bucketId)}/files`, {
      method: 'POST',
      headers: authHeaders,
      body: form
    });
    if (uploadResp.ok || uploadResp.status === 409) {
      _avatarRefCache.set(fileId, ref);
      if (_avatarRefCache.size > 200) {
        const firstKey = _avatarRefCache.keys().next().value;
        if (firstKey) _avatarRefCache.delete(firstKey);
      }
      return ref;
    }
  } catch (_) { }

  return '';
}

async function dispatchPushViaMessaging({ targetFirebaseUid, title, body, data = {}, mediaUrl = '' }) {
  const appwriteUserId = toAppwriteUserId(targetFirebaseUid);
  const targetList = await listPushTargetsForFirebaseUid(targetFirebaseUid);
  const targetIds = (targetList.targets || []).map(target => target.id).filter(Boolean);

  if (!targetIds.length) {
    return {
      sent: false,
      reason: 'no-push-targets-registered',
      appwriteUserId,
      hint: 'Target device has not registered its FCM push token with Appwrite bridge yet.'
    };
  }

  // Primary path: Send HIGH-PRIORITY DATA-ONLY push (omit title/body/image at top level).
  // This ensures Android ALWAYS invokes UninoFirebaseMessagingService.onMessageReceived() even
  // when the app is backgrounded or swiped away, allowing native MessagingStyle circular sender
  // avatars on the left and inline sent-image previews ONLY when mediaUrl is present.
  let dataOnlyError = '';
  try {
    const { endpoint, project, key } = getAppwriteConfig();
    const base = endpoint.replace(/\/$/, '');
    const pushResp = await fetch(`${base}/messaging/messages/push`, {
      method: 'POST',
      headers: {
        'X-Appwrite-Project': project,
        'X-Appwrite-Key': key,
        'content-type': 'application/json'
      },
      body: JSON.stringify({
        messageId: ID.unique(),
        users: [appwriteUserId],
        data,
        priority: 'high',
        draft: false
      })
    });
    if (pushResp.ok) {
      const msg = await pushResp.json().catch(() => ({}));
      return {
        sent: true,
        mode: 'data-only',
        messageId: msg?.$id || '',
        providerType: msg?.providerType || 'push',
        appwriteUserId,
        targetCount: targetIds.length,
        hasSenderAvatar: !!data?.senderPhoto,
        hasMediaPreview: !!data?.mediaUrl
      };
    }
    const errText = await pushResp.text().catch(() => '');
    dataOnlyError = `http-${pushResp.status}: ${errText.slice(0, 140)}`;
  } catch (e) {
    dataOnlyError = String(e?.message || e).slice(0, 140);
  }

  // Fallback path (only if Appwrite rejects data-only): send standard notification WITHOUT
  // attaching senderPhoto as notification.image. Only attach `image` when an actual sent image
  // (mediaUrl) was sent.
  const messaging = new Messaging(makeClient());
  let imageRef = '';
  if (mediaUrl) {
    imageRef = await syncMediaImageToAppwriteStorage(mediaUrl).catch(() => '');
  }

  let message = null;
  let imageUsed = false;
  let imageError = '';
  if (imageRef) {
    try {
      message = await messaging.createPush(
        ID.unique(),
        String(title || 'Unibo notification'),
        String(body || ''),
        [],
        [appwriteUserId],
        [],
        data,
        undefined,
        imageRef,
        'ic_notification_small',
        'default',
        '#6D28D9',
        undefined,
        undefined,
        false,
        undefined
      );
      imageUsed = true;
    } catch (imgErr) {
      imageError = String(imgErr?.message || imgErr || '').slice(0, 140);
      message = null;
    }
  }

  if (!message) {
    message = await messaging.createPush(
      ID.unique(),
      String(title || 'Unibo notification'),
      String(body || ''),
      [],
      [appwriteUserId],
      [],
      data,
      undefined,
      undefined,
      'ic_notification_small',
      'default',
      '#6D28D9',
      undefined,
      undefined,
      false,
      undefined
    );
  }

  return {
    sent: true,
    mode: 'notification-fallback',
    messageId: message?.$id || '',
    providerType: message?.providerType || 'push',
    appwriteUserId,
    targetCount: targetIds.length,
    imageAttached: imageUsed,
    ...(dataOnlyError ? { dataOnlyError } : {}),
    ...(imageError ? { imageError } : {})
  };
}

async function deletePushTarget({ userId, token }) {
  const dbId = process.env.APPWRITE_DB_ID || '';
  const tableId = process.env.APPWRITE_PUSH_TABLE_ID || '';
  if (!dbId || !tableId) return { skipped: true, reason: 'missing-db-config' };

  const databases = new Databases(makeClient());
  const existing = await dbList(databases, dbId, tableId, [
    Query.equal('userId', userId),
    Query.equal('token', token),
    Query.limit(10)
  ]);
  const existingRows = extractItems(existing);

  await Promise.all(existingRows.map(row => dbDelete(databases, dbId, tableId, row.$id)));
  return { deleted: true, count: existingRows.length };
}

async function logEvent({ uid, eventType, payload }) {
  const dbId = process.env.APPWRITE_DB_ID || '';
  const tableId = process.env.APPWRITE_EVENTS_TABLE_ID || '';
  if (!dbId || !tableId) return { skipped: true, reason: 'missing-events-config' };

  const databases = new Databases(makeClient());
  const row = await dbCreate(databases, dbId, tableId, ID.unique(), {
    uid,
    eventType,
    payload: JSON.stringify(payload || {}),
    createdAt: new Date().toISOString()
  });
  return { logged: true, rowId: row.$id };
}

function extractItems(listResult) {
  if (!listResult || typeof listResult !== 'object') return [];
  if (Array.isArray(listResult.rows)) return listResult.rows;
  if (Array.isArray(listResult.documents)) return listResult.documents;
  return [];
}

async function dbList(databases, dbId, tableOrCollectionId, queries = []) {
  if (typeof databases.listRows === 'function') return databases.listRows(dbId, tableOrCollectionId, queries);
  if (typeof databases.listDocuments === 'function') return databases.listDocuments(dbId, tableOrCollectionId, queries);
  throw new Error('No compatible list method found on Databases client');
}

async function dbCreate(databases, dbId, tableOrCollectionId, docId, payload) {
  if (typeof databases.createRow === 'function') return databases.createRow(dbId, tableOrCollectionId, docId, payload);
  if (typeof databases.createDocument === 'function') return databases.createDocument(dbId, tableOrCollectionId, docId, payload);
  throw new Error('No compatible create method found on Databases client');
}

async function dbUpdate(databases, dbId, tableOrCollectionId, docId, payload) {
  if (typeof databases.updateRow === 'function') return databases.updateRow(dbId, tableOrCollectionId, docId, payload);
  if (typeof databases.updateDocument === 'function') return databases.updateDocument(dbId, tableOrCollectionId, docId, payload);
  throw new Error('No compatible update method found on Databases client');
}

async function dbDelete(databases, dbId, tableOrCollectionId, docId) {
  if (typeof databases.deleteRow === 'function') return databases.deleteRow(dbId, tableOrCollectionId, docId);
  if (typeof databases.deleteDocument === 'function') return databases.deleteDocument(dbId, tableOrCollectionId, docId);
  throw new Error('No compatible delete method found on Databases client');
}


function sanitizePushPhotoUrl(raw = '') {
  const val = String(raw || '').trim();
  if (!val || /^(?:data|blob):/i.test(val) || val.length > 512) return '';
  return /^https?:\/\//i.test(val) ? val : '';
}

function clampPushText(raw = '', max = 200) {
  const str = String(raw == null ? '' : raw).trim();
  if (str.length <= max) return str;
  return `${str.slice(0, Math.max(0, max - 1))}…`;
}

function flattenNotificationData(payload = {}, bridgeBase = DEFAULT_BRIDGE_PUBLIC_URL) {
  const out = {};
  const input = payload && typeof payload === 'object' ? payload : {};
  const nested = input.payload && typeof input.payload === 'object' ? input.payload : {};
  const from = input.from && typeof input.from === 'object' ? input.from : {};
  const resolvedSenderPhoto = resolvePublicAvatarUrl(from.photo || '', bridgeBase);
  const resolvedMediaUrl = sanitizePushPhotoUrl(nested.mediaUrl || nested.imageUrl || input.mediaUrl || '');
  const pairs = {
    kind: clampPushText(input.kind || input.type || 'app', 32),
    type: clampPushText(input.type || 'generic', 32),
    title: clampPushText(input.title || 'Unibo', 80),
    body: clampPushText(input.body || input.text || 'You have a new notification', 200),
    channelId: clampPushText(input.channelId || ((input.kind === 'dm' || input.kind === 'group') ? 'unibo-messages' : 'unibo-general'), 40),
    priority: 'high',
    sound: 'default',
    clickAction: 'OPEN_UNIBO',
    convoId: clampPushText(nested.convoId || '', 80),
    groupId: clampPushText(nested.groupId || '', 80),
    groupName: clampPushText(nested.groupName || '', 64),
    collection: clampPushText(nested.collection || 'groups', 32),
    postId: clampPushText(nested.postId || '', 80),
    streamId: clampPushText(nested.streamId || '', 80),
    profileId: clampPushText(nested.profileId || from.uid || '', 80),
    notifDocId: clampPushText(nested.notifDocId || '', 80),
    senderName: clampPushText(from.name || '', 64),
    senderPhoto: resolvedSenderPhoto,
    mediaUrl: resolvedMediaUrl,
    at: clampPushText(input.at || new Date().toISOString(), 40)
  };
  for (const [key, value] of Object.entries(pairs)) {
    if (value !== '') out[key] = String(value);
  }
  // Enforce strict UTF-8 byte budget so FCM's 4096-byte total message limit can never be exceeded
  const byteSize = () => Buffer.byteLength(JSON.stringify(out), 'utf8');
  if (byteSize() > 2200 && out.body) {
    out.body = clampPushText(out.body, 100);
  }
  if (byteSize() > 2200) {
    delete out.mediaUrl;
  }
  if (byteSize() > 2200) {
    delete out.senderPhoto;
  }
  return out;
}

function getShadowConfig() {
  return {
    dbId: process.env.APPWRITE_DB_ID || 'unibo_db',
    usersTableId: process.env.APPWRITE_USERS_TABLE_ID || 'users',
    postsTableId: process.env.APPWRITE_POSTS_TABLE_ID || 'posts',
    messagesTableId: process.env.APPWRITE_MESSAGES_TABLE_ID || 'messages'
  };
}

async function upsertRowById(databases, dbId, tableId, rowId, payload) {
  try {
    await dbUpdate(databases, dbId, tableId, rowId, payload);
    return { mode: 'update', rowId };
  } catch (e) {
    if (Number(e?.code || 0) !== 404) throw e;
    const created = await dbCreate(databases, dbId, tableId, rowId, payload);
    return { mode: 'create', rowId: created.$id || rowId };
  }
}

async function mirrorEventToCoreTables(auth, { eventType, payload = {} }) {
  const { dbId, usersTableId, postsTableId, messagesTableId } = getShadowConfig();
  if (!dbId) return { mirrored: false, reason: 'missing-db-id' };

  const callerUid = String(auth?.uid || '').trim();
  if (!callerUid) return { mirrored: false, reason: 'missing-auth-uid' };
  const isAdmin = isAdminAuth(auth);

  const databases = new Databases(makeClient());
  const now = new Date().toISOString();

  if (eventType === 'user_upsert') {
    const uid = isAdmin && payload.uid ? String(payload.uid).trim() : callerUid;
    if (!uid) return { mirrored: false, reason: 'missing-uid' };
    const rowId = `u_${uid}`.slice(0, 36);
    const userPayload = await normalizePayloadForTable(dbId, usersTableId, {
      uid,
      displayName: String(payload.displayName || '').slice(0, 120),
      email: isAdmin ? String(payload.email || '') : String(auth.email || ''),
      photoURL: String(payload.photoURL || '').slice(0, 512),
      major: String(payload.major || '').slice(0, 120),
      university: String(payload.university || '').slice(0, 80),
      updatedAt: String(payload.updatedAt || now)
    });
    const result = await upsertRowById(databases, dbId, usersTableId, rowId, userPayload);
    return { mirrored: true, entity: 'user', ...result };
  }

  if (eventType === 'post_upsert') {
    const postId = String(payload.postId || '').trim().replace(/[^a-zA-Z0-9_-]/g, '');
    if (!postId) return { mirrored: false, reason: 'missing-postId' };
    const authorId = isAdmin && payload.authorId ? String(payload.authorId).trim() : callerUid;
    const rowId = `p_${postId}`.slice(0, 36);
    const postPayload = await normalizePayloadForTable(dbId, postsTableId, {
      postId,
      authorId,
      authorName: String(payload.authorName || '').slice(0, 120),
      content: String(payload.content || '').slice(0, 5000),
      mediaURL: String(payload.mediaURL || '').slice(0, 512),
      visibility: String(payload.visibility || 'public').slice(0, 32),
      createdAt: String(payload.createdAt || now),
      updatedAt: String(payload.updatedAt || now)
    });
    const result = await upsertRowById(databases, dbId, postsTableId, rowId, postPayload);
    return { mirrored: true, entity: 'post', ...result };
  }

  if (eventType === 'comment_upsert') {
    const commentId = String(payload.commentId || '').trim().replace(/[^a-zA-Z0-9_-]/g, '');
    const postId = String(payload.postId || '').trim().replace(/[^a-zA-Z0-9_-]/g, '');
    if (!commentId || !postId) return { mirrored: false, reason: 'missing-comment-or-post-id' };
    const authorId = isAdmin && payload.authorId ? String(payload.authorId).trim() : callerUid;
    const rowId = `c_${commentId}`.slice(0, 36);
    const commentPayload = await normalizePayloadForTable(dbId, messagesTableId, {
      messageType: 'comment',
      commentId,
      postId,
      authorId,
      authorName: String(payload.authorName || '').slice(0, 120),
      text: String(payload.text || '').slice(0, 2000),
      createdAt: String(payload.createdAt || now),
      updatedAt: String(payload.updatedAt || now)
    });
    const result = await upsertRowById(databases, dbId, messagesTableId, rowId, commentPayload);
    return { mirrored: true, entity: 'comment', ...result };
  }

  return { mirrored: false, reason: 'event-not-mapped' };
}

export default async ({ req, res, log, error }) => {
  const method = (req.method || 'GET').toUpperCase();
  const path = routePath(req);

  if (method === 'OPTIONS') {
    return json(req, res, 204, { ok: true });
  }

  if (method === 'GET') {
    if (path === '/avatar' || path.startsWith('/avatar/')) {
      const pathId = path.startsWith('/avatar/') ? decodeURIComponent(path.slice('/avatar/'.length).split('/')[0] || '') : '';
      const fileId = pathId || extractQueryParam(req, 'file');
      return await serveAvatarFromAppwriteStorage(req, res, fileId);
    }
    if (path.startsWith('/profile-picture/')) {
      const blobPath = decodeURIComponent(path.slice('/profile-picture/'.length));
      return await serveAzureProfileBlobProxy(req, res, blobPath);
    }
    if (path.startsWith('/media/tour360/')) {
      const fileName = decodeURIComponent(path.slice('/media/tour360/'.length));
      return await serveAzureTour360Proxy(req, res, fileName);
    }
    if (path === '/download/apk' || path === '/download/apk/') {
      return await serveLatestApkDownload(req, res, { statusOnly: false });
    }
    if (path === '/download/apk/status') {
      return await serveLatestApkDownload(req, res, { statusOnly: true });
    }
    if (path === '/feed/diagnostics') {
      const bearer = extractBearerFromHeaders(req.headers || {});
      if (!bearer) return json(req, res, 401, { ok: false, error: 'missing-auth' });
      try {
        const auth = await verifyFirebaseToken(bearer);
        if (!isAdminAuth(auth)) return json(req, res, 403, { ok: false, error: 'forbidden-admin-only' });
        const feedDb = getFeedDatabaseConfig();
        let tableCheck = { ok: false, reason: 'not-configured' };
        try {
          const store = createAppwriteImpressionStore(makeClient(), feedDb);
          tableCheck = await store.ensureReady();
        } catch (e) {
          tableCheck = { ok: false, reason: String(e?.message || e).slice(0, 140) };
        }
        return json(req, res, 200, {
          ok: true,
          route: 'feed-diagnostics',
          database: feedDb,
          tableCheck,
          config: loadRankingConfig(),
          telemetry: feedTelemetry.getSnapshot()
        });
      } catch (e) {
        return json(req, res, 401, { ok: false, error: 'invalid-auth', detail: String(e?.message || e).slice(0, 120) });
      }
    }
    const azureCfg = getAzureBlobConfig();
    const feedDbCfg = getFeedDatabaseConfig();
    return json(req, res, 200, {
      ok: true,
      service: 'unino-appwrite-bridge',
      version: FUNCTION_VERSION,
      status: 'ready',
      path,
      azureProfilePicturesReady: azureCfg.ready,
      azureContainer: azureCfg.ready ? azureCfg.container : '',
      azureMediaReady: azureCfg.ready,
      azureMediaContainer: azureCfg.ready ? azureCfg.mediaContainer : '',
      feedDatabaseId: feedDbCfg.dbId,
      routes: [
        '/push-sync', '/event-sync',
        '/feed/rank', '/feed/impressions', '/feed/feedback', '/feed/diagnostics',
        '/profile-picture', '/delete-profile-picture', '/upload-avatar', '/avatar/:fileId',
        '/media/upload-url', '/media/upload', '/media/delete', '/media/tour360/:file',
        '/landlord/residence-photo',
        '/download/apk', '/download/apk/status'
      ]
    });
  }

  if (method !== 'POST' && method !== 'DELETE') {
    return json(req, res, 405, { ok: false, error: 'method-not-allowed' });
  }

  let body = {};
  try {
    body = req.bodyRaw ? JSON.parse(req.bodyRaw) : (req.body || {});
  } catch {
    return json(req, res, 400, { ok: false, error: 'invalid-json' });
  }

  // Scoped Landlord Portal Photo Upload (preserves zero-login WhatsApp link UX with magic-byte + rate-limit + optional HMAC verification)
  if (method === 'POST' && path === '/landlord/residence-photo') {
    const clientIp = String(req?.headers?.['x-forwarded-for'] || req?.headers?.['x-real-ip'] || 'unknown').split(',')[0].trim();
    const cleanResKey = String(body.resId || '').trim().replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 80);
    if (!checkRateLimit(`landlord-ip:${clientIp}`, 30, 15 * 60 * 1000) || !checkRateLimit(`landlord-res:${cleanResKey}`, 20, 15 * 60 * 1000)) {
      return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
    }
    try {
      const linkToken = body.linkToken || req?.headers?.['x-landlord-token'] || req?.headers?.['X-Landlord-Token'] || '';
      const uploaded = await uploadLandlordResidencePhoto({ resId: body.resId, dataUrl: body.dataUrl, linkToken });
      log(`landlord-photo resId=${cleanResKey} blob=${uploaded.blobName} bytes=${uploaded.sizeBytes}`);
      return json(req, res, 200, { ok: true, route: 'landlord-residence-photo', result: uploaded });
    } catch (lErr) {
      const errMsg = String(lErr?.message || lErr);
      const status = errMsg.startsWith('forbidden-')
        ? 403
        : (errMsg.startsWith('invalid-') || errMsg.startsWith('empty-') || errMsg.startsWith('image-too-large'))
          ? 400
          : errMsg.includes('missing-azure-storage-config')
            ? 503
            : 502;
      return json(req, res, status, { ok: false, route: 'landlord-residence-photo', error: errMsg });
    }
  }

  const bearer = extractBearerFromHeaders(req.headers || {})
    || String(body.idToken || body.firebaseIdToken || body.token || '');
  if (!bearer) {
    return json(req, res, 401, {
      ok: false,
      error: 'missing-auth',
      hint: 'Provide Authorization: Bearer <firebaseIdToken>'
    });
  }

  try {
    // SECURITY: Verify strictly against server-pinned Firebase project (ignore any client-supplied firebaseApiKey)
    const auth = await verifyFirebaseToken(bearer);
    if (!isAuthorizedUniboAccount(auth)) {
      return json(req, res, 403, { ok: false, error: 'forbidden-non-student-account' });
    }

    if (method === 'POST' && path === '/profile-picture') {
      if (!checkRateLimit(`upload:${auth.uid}`, 20, 10 * 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      const { dataUrl = '', prevBlobName = '', prevPhotoUrl = '' } = body;
      if (!dataUrl) return json(req, res, 400, { ok: false, error: 'missing-data-url' });
      try {
        const uploaded = await uploadProfilePictureToAzureBlob(auth.uid, dataUrl, prevBlobName, prevPhotoUrl);
        log(`profile-picture upload uid=${auth.uid} blob=${uploaded.blobName} bytes=${uploaded.sizeBytes} prevDeleted=${uploaded.previousDeleted}`);
        return json(req, res, 200, { ok: true, route: 'profile-picture', result: uploaded });
      } catch (upErr) {
        const errMsg = String(upErr?.message || upErr);
        const status = errMsg.startsWith('invalid-') || errMsg.startsWith('empty-') || errMsg.startsWith('image-too-large')
          ? 400
          : errMsg.includes('missing-azure-storage-config')
            ? 503
            : 502;
        return json(req, res, status, { ok: false, route: 'profile-picture', error: errMsg });
      }
    }

    if ((method === 'DELETE' && path === '/profile-picture') || (method === 'POST' && path === '/delete-profile-picture')) {
      const cfg = getAzureBlobConfig();
      if (!cfg.ready) return json(req, res, 503, { ok: false, error: 'missing-azure-storage-config' });
      const { blobName = '', photoUrl = '' } = body;
      const deleted = await deleteAzureProfileBlob(cfg, auth.uid, blobName, photoUrl);
      log(`profile-picture delete uid=${auth.uid} deleted=${deleted.deleted} blob=${deleted.blobName || 'none'}`);
      return json(req, res, 200, { ok: true, route: 'delete-profile-picture', result: deleted });
    }

    if (method === 'POST' && path === '/media/upload-url') {
      if (!checkRateLimit(`media:${auth.uid}`, 40, 10 * 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      try {
        const sas = await createAzureMediaUploadSas(auth, body);
        log(`media-upload-url uid=${auth.uid} folder=${sas.folder} blob=${sas.blobName} mime=${sas.contentType}`);
        return json(req, res, 200, { ok: true, route: 'media-upload-url', result: sas });
      } catch (mErr) {
        const errMsg = String(mErr?.message || mErr);
        const status = errMsg.startsWith('forbidden-')
          ? 403
          : (errMsg.startsWith('unsupported-') || errMsg.startsWith('media-too-large') || errMsg.startsWith('invalid-'))
            ? 400
            : errMsg.includes('missing-azure-storage-config')
              ? 503
              : 502;
        return json(req, res, status, { ok: false, route: 'media-upload-url', error: errMsg });
      }
    }

    if (method === 'POST' && path === '/media/upload') {
      if (!checkRateLimit(`media:${auth.uid}`, 40, 10 * 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      try {
        const uploaded = await uploadMediaViaAzureProxy(auth, body);
        log(`media-upload-proxy uid=${auth.uid} folder=${uploaded.folder} blob=${uploaded.blobName} bytes=${uploaded.sizeBytes}`);
        return json(req, res, 200, { ok: true, route: 'media-upload', result: uploaded });
      } catch (mErr) {
        const errMsg = String(mErr?.message || mErr);
        const status = errMsg.startsWith('forbidden-')
          ? 403
          : (errMsg.startsWith('unsupported-') || errMsg.startsWith('media-proxy-too-large') || errMsg.startsWith('invalid-') || errMsg.startsWith('missing-media') || errMsg.startsWith('empty-media'))
            ? 400
            : errMsg.includes('missing-azure-storage-config')
              ? 503
              : 502;
        return json(req, res, status, { ok: false, route: 'media-upload', error: errMsg });
      }
    }

    if ((method === 'DELETE' && path === '/media') || (method === 'POST' && path === '/media/delete')) {
      const cfg = getAzureBlobConfig();
      if (!cfg.ready) return json(req, res, 503, { ok: false, error: 'missing-azure-storage-config' });
      const { blobName = '', mediaUrl = '' } = body;
      const deleted = await deleteAzureMediaBlob(cfg, auth, blobName, mediaUrl);
      log(`media-delete uid=${auth.uid} deleted=${deleted.deleted} blob=${deleted.blobName || 'none'}`);
      return json(req, res, 200, { ok: true, route: 'media-delete', result: deleted });
    }

    if (method === 'POST' && path === '/upload-avatar') {
      const { dataUrl = '', prevFileId = '', prevBlobName = '', prevPhotoUrl = '' } = body;
      if (!dataUrl) return json(req, res, 400, { ok: false, error: 'missing-data-url' });
      const azureCfg = getAzureBlobConfig();
      if (azureCfg.ready) {
        const uploaded = await uploadProfilePictureToAzureBlob(auth.uid, dataUrl, prevBlobName, prevPhotoUrl);
        log(`upload-avatar->azure uid=${auth.uid} blob=${uploaded.blobName}`);
        return json(req, res, 200, { ok: true, route: 'upload-avatar', result: uploaded });
      }
      const uploaded = await uploadAvatarBase64ToAppwriteStorage(auth.uid, dataUrl, prevFileId, getBridgePublicBaseUrl(req));
      log(`upload-avatar uid=${auth.uid} ref=${uploaded.avatarRef}`);
      return json(req, res, 200, { ok: true, route: 'upload-avatar', result: uploaded });
    }

    if (path === '/push-sync') {
      const { action = '', userId = '', token = '', platform = 'android' } = body;
      if (!['upsert', 'delete'].includes(action) || !userId || !token) {
        return json(req, res, 400, { ok: false, error: 'invalid-payload' });
      }
      if (auth.uid !== userId) return json(req, res, 403, { ok: false, error: 'uid-mismatch' });

      const result = action === 'upsert'
        ? await upsertPushTarget({ userId, token, platform })
        : await deletePushTarget({ userId, token });

      let messagingTarget = { skipped: true, reason: 'not-attempted' };
      if (action === 'upsert') {
        try {
          messagingTarget = await ensureUserPushTarget({
            firebaseUid: userId,
            token,
            platform,
            email: auth.email || '',
            providerId: body.providerId || process.env.APPWRITE_PUSH_PROVIDER_ID || DEFAULT_PUSH_PROVIDER_ID
          });
        } catch (e) {
          messagingTarget = { ok: false, reason: 'messaging-target-failed', detail: String(e?.message || e) };
        }
      } else if (action === 'delete') {
        messagingTarget = await removeUserPushTarget({ firebaseUid: userId, token });
      }

      log(`push-sync ${action} uid=${userId} targetOk=${messagingTarget?.ok !== false}`);
      const isOk = messagingTarget?.ok !== false;
      return json(req, res, isOk ? 200 : 502, { ok: isOk, route: 'push-sync', result: { pushTable: result, messagingTarget } });
    }

    if (path === '/event-sync') {
      if (!checkRateLimit(`event:${auth.uid}`, 120, 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      const { eventType = '', payload = {} } = body;
      if (!eventType) return json(req, res, 400, { ok: false, error: 'missing-event-type' });
      const eventLog = await logEvent({ uid: auth.uid, eventType, payload });
      let mirror = { mirrored: false, reason: 'not-attempted' };
      try {
        mirror = await mirrorEventToCoreTables(auth, { eventType, payload });
      } catch (e) {
        mirror = { mirrored: false, reason: 'mirror-failed', detail: String(e?.message || e) };
      }
      let push = { sent: false, reason: 'not-attempted' };
      if (eventType === 'notification_dispatch') {
        if (!checkRateLimit(`push:${auth.uid}`, 60, 60 * 1000)) {
          return json(req, res, 429, { ok: false, error: 'push-rate-limit-exceeded' });
        }
        const safePayload = payload && typeof payload === 'object' ? { ...payload } : {};
        const fromObj = safePayload.from && typeof safePayload.from === 'object' ? { ...safePayload.from } : {};
        const isAnon = Boolean(safePayload.senderAnon || fromObj.uid === 'anonymous' || fromObj.name === 'Anonymous');
        const isSelfTimetable = String(safePayload.type || '') === 'timetable' && String(safePayload.targetId || '').trim() === auth.uid;
        // Prevent sender spoofing: non-admins can only send notifications attributing themselves (or anonymous / self class reminder)
        if (!isAdminAuth(auth)) {
          fromObj.uid = isSelfTimetable ? 'timetable' : (isAnon ? 'anonymous' : auth.uid);
          if (fromObj.photo && !isAllowedMediaFetchUrl(fromObj.photo)) {
            fromObj.photo = '';
          }
          if (safePayload.mediaUrl && !isAllowedMediaFetchUrl(safePayload.mediaUrl)) {
            safePayload.mediaUrl = '';
          }
          if (safePayload.payload && typeof safePayload.payload === 'object') {
            safePayload.payload = { ...safePayload.payload };
            if (safePayload.payload.mediaUrl && !isAllowedMediaFetchUrl(safePayload.payload.mediaUrl)) {
              safePayload.payload.mediaUrl = '';
            }
            if (safePayload.payload.imageUrl && !isAllowedMediaFetchUrl(safePayload.payload.imageUrl)) {
              safePayload.payload.imageUrl = '';
            }
          }
        }
        safePayload.from = fromObj;
        try {
          const flatData = flattenNotificationData(safePayload, getBridgePublicBaseUrl(req));
          push = await dispatchPushViaMessaging({
            targetFirebaseUid: String(safePayload.targetId || '').trim(),
            title: String(safePayload.title || safePayload.type || 'Unibo').slice(0, 80),
            body: String(safePayload.body || safePayload.text || 'You have a new notification').slice(0, 300),
            data: flatData,
            mediaUrl: String(flatData.mediaUrl || '').trim()
          });
        } catch (e) {
          push = { sent: false, reason: 'push-dispatch-failed', detail: String(e?.message || e) };
        }
      }
      log(`event-sync ${eventType} uid=${auth.uid}`);
      return json(req, res, 200, { ok: true, route: 'event-sync', result: { eventLog, mirror, push } });
    }

    if (method === 'POST' && path === '/feed/feedback') {
      if (!checkRateLimit(`feed-fb:${auth.uid}`, 120, 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      const allowedOutcomes = new Set(['click', 'like', 'comment', 'hide', 'dismiss', 'report']);
      const outcomeType = String(body.outcomeType || '').trim().toLowerCase();
      const postId = String(body.postId || '').trim().replace(/[^a-zA-Z0-9_.:-]/g, '').slice(0, 80);
      if (!postId || !allowedOutcomes.has(outcomeType)) {
        return json(req, res, 400, { ok: false, route: 'feed-feedback', error: 'invalid-feedback-payload' });
      }
      try {
        const store = createAppwriteImpressionStore(makeClient(), getFeedDatabaseConfig(), getAppwriteConfig());
        await store.ensureReady().catch(() => {});
        const resFb = await store.recordFeedbackOutcome({
          userId: auth.uid,
          postId,
          outcomeType,
          authorId: String(body.authorId || '').trim(),
          primaryTopic: String(body.primaryTopic || '').trim(),
          category: String(body.category || '').trim(),
          sessionId: String(body.sessionId || '').trim(),
          rankPosition: Number(body.rankPosition || 0),
          nowIso: new Date().toISOString()
        });
        feedTelemetry.recordFeedback(outcomeType, true);
        return json(req, res, 200, { ok: true, route: 'feed-feedback', result: resFb });
      } catch (fbErr) {
        feedTelemetry.recordFeedback(outcomeType, false);
        return json(req, res, 502, { ok: false, route: 'feed-feedback', error: 'feedback-storage-error', detail: String(fbErr?.message || fbErr).slice(0, 140) });
      }
    }

    if (method === 'POST' && path === '/feed/impressions') {
      if (!checkRateLimit(`feed-imp:${auth.uid}`, 120, 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      const events = Array.isArray(body.events) ? body.events : [];
      if (!events.length) {
        return json(req, res, 200, { ok: true, route: 'feed-impressions', result: { recorded: 0, deduplicated: 0, rejected: 0 } });
      }
      try {
        const cfg = loadRankingConfig();
        const store = createAppwriteImpressionStore(makeClient(), getFeedDatabaseConfig(), getAppwriteConfig());
        const result = await recordImpressionBatch(store, {
          userId: auth.uid,
          sessionId: String(body.sessionId || '').trim(),
          events,
          config: cfg.impressions,
          telemetry: feedTelemetry
        });
        log(`feed-impressions uid=${auth.uid} recorded=${result.recorded} dedup=${result.deduplicated} rej=${result.rejected} fail=${result.failed} mFail=${result.metricsFailures}`);
        return json(req, res, 200, { ok: true, route: 'feed-impressions', result });
      } catch (impErr) {
        feedTelemetry.recordImpressionBatchOutcome({ totalIn: events.length, failed: events.length });
        error(`feed-impressions error uid=${auth.uid}: ${impErr?.message || impErr}`);
        return json(req, res, 502, {
          ok: false,
          route: 'feed-impressions',
          error: 'impressions-storage-error',
          detail: String(impErr?.message || impErr).slice(0, 160)
        });
      }
    }

    if (method === 'POST' && path === '/feed/rank') {
      if (!checkRateLimit(`feed-rank:${auth.uid}`, 90, 60 * 1000)) {
        return json(req, res, 429, { ok: false, error: 'rate-limit-exceeded' });
      }
      const rankStartMs = Date.now();
      const candidates = Array.isArray(body.candidates) ? body.candidates.slice(0, 200) : [];
      if (!candidates.length) {
        return json(req, res, 200, {
          ok: true,
          route: 'feed-rank',
          result: { orderedIds: [], hasMore: false, nextExcludeIds: [], poolStats: { eligibleCount: 0, returnedCount: 0 } }
        });
      }
      const candidateIds = candidates.map(c => String(c?.id || '')).filter(Boolean);
      let exposureCtx = { impressionsByPostId: {}, metricsByPostId: {}, feedbackRows: [], storageReady: false };
      try {
        const store = createAppwriteImpressionStore(makeClient(), getFeedDatabaseConfig(), getAppwriteConfig());
        exposureCtx = await loadExposureContextForRanking(store, auth.uid, candidateIds);
      } catch (e) {
        exposureCtx = { impressionsByPostId: {}, metricsByPostId: {}, feedbackRows: [], storageReady: false, detail: String(e?.message || e).slice(0, 120) };
      }

      // If Appwrite DB is cold/unavailable, gracefully merge optional local seen fallback so user still avoids repeats
      let effectiveImpressions = exposureCtx.impressionsByPostId || {};
      if (!exposureCtx.storageReady && body.localSeenFallback && typeof body.localSeenFallback === 'object') {
        effectiveImpressions = {};
        for (const [pid, entry] of Object.entries(body.localSeenFallback)) {
          if (!pid || !entry) continue;
          const cnt = Math.max(0, Math.min(500, Number(entry.v || entry.impressionCount || 0)));
          if (cnt > 0) {
            const lastMs = Number(entry.t || 0);
            effectiveImpressions[pid] = {
              postId: pid,
              impressionCount: cnt,
              lastSeenAt: lastMs > 0 ? new Date(lastMs).toISOString() : null
            };
          }
        }
      }

      const isAdmin = isAdminAuth(auth);
      const wantDiag = Boolean(body.includeDiagnostics && isAdmin);
      const ranked = rankFeed(auth.uid, candidates, {
        impressionsByPostId: effectiveImpressions,
        metricsByPostId: exposureCtx.metricsByPostId || {},
        feedbackRows: exposureCtx.feedbackRows || [],
        hiddenPostIds: Array.isArray(body.hiddenPostIds) ? body.hiddenPostIds.slice(0, 200) : [],
        userProfile: body.userProfile && typeof body.userProfile === 'object' ? body.userProfile : {},
        interactionProfile: body.interactionProfile && typeof body.interactionProfile === 'object' ? body.interactionProfile : {},
        lens: String(body.lens || 'all'),
        sessionId: String(body.sessionId || `s_${Date.now()}`),
        excludeIds: Array.isArray(body.excludeIds) ? body.excludeIds.slice(0, 500) : [],
        previousTopIds: Array.isArray(body.previousTopIds) ? body.previousTopIds.slice(0, 30) : [],
        pageSize: Number(body.pageSize || candidates.length),
        isRefresh: Boolean(body.isRefresh),
        isAdmin,
        includeDiagnostics: wantDiag
      });

      const latencyMs = Date.now() - rankStartMs;
      const unseenRatio = ranked.poolStats.lensCount > 0
        ? ranked.poolStats.unseenInPool / ranked.poolStats.lensCount
        : 0;
      feedTelemetry.recordRankingOutcome({
        latencyMs,
        candidatesIn: candidates.length,
        unseenRatio,
        degraded: !exposureCtx.storageReady,
        scoredItems: ranked._scoredItems || []
      });

      log(`feed-rank uid=${auth.uid} in=${candidates.length} out=${ranked.orderedIds.length} unseen=${ranked.poolStats.unseenInPool} dbOk=${exposureCtx.storageReady} ms=${latencyMs}`);
      return json(req, res, 200, {
        ok: true,
        route: 'feed-rank',
        result: {
          orderedIds: ranked.orderedIds,
          hasMore: ranked.hasMore,
          nextExcludeIds: ranked.nextExcludeIds,
          poolStats: ranked.poolStats,
          storageReady: exposureCtx.storageReady,
          latencyMs,
          ...(wantDiag && ranked.diagnostics ? { diagnostics: ranked.diagnostics } : {})
        }
      });
    }

    return json(req, res, 404, { ok: false, error: 'route-not-found', path });
  } catch (e) {
    const msg = String(e?.message || e);
    if (msg.includes('Firebase token lookup failed') || msg.includes('Invalid Firebase token')) {
      return json(req, res, 401, {
        ok: false,
        error: 'invalid-auth',
        detail: msg,
        hint: 'Use a valid Firebase ID token for the Unibo project'
      });
    }
    error(`bridge-error: ${e?.message || e}`);
    return json(req, res, 500, { ok: false, error: 'internal', detail: String(e?.message || e) });
  }
};
