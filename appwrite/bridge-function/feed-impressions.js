/**
 * Unibo Post Exposure Tracking & Metrics Store (Phase 2)
 *
 * Targets Appwrite Production TablesDB (`6b1403310038964263a0`) with:
 *  - `post_impressions`: unique `(userId, postId)` via deterministic `$id` + Unique index
 *  - `post_metrics`: aggregate `totalImpressions` & `uniqueViewers` per `postId`
 *
 * Enforces server-side visibility/dwell validation, session & retry deduplication,
 * and minimum cross-session cooldowns so technical rebuilds/retries never inflate counts.
 */

import crypto from 'node:crypto';
import { Databases, Query, IndexType } from 'node-appwrite';
import { DEFAULT_RANKING_CONFIG } from './feed-ranking-config.js';

export const DEFAULT_FEED_DB_ID = '6b1403310038964263a0';
export const POST_IMPRESSIONS_TABLE_ID = 'post_impressions';
export const POST_METRICS_TABLE_ID = 'post_metrics';

let _tablesEnsured = false;
let _tablesEnsurePromise = null;

export function getFeedDatabaseConfig() {
  return {
    dbId: String(process.env.APPWRITE_FEED_DB_ID || DEFAULT_FEED_DB_ID).trim(),
    impressionsTableId: String(process.env.APPWRITE_IMPRESSIONS_TABLE_ID || POST_IMPRESSIONS_TABLE_ID).trim(),
    metricsTableId: String(process.env.APPWRITE_METRICS_TABLE_ID || POST_METRICS_TABLE_ID).trim()
  };
}

/**
 * Deterministic row ID for `(userId, postId)` — guarantees O(1) lookup and atomic duplicate prevention
 * alongside Appwrite's Unique index on `(userId, postId)`.
 */
export function buildImpressionRowId(userId = '', postId = '') {
  const hash = crypto.createHash('sha1').update(`${String(userId)}:${String(postId)}`).digest('hex').slice(0, 28);
  return `imp_${hash}`;
}

export function buildMetricsRowId(postId = '') {
  const hash = crypto.createHash('sha1').update(`post:${String(postId)}`).digest('hex').slice(0, 28);
  return `pm_${hash}`;
}

function sanitizeId(raw = '', max = 80) {
  return String(raw || '').trim().replace(/[^a-zA-Z0-9_.:-]/g, '').slice(0, max);
}

/**
 * Lazily ensures `post_impressions` and `post_metrics` tables, columns, and unique/key indexes exist
 * in Appwrite TablesDB (`6b1403310038964263a0`). Gracefully no-ops if tables already exist or if the
 * API key only has row read/write scopes.
 */
export async function ensureFeedTables(databases, cfg = getFeedDatabaseConfig()) {
  if (_tablesEnsured) return { ok: true, cached: true };
  if (_tablesEnsurePromise) return _tablesEnsurePromise;

  _tablesEnsurePromise = (async () => {
    const safeRun = async (fn) => {
      try {
        return await fn();
      } catch (e) {
        const code = Number(e?.code || 0);
        if (code === 409) return null; // Already exists
        throw e;
      }
    };

    try {
      // 1. post_impressions table
      let impExists = false;
      try {
        await databases.getCollection(cfg.dbId, cfg.impressionsTableId);
        impExists = true;
      } catch (e) {
        if (Number(e?.code || 0) !== 404) throw e;
      }

      if (!impExists) {
        await safeRun(() => databases.createCollection(cfg.dbId, cfg.impressionsTableId, 'Post Impressions', [], false, true));
        await Promise.allSettled([
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'userId', 64, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'postId', 80, true)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.impressionsTableId, 'impressionCount', true, 0, 1000000)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.impressionsTableId, 'firstSeenAt', true)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.impressionsTableId, 'lastSeenAt', true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'lastSessionId', 64, false, '')),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'lastEventKey', 80, false, '')),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.impressionsTableId, 'lastDwellMs', false, 0, 600000, 0)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.impressionsTableId, 'totalDwellMs', false, 0, 100000000, 0))
        ]);
        // Brief pause for Appwrite attribute readiness before creating indexes
        await new Promise(r => setTimeout(r, 1200));
        await Promise.allSettled([
          safeRun(() => databases.createIndex(cfg.dbId, cfg.impressionsTableId, 'uniq_user_post', IndexType.Unique, ['userId', 'postId'])),
          safeRun(() => databases.createIndex(cfg.dbId, cfg.impressionsTableId, 'idx_user_last_seen', IndexType.Key, ['userId', 'lastSeenAt'], ['ASC', 'DESC'])),
          safeRun(() => databases.createIndex(cfg.dbId, cfg.impressionsTableId, 'idx_post_id', IndexType.Key, ['postId']))
        ]);
      }

      // 2. post_metrics table
      let metExists = false;
      try {
        await databases.getCollection(cfg.dbId, cfg.metricsTableId);
        metExists = true;
      } catch (e) {
        if (Number(e?.code || 0) !== 404) throw e;
      }

      if (!metExists) {
        await safeRun(() => databases.createCollection(cfg.dbId, cfg.metricsTableId, 'Post Metrics', [], false, true));
        await Promise.allSettled([
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.metricsTableId, 'postId', 80, true)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.metricsTableId, 'totalImpressions', true, 0, 100000000)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.metricsTableId, 'uniqueViewers', true, 0, 100000000)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.metricsTableId, 'lastImpressionAt', true))
        ]);
        await new Promise(r => setTimeout(r, 1200));
        await safeRun(() => databases.createIndex(cfg.dbId, cfg.metricsTableId, 'uniq_post_id', IndexType.Unique, ['postId']));
      }

      _tablesEnsured = true;
      return { ok: true, ensured: true };
    } catch (e) {
      // Non-fatal if key lacks schema scopes while tables already exist in Console
      return { ok: false, reason: String(e?.message || e).slice(0, 160) };
    } finally {
      _tablesEnsurePromise = null;
    }
  })();

  return _tablesEnsurePromise;
}

/**
 * Creates a clean storage adapter backed by Appwrite `Databases` (TablesDB compatible)
 * so unit tests can also inject an in-memory adapter with identical semantics.
 */
export function createAppwriteImpressionStore(client, cfg = getFeedDatabaseConfig()) {
  const databases = new Databases(client);

  return {
    cfg,
    async ensureReady() {
      return ensureFeedTables(databases, cfg);
    },

    async getImpression(userId, postId) {
      const rowId = buildImpressionRowId(userId, postId);
      try {
        return await databases.getDocument(cfg.dbId, cfg.impressionsTableId, rowId);
      } catch (e) {
        if (Number(e?.code || 0) === 404) return null;
        throw e;
      }
    },

    async upsertImpression(userId, postId, data, { isCreate = false } = {}) {
      const rowId = buildImpressionRowId(userId, postId);
      if (isCreate) {
        try {
          return await databases.createDocument(cfg.dbId, cfg.impressionsTableId, rowId, data);
        } catch (e) {
          if (Number(e?.code || 0) === 409) {
            return await databases.updateDocument(cfg.dbId, cfg.impressionsTableId, rowId, data);
          }
          throw e;
        }
      }
      return await databases.updateDocument(cfg.dbId, cfg.impressionsTableId, rowId, data);
    },

    async listUserImpressions(userId, postIds = []) {
      const cleanUserId = sanitizeId(userId, 64);
      if (!cleanUserId) return {};
      const out = {};
      const uniqueIds = Array.from(new Set((postIds || []).map(id => sanitizeId(id, 80)).filter(Boolean)));

      // Single indexed read: fetch user's most recent 250 impressions in 1 query (O(1) DB reads on serverless tier)
      const queries = [Query.equal('userId', cleanUserId), Query.limit(250)];
      if (uniqueIds.length > 0 && uniqueIds.length <= 100) {
        queries.push(Query.equal('postId', uniqueIds));
      } else {
        queries.push(Query.orderDesc('lastSeenAt'));
      }

      const res = await databases.listDocuments(cfg.dbId, cfg.impressionsTableId, queries);
      const rows = Array.isArray(res?.documents) ? res.documents : (Array.isArray(res?.rows) ? res.rows : []);
      for (const row of rows) {
        if (row?.postId) out[row.postId] = row;
      }
      return out;
    },

    async getMetrics(postId) {
      const rowId = buildMetricsRowId(postId);
      try {
        return await databases.getDocument(cfg.dbId, cfg.metricsTableId, rowId);
      } catch (e) {
        if (Number(e?.code || 0) === 404) return null;
        throw e;
      }
    },

    async upsertMetrics(postId, data, { isCreate = false } = {}) {
      const rowId = buildMetricsRowId(postId);
      if (isCreate) {
        try {
          return await databases.createDocument(cfg.dbId, cfg.metricsTableId, rowId, data);
        } catch (e) {
          if (Number(e?.code || 0) === 409) {
            return await databases.updateDocument(cfg.dbId, cfg.metricsTableId, rowId, data);
          }
          throw e;
        }
      }
      return await databases.updateDocument(cfg.dbId, cfg.metricsTableId, rowId, data);
    },

    async listPostMetrics(postIds = []) {
      const out = {};
      const uniqueIds = Array.from(new Set((postIds || []).map(id => sanitizeId(id, 80)).filter(Boolean))).slice(0, 100);
      if (!uniqueIds.length) return out;
      const res = await databases.listDocuments(cfg.dbId, cfg.metricsTableId, [
        Query.equal('postId', uniqueIds),
        Query.limit(100)
      ]);
      const rows = Array.isArray(res?.documents) ? res.documents : (Array.isArray(res?.rows) ? res.rows : []);
      for (const row of rows) {
        if (row?.postId) out[row.postId] = row;
      }
      return out;
    }
  };
}

/**
 * Records a validated batch of visible feed impressions for `userId`.
 *
 * Rules enforced server-side:
 *  - Only counts genuinely visible impressions (`visibleRatio >= 0.5`, `visibleMs >= 800`)
 *  - Deduplicates identical `(userId, postId)` within the same batch
 *  - Deduplicates technical re-renders / retries sharing the same `sessionId` or `eventKey`
 *  - Enforces minimum cross-session re-impression cooldown (`60s` default) to prevent artificial inflation
 *  - Tracks both aggregate `totalImpressions` and `uniqueViewers` per post without confusing the two
 */
export async function recordImpressionBatch(store, {
  userId,
  sessionId = '',
  events = [],
  nowMs = Date.now(),
  config = DEFAULT_RANKING_CONFIG.impressions
} = {}) {
  const cleanUserId = sanitizeId(userId, 64);
  if (!cleanUserId) throw new Error('missing-user-id');

  const cleanSessionId = sanitizeId(sessionId || `sess_${nowMs}`, 64);
  const maxBatch = Math.max(1, Number(config.maxBatchSize || 30));
  const minVisibleRatio = Number(config.minVisibleRatio ?? 0.5);
  const minDwellMs = Number(config.minDwellMs ?? 800);
  const maxDwellMs = Number(config.maxDwellMs ?? 120000);
  const minCooldownMs = Number(config.minReimpressionCooldownMs ?? 60000);
  const maxCount = Number(config.maxImpressionCount ?? 10000);

  const rawList = Array.isArray(events) ? events.slice(0, maxBatch) : [];
  if (!rawList.length) {
    return { recorded: 0, deduplicated: 0, rejected: 0, results: [] };
  }

  if (typeof store.ensureReady === 'function') {
    await store.ensureReady().catch(() => {});
  }

  // Deduplicate postIds within the same incoming batch (keep highest dwell)
  const dedupedBatch = new Map();
  let deduplicated = 0;
  let rejected = 0;

  for (const ev of rawList) {
    const postId = sanitizeId(ev?.postId || '', 80);
    if (!postId) {
      rejected += 1;
      continue;
    }
    const visibleRatio = Number(ev?.visibleRatio ?? 1);
    const visibleMs = Number(ev?.visibleMs ?? ev?.dwellMs ?? 0);
    if (!Number.isFinite(visibleRatio) || visibleRatio < minVisibleRatio || !Number.isFinite(visibleMs) || visibleMs < minDwellMs) {
      rejected += 1;
      continue;
    }
    const clampedDwell = Math.min(maxDwellMs, Math.max(minDwellMs, Math.round(visibleMs)));
    const eventKey = sanitizeId(ev?.eventKey || `${cleanSessionId}:${postId}`, 80);
    const prev = dedupedBatch.get(postId);
    if (prev) {
      deduplicated += 1;
      if (clampedDwell > prev.dwellMs) {
        dedupedBatch.set(postId, { postId, dwellMs: clampedDwell, eventKey });
      }
    } else {
      dedupedBatch.set(postId, { postId, dwellMs: clampedDwell, eventKey });
    }
  }

  const nowIso = new Date(nowMs).toISOString();
  let recorded = 0;
  const results = [];

  for (const item of dedupedBatch.values()) {
    const existing = await store.getImpression(cleanUserId, item.postId);

    if (existing) {
      const prevSession = String(existing.lastSessionId || '');
      const prevEventKey = String(existing.lastEventKey || '');
      const prevSeenMs = Date.parse(String(existing.lastSeenAt || '')) || 0;
      const elapsedMs = prevSeenMs > 0 ? (nowMs - prevSeenMs) : Infinity;

      // Technical retry / DOM rebuild / same-session / cooldown deduplication
      if (
        (item.eventKey && prevEventKey && item.eventKey === prevEventKey) ||
        (cleanSessionId && prevSession && cleanSessionId === prevSession) ||
        (elapsedMs >= 0 && elapsedMs < minCooldownMs)
      ) {
        deduplicated += 1;
        results.push({
          postId: item.postId,
          status: 'deduplicated',
          impressionCount: Number(existing.impressionCount || 1)
        });
        continue;
      }

      const nextCount = Math.min(maxCount, Number(existing.impressionCount || 0) + 1);
      const nextTotalDwell = Math.min(100000000, Number(existing.totalDwellMs || 0) + item.dwellMs);

      await store.upsertImpression(cleanUserId, item.postId, {
        userId: cleanUserId,
        postId: item.postId,
        impressionCount: nextCount,
        firstSeenAt: existing.firstSeenAt || nowIso,
        lastSeenAt: nowIso,
        lastSessionId: cleanSessionId,
        lastEventKey: item.eventKey,
        lastDwellMs: item.dwellMs,
        totalDwellMs: nextTotalDwell
      }, { isCreate: false });

      // Update aggregate post_metrics: +1 totalImpressions, +0 uniqueViewers (user already seen)
      await incrementPostMetrics(store, item.postId, { isNewUniqueViewer: false, nowIso });

      recorded += 1;
      results.push({ postId: item.postId, status: 'incremented', impressionCount: nextCount });
    } else {
      await store.upsertImpression(cleanUserId, item.postId, {
        userId: cleanUserId,
        postId: item.postId,
        impressionCount: 1,
        firstSeenAt: nowIso,
        lastSeenAt: nowIso,
        lastSessionId: cleanSessionId,
        lastEventKey: item.eventKey,
        lastDwellMs: item.dwellMs,
        totalDwellMs: item.dwellMs
      }, { isCreate: true });

      // Update aggregate post_metrics: +1 totalImpressions, +1 uniqueViewers
      await incrementPostMetrics(store, item.postId, { isNewUniqueViewer: true, nowIso });

      recorded += 1;
      results.push({ postId: item.postId, status: 'created', impressionCount: 1 });
    }
  }

  return { recorded, deduplicated, rejected, results };
}

async function incrementPostMetrics(store, postId, { isNewUniqueViewer = false, nowIso = new Date().toISOString() } = {}) {
  try {
    const existing = await store.getMetrics(postId);
    if (existing) {
      await store.upsertMetrics(postId, {
        postId,
        totalImpressions: Number(existing.totalImpressions || 0) + 1,
        uniqueViewers: Number(existing.uniqueViewers || 0) + (isNewUniqueViewer ? 1 : 0),
        lastImpressionAt: nowIso
      }, { isCreate: false });
    } else {
      await store.upsertMetrics(postId, {
        postId,
        totalImpressions: 1,
        uniqueViewers: 1,
        lastImpressionAt: nowIso
      }, { isCreate: true });
    }
  } catch (_) {
    // Aggregate metrics update is best-effort and must never fail impression recording
  }
}

/**
 * Fetches exposure & aggregate metric maps in 2 batched indexed queries total for `/feed/rank`.
 * Never fails the feed if Appwrite TablesDB is temporarily degraded or initializing.
 */
export async function loadExposureContextForRanking(store, userId, candidatePostIds = []) {
  try {
    if (typeof store.ensureReady === 'function') {
      await store.ensureReady().catch(() => {});
    }
    const [impressionsByPostId, metricsByPostId] = await Promise.all([
      store.listUserImpressions(userId, candidatePostIds).catch(() => ({})),
      store.listPostMetrics(candidatePostIds).catch(() => ({}))
    ]);
    return { impressionsByPostId, metricsByPostId, storageReady: true };
  } catch (e) {
    return {
      impressionsByPostId: {},
      metricsByPostId: {},
      storageReady: false,
      detail: String(e?.message || e).slice(0, 140)
    };
  }
}
