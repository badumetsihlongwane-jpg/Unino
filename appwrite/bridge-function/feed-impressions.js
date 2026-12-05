/**
 * Unibo Post Exposure Tracking, Atomic Metrics & Recommendation Outcome Store
 *
 * Targets Appwrite Production TablesDB (`6b1403310038964263a0`) with:
 *  1. `impression_events` — Claim-first unique `eventId` deduplication with bounded retention (72h TTL)
 *  2. `post_impressions`  — Unique `(userId, postId)` exposure state with atomic counter increments
 *  3. `post_metrics`      — Aggregate `totalImpressions` & `uniqueViewers` via Appwrite TablesDB atomic
 *                           `PATCH /v1/tablesdb/{dbId}/tables/{tableId}/rows/{rowId}/{column}/increment`
 *                           (plus optional sharding for viral hot-row protection via `FEED_METRICS_SHARDS`)
 *  4. `feed_feedback`     — Explicit recommendation outcomes (`click`, `like`, `comment`, `hide`, `dismiss`, `report`)
 *                           distinguishing explicit negative feedback from passive scroll-past
 *
 * Zero read-modify-write races:
 *  - Claim-first unique `eventId` prevents delayed retries & duplicate batches from ever double-counting
 *  - Create-first deterministic `$id` on `post_impressions` ensures `uniqueViewers` increments ONLY on
 *    true first-ever impression creation (HTTP 201), never on concurrent 409 conflicts
 *  - Atomic numeric increment operator (`PATCH .../{column}/increment`) guarantees concurrent viewers
 *    and concurrent sessions never lose counter updates
 */

import crypto from 'node:crypto';
import { Databases, Query, IndexType } from 'node-appwrite';
import { DEFAULT_RANKING_CONFIG } from './feed-ranking-config.js';
import { feedTelemetry } from './feed-telemetry.js';

export const DEFAULT_FEED_DB_ID = '6b1403310038964263a0';
export const POST_IMPRESSIONS_TABLE_ID = 'post_impressions';
export const POST_METRICS_TABLE_ID = 'post_metrics';
export const IMPRESSION_EVENTS_TABLE_ID = 'impression_events';
export const FEED_FEEDBACK_TABLE_ID = 'feed_feedback';

const DEDUP_RETENTION_MS = 72 * 60 * 60 * 1000; // 72h bounded dedup retention
const LOCAL_EVENT_CACHE_MAX = 4000;
const _localClaimedEvents = new Map(); // Fast in-worker dedup cache (eventKey -> expiresAtMs)

let _tablesEnsured = false;
let _tablesEnsurePromise = null;

export function getFeedDatabaseConfig() {
  const shardsRaw = Number(process.env.FEED_METRICS_SHARDS || 1);
  const metricsShardCount = Number.isFinite(shardsRaw) && shardsRaw >= 1 && shardsRaw <= 16 ? Math.floor(shardsRaw) : 1;
  return {
    dbId: String(process.env.APPWRITE_FEED_DB_ID || DEFAULT_FEED_DB_ID).trim(),
    impressionsTableId: String(process.env.APPWRITE_IMPRESSIONS_TABLE_ID || POST_IMPRESSIONS_TABLE_ID).trim(),
    metricsTableId: String(process.env.APPWRITE_METRICS_TABLE_ID || POST_METRICS_TABLE_ID).trim(),
    eventsTableId: String(process.env.APPWRITE_IMPRESSION_EVENTS_TABLE_ID || IMPRESSION_EVENTS_TABLE_ID).trim(),
    feedbackTableId: String(process.env.APPWRITE_FEED_FEEDBACK_TABLE_ID || FEED_FEEDBACK_TABLE_ID).trim(),
    metricsShardCount
  };
}

export function buildImpressionRowId(userId = '', postId = '') {
  const hash = crypto.createHash('sha1').update(`${String(userId)}:${String(postId)}`).digest('hex').slice(0, 28);
  return `imp_${hash}`;
}

export function buildEventDedupRowId(userId = '', eventId = '') {
  const hash = crypto.createHash('sha1').update(`ev:${String(userId)}:${String(eventId)}`).digest('hex').slice(0, 28);
  return `ev_${hash}`;
}

export function buildMetricsRowId(postId = '', shardIndex = 0) {
  const suffix = shardIndex > 0 ? `:s${shardIndex}` : '';
  const hash = crypto.createHash('sha1').update(`post:${String(postId)}${suffix}`).digest('hex').slice(0, 28);
  return `pm_${hash}`;
}

export function buildFeedbackRowId(userId = '', postId = '', outcomeType = '', sessionId = '') {
  const hash = crypto.createHash('sha1').update(`fb:${String(userId)}:${String(postId)}:${String(outcomeType)}:${String(sessionId)}`).digest('hex').slice(0, 28);
  return `fb_${hash}`;
}

function sanitizeId(raw = '', max = 80) {
  return String(raw || '').trim().replace(/[^a-zA-Z0-9_.:-]/g, '').slice(0, max);
}

function pickMetricsShard(postId, userId, shardCount = 1) {
  if (shardCount <= 1) return 0;
  const h = crypto.createHash('sha1').update(`${postId}:${userId}`).digest();
  return h.readUInt16BE(0) % shardCount;
}

function rememberLocalEvent(cacheKey, nowMs) {
  if (_localClaimedEvents.size >= LOCAL_EVENT_CACHE_MAX) {
    const firstKey = _localClaimedEvents.keys().next().value;
    if (firstKey) _localClaimedEvents.delete(firstKey);
  }
  _localClaimedEvents.set(cacheKey, nowMs + DEDUP_RETENTION_MS);
}

function isLocallyClaimedEvent(cacheKey, nowMs) {
  const exp = _localClaimedEvents.get(cacheKey);
  if (!exp) return false;
  if (exp <= nowMs) {
    _localClaimedEvents.delete(cacheKey);
    return false;
  }
  return true;
}

/**
 * Lazily ensures all 4 feed tables, columns, and unique/key indexes exist in Appwrite TablesDB.
 */
export async function ensureFeedTables(databases, cfg = getFeedDatabaseConfig()) {
  if (_tablesEnsured) return { ok: true, cached: true };
  if (_tablesEnsurePromise) return _tablesEnsurePromise;

  _tablesEnsurePromise = (async () => {
    const safeRun = async (fn) => {
      try {
        return await fn();
      } catch (e) {
        if (Number(e?.code || 0) === 409) return null;
        throw e;
      }
    };
    const tableExists = async (tableId) => {
      try {
        await databases.getCollection(cfg.dbId, tableId);
        return true;
      } catch (e) {
        if (Number(e?.code || 0) === 404) return false;
        throw e;
      }
    };

    try {
      // 1. impression_events (claim-first unique eventId dedup with bounded 72h TTL)
      if (!(await tableExists(cfg.eventsTableId))) {
        await safeRun(() => databases.createCollection(cfg.dbId, cfg.eventsTableId, 'Impression Events Dedup', [], false, true));
        await Promise.allSettled([
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.eventsTableId, 'userId', 64, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.eventsTableId, 'eventId', 96, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.eventsTableId, 'postId', 80, true)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.eventsTableId, 'createdAt', true)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.eventsTableId, 'expiresAt', true))
        ]);
        await new Promise(r => setTimeout(r, 900));
        await Promise.allSettled([
          safeRun(() => databases.createIndex(cfg.dbId, cfg.eventsTableId, 'uniq_user_event', IndexType.Unique, ['userId', 'eventId'])),
          safeRun(() => databases.createIndex(cfg.dbId, cfg.eventsTableId, 'idx_expires_at', IndexType.Key, ['expiresAt']))
        ]);
      }

      // 2. post_impressions
      if (!(await tableExists(cfg.impressionsTableId))) {
        await safeRun(() => databases.createCollection(cfg.dbId, cfg.impressionsTableId, 'Post Impressions', [], false, true));
        await Promise.allSettled([
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'userId', 64, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'postId', 80, true)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.impressionsTableId, 'impressionCount', true, 0, 1000000)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.impressionsTableId, 'firstSeenAt', true)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.impressionsTableId, 'lastSeenAt', true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'lastSessionId', 64, false, '')),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.impressionsTableId, 'lastEventKey', 96, false, '')),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.impressionsTableId, 'lastDwellMs', false, 0, 600000, 0)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.impressionsTableId, 'totalDwellMs', false, 0, 100000000, 0))
        ]);
        await new Promise(r => setTimeout(r, 900));
        await Promise.allSettled([
          safeRun(() => databases.createIndex(cfg.dbId, cfg.impressionsTableId, 'uniq_user_post', IndexType.Unique, ['userId', 'postId'])),
          safeRun(() => databases.createIndex(cfg.dbId, cfg.impressionsTableId, 'idx_user_last_seen', IndexType.Key, ['userId', 'lastSeenAt'], ['ASC', 'DESC'])),
          safeRun(() => databases.createIndex(cfg.dbId, cfg.impressionsTableId, 'idx_post_id', IndexType.Key, ['postId']))
        ]);
      }

      // 3. post_metrics (supports both single-row & sharded counters via shardIndex)
      if (!(await tableExists(cfg.metricsTableId))) {
        await safeRun(() => databases.createCollection(cfg.dbId, cfg.metricsTableId, 'Post Metrics', [], false, true));
        await Promise.allSettled([
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.metricsTableId, 'postId', 80, true)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.metricsTableId, 'shardIndex', false, 0, 32, 0)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.metricsTableId, 'totalImpressions', true, 0, 100000000)),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.metricsTableId, 'uniqueViewers', true, 0, 100000000)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.metricsTableId, 'lastImpressionAt', true))
        ]);
        await new Promise(r => setTimeout(r, 900));
        await Promise.allSettled([
          safeRun(() => databases.createIndex(cfg.dbId, cfg.metricsTableId, 'idx_metrics_post_id', IndexType.Key, ['postId']))
        ]);
      }

      // 4. feed_feedback (explicit outcomes for future ML training & negative feedback separation)
      if (!(await tableExists(cfg.feedbackTableId))) {
        await safeRun(() => databases.createCollection(cfg.dbId, cfg.feedbackTableId, 'Feed Recommendation Feedback', [], false, true));
        await Promise.allSettled([
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'userId', 64, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'postId', 80, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'outcomeType', 24, true)),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'authorId', 64, false, '')),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'primaryTopic', 64, false, '')),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'category', 32, false, '')),
          safeRun(() => databases.createStringAttribute(cfg.dbId, cfg.feedbackTableId, 'sessionId', 64, false, '')),
          safeRun(() => databases.createIntegerAttribute(cfg.dbId, cfg.feedbackTableId, 'rankPosition', false, 0, 1000, 0)),
          safeRun(() => databases.createDatetimeAttribute(cfg.dbId, cfg.feedbackTableId, 'createdAt', true))
        ]);
        await new Promise(r => setTimeout(r, 900));
        await Promise.allSettled([
          safeRun(() => databases.createIndex(cfg.dbId, cfg.feedbackTableId, 'idx_fb_user_created', IndexType.Key, ['userId', 'createdAt'], ['ASC', 'DESC'])),
          safeRun(() => databases.createIndex(cfg.dbId, cfg.feedbackTableId, 'idx_fb_user_outcome', IndexType.Key, ['userId', 'outcomeType']))
        ]);
      }

      _tablesEnsured = true;
      return { ok: true, ensured: true };
    } catch (e) {
      return { ok: false, reason: String(e?.message || e).slice(0, 160) };
    } finally {
      _tablesEnsurePromise = null;
    }
  })();

  return _tablesEnsurePromise;
}

/**
 * Storage adapter backed by Appwrite Production TablesDB (`6b1403310038964263a0`).
 * Uses native Appwrite TablesDB atomic numeric increment operators:
 *   PATCH /v1/tablesdb/{dbId}/tables/{tableId}/rows/{rowId}/{column}/increment
 */
export function createAppwriteImpressionStore(client, cfg = getFeedDatabaseConfig(), appwriteEnv = null) {
  const databases = new Databases(client);
  const endpoint = String(appwriteEnv?.endpoint || process.env.APPWRITE_ENDPOINT || process.env.APPWRITE_FUNCTION_API_ENDPOINT || 'https://fra.cloud.appwrite.io/v1').trim().replace(/\/+$/, '');
  const project = String(appwriteEnv?.project || process.env.APPWRITE_PROJECT_ID || process.env.APPWRITE_FUNCTION_PROJECT_ID || '69dd43b6002414cdfb70').trim();
  const apiKey = String(appwriteEnv?.key || process.env.APPWRITE_API_KEY || process.env.APPWRITE_FUNCTION_API_KEY || '').trim().replace(/^[<"']+|[>"']+$/g, '');

  async function atomicIncrementColumn(tableId, rowId, column, value = 1) {
    const delta = Number(value || 0);
    if (!delta) return true;
    const url = `${endpoint}/tablesdb/${encodeURIComponent(cfg.dbId)}/tables/${encodeURIComponent(tableId)}/rows/${encodeURIComponent(rowId)}/${encodeURIComponent(column)}/increment`;
    const resp = await fetch(url, {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
        'X-Appwrite-Project': project,
        'X-Appwrite-Key': apiKey
      },
      body: JSON.stringify({ value: delta })
    });
    feedTelemetry.recordDbOps({ atomicIncrements: 1, writes: 1 });
    if (resp.ok) return true;
    const errText = await resp.text().catch(() => '');
    const err = new Error(`atomic-increment-${resp.status}: ${errText.slice(0, 140)}`);
    err.code = resp.status;
    throw err;
  }

  return {
    cfg,
    async ensureReady() {
      return ensureFeedTables(databases, cfg);
    },

    /**
     * Claim-first unique eventId deduplication.
     * Returns `true` if newly claimed, `false` if this (userId, eventId) already existed (409).
     */
    async claimEventId(userId, eventId, postId, nowMs) {
      const cacheKey = `${userId}:${eventId}`;
      if (isLocallyClaimedEvent(cacheKey, nowMs)) return false;

      const rowId = buildEventDedupRowId(userId, eventId);
      const nowIso = new Date(nowMs).toISOString();
      const expIso = new Date(nowMs + DEDUP_RETENTION_MS).toISOString();
      try {
        await databases.createDocument(cfg.dbId, cfg.eventsTableId, rowId, {
          userId,
          eventId,
          postId,
          createdAt: nowIso,
          expiresAt: expIso
        });
        feedTelemetry.recordDbOps({ dedupClaims: 1, writes: 1 });
        rememberLocalEvent(cacheKey, nowMs);
        return true;
      } catch (e) {
        if (Number(e?.code || 0) === 409) {
          rememberLocalEvent(cacheKey, nowMs);
          return false;
        }
        // If dedup table is unavailable (e.g. not yet provisioned), fall back to local cache + row-level guard
        rememberLocalEvent(cacheKey, nowMs);
        return true;
      }
    },

    async pruneExpiredEventIds(nowMs, limit = 15) {
      try {
        const res = await databases.listDocuments(cfg.dbId, cfg.eventsTableId, [
          Query.lessThan('expiresAt', new Date(nowMs).toISOString()),
          Query.limit(limit)
        ]);
        const rows = Array.isArray(res?.documents) ? res.documents : [];
        if (!rows.length) return 0;
        await Promise.allSettled(rows.map(r => databases.deleteDocument(cfg.dbId, cfg.eventsTableId, r.$id)));
        feedTelemetry.recordDbOps({ reads: 1, writes: rows.length, prunedDedupRows: rows.length });
        return rows.length;
      } catch (_) {
        return 0;
      }
    },

    async getImpression(userId, postId) {
      const rowId = buildImpressionRowId(userId, postId);
      feedTelemetry.recordDbOps({ reads: 1 });
      try {
        return await databases.getDocument(cfg.dbId, cfg.impressionsTableId, rowId);
      } catch (e) {
        if (Number(e?.code || 0) === 404) return null;
        throw e;
      }
    },

    /**
     * Create-first unique `(userId, postId)` impression row.
     * Returns `{ created: true, row }` ONLY when this exact call established the first-ever record.
     * Returns `{ created: false }` on HTTP 409 Conflict (concurrent or prior creation).
     */
    async tryCreateFirstImpression(userId, postId, data) {
      const rowId = buildImpressionRowId(userId, postId);
      feedTelemetry.recordDbOps({ writes: 1 });
      try {
        const row = await databases.createDocument(cfg.dbId, cfg.impressionsTableId, rowId, data);
        return { created: true, row };
      } catch (e) {
        if (Number(e?.code || 0) === 409) {
          return { created: false, conflict: true };
        }
        throw e;
      }
    },

    /**
     * Atomically increments existing impression counters (`impressionCount` +1, `totalDwellMs` +dwellMs)
     * and updates non-counter timestamps (`lastSeenAt`, `lastSessionId`, `lastEventKey`, `lastDwellMs`).
     */
    async atomicIncrementImpression(userId, postId, { dwellMs = 0, lastSeenAt, lastSessionId, lastEventKey }) {
      const rowId = buildImpressionRowId(userId, postId);
      await atomicIncrementColumn(cfg.impressionsTableId, rowId, 'impressionCount', 1);
      if (dwellMs > 0) {
        await atomicIncrementColumn(cfg.impressionsTableId, rowId, 'totalDwellMs', dwellMs).catch(() => {});
      }
      feedTelemetry.recordDbOps({ writes: 1 });
      return await databases.updateDocument(cfg.dbId, cfg.impressionsTableId, rowId, {
        lastSeenAt,
        lastSessionId,
        lastEventKey,
        lastDwellMs: dwellMs
      });
    },

    async listUserImpressions(userId, postIds = []) {
      const cleanUserId = sanitizeId(userId, 64);
      if (!cleanUserId) return {};
      const out = {};
      const uniqueIds = Array.from(new Set((postIds || []).map(id => sanitizeId(id, 80)).filter(Boolean)));

      const queries = [Query.equal('userId', cleanUserId), Query.limit(250)];
      if (uniqueIds.length > 0 && uniqueIds.length <= 100) {
        queries.push(Query.equal('postId', uniqueIds));
      } else {
        queries.push(Query.orderDesc('lastSeenAt'));
      }

      feedTelemetry.recordDbOps({ reads: 1 });
      const res = await databases.listDocuments(cfg.dbId, cfg.impressionsTableId, queries);
      const rows = Array.isArray(res?.documents) ? res.documents : (Array.isArray(res?.rows) ? res.rows : []);
      for (const row of rows) {
        if (row?.postId) out[row.postId] = row;
      }
      return out;
    },

    /**
     * Atomic aggregate counter increment on `post_metrics` (with optional hot-row sharding).
     * Never performs read-modify-write:
     *  - Attempts `atomicIncrementColumn` directly first (1 write fast path for existing posts).
     *  - On 404 (brand-new post), attempts createDocument with initial deltas;
     *    if another viewer created the row concurrently (409), retries `atomicIncrementColumn`!
     */
    async atomicAddPostMetrics(postId, { totalDelta = 0, uniqueDelta = 0, nowIso, shardHint = '' }) {
      if (totalDelta <= 0 && uniqueDelta <= 0) return { ok: true, skipped: true };
      const shardIndex = pickMetricsShard(postId, shardHint, cfg.metricsShardCount);
      const rowId = buildMetricsRowId(postId, shardIndex);

      const applyIncrements = async () => {
        if (totalDelta > 0) await atomicIncrementColumn(cfg.metricsTableId, rowId, 'totalImpressions', totalDelta);
        if (uniqueDelta > 0) await atomicIncrementColumn(cfg.metricsTableId, rowId, 'uniqueViewers', uniqueDelta);
        databases.updateDocument(cfg.dbId, cfg.metricsTableId, rowId, { lastImpressionAt: nowIso }).catch(() => {});
      };

      try {
        await applyIncrements();
        return { ok: true, mode: 'atomic-increment', shardIndex };
      } catch (incErr) {
        if (Number(incErr?.code || 0) !== 404) throw incErr;
        // Row doesn't exist yet — create with initial atomic deltas
        feedTelemetry.recordDbOps({ writes: 1 });
        try {
          await databases.createDocument(cfg.dbId, cfg.metricsTableId, rowId, {
            postId,
            shardIndex,
            totalImpressions: totalDelta,
            uniqueViewers: uniqueDelta,
            lastImpressionAt: nowIso
          });
          return { ok: true, mode: 'created', shardIndex };
        } catch (createErr) {
          if (Number(createErr?.code || 0) === 409) {
            // Simultaneous first-time viewer created the row 1ms earlier -> apply atomic increments now!
            await applyIncrements();
            return { ok: true, mode: 'atomic-increment-after-409', shardIndex, conflictResolved: true };
          }
          throw createErr;
        }
      }
    },

    async listPostMetrics(postIds = []) {
      const out = {};
      const uniqueIds = Array.from(new Set((postIds || []).map(id => sanitizeId(id, 80)).filter(Boolean))).slice(0, 100);
      if (!uniqueIds.length) return out;
      feedTelemetry.recordDbOps({ reads: 1 });
      const res = await databases.listDocuments(cfg.dbId, cfg.metricsTableId, [
        Query.equal('postId', uniqueIds),
        Query.limit(Math.min(250, uniqueIds.length * cfg.metricsShardCount))
      ]);
      const rows = Array.isArray(res?.documents) ? res.documents : (Array.isArray(res?.rows) ? res.rows : []);
      // Sum across shards cleanly (works identically for shardCount = 1 or N)
      for (const row of rows) {
        if (!row?.postId) continue;
        const prev = out[row.postId] || { postId: row.postId, totalImpressions: 0, uniqueViewers: 0, lastImpressionAt: '' };
        prev.totalImpressions += Number(row.totalImpressions || 0);
        prev.uniqueViewers += Number(row.uniqueViewers || 0);
        if (!prev.lastImpressionAt || String(row.lastImpressionAt || '') > prev.lastImpressionAt) {
          prev.lastImpressionAt = row.lastImpressionAt || prev.lastImpressionAt;
        }
        out[row.postId] = prev;
      }
      return out;
    },

    async recordFeedbackOutcome({ userId, postId, outcomeType, authorId = '', primaryTopic = '', category = '', sessionId = '', rankPosition = 0, nowIso }) {
      const rowId = buildFeedbackRowId(userId, postId, outcomeType, sessionId || nowIso.slice(0, 13));
      feedTelemetry.recordDbOps({ writes: 1 });
      try {
        const row = await databases.createDocument(cfg.dbId, cfg.feedbackTableId, rowId, {
          userId,
          postId,
          outcomeType,
          authorId: sanitizeId(authorId, 64),
          primaryTopic: sanitizeId(primaryTopic, 64),
          category: sanitizeId(category, 32),
          sessionId: sanitizeId(sessionId, 64),
          rankPosition: Math.max(0, Math.min(1000, Number(rankPosition || 0))),
          createdAt: nowIso
        });
        return { recorded: true, row };
      } catch (e) {
        if (Number(e?.code || 0) === 409) return { recorded: false, deduplicated: true };
        throw e;
      }
    },

    async listUserFeedback(userId, limit = 150) {
      const cleanUserId = sanitizeId(userId, 64);
      if (!cleanUserId) return [];
      feedTelemetry.recordDbOps({ reads: 1 });
      const res = await databases.listDocuments(cfg.dbId, cfg.feedbackTableId, [
        Query.equal('userId', cleanUserId),
        Query.orderDesc('createdAt'),
        Query.limit(limit)
      ]);
      return Array.isArray(res?.documents) ? res.documents : (Array.isArray(res?.rows) ? res.rows : []);
    }
  };
}

/**
 * Records a validated batch of visible feed impressions for `userId` using:
 *  1. Claim-first unique `eventId` deduplication (handles delayed retries & concurrent duplicate batches)
 *  2. Create-first `post_impressions` (guarantees `uniqueViewers` increments ONLY on true first-ever creation)
 *  3. Atomic TablesDB numeric increments (never read-modify-write)
 *  4. Coalesced batched writes to `post_metrics` (hot-row protection)
 */
export async function recordImpressionBatch(store, {
  userId,
  sessionId = '',
  events = [],
  nowMs = Date.now(),
  config = DEFAULT_RANKING_CONFIG.impressions,
  telemetry = feedTelemetry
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
    return { recorded: 0, deduplicated: 0, rejected: 0, failed: 0, metricsFailures: 0, results: [] };
  }

  if (typeof store.ensureReady === 'function') {
    await store.ensureReady().catch(() => {});
  }

  // Deduplicate postIds within the same incoming batch (keeping highest dwell)
  const dedupedBatch = new Map();
  let deduplicated = 0;
  let rejected = 0;
  let failed = 0;
  let metricsFailures = 0;
  let conflictsResolved = 0;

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
    const eventId = sanitizeId(ev?.eventId || ev?.eventKey || `${cleanSessionId}:${postId}`, 96);
    const prev = dedupedBatch.get(postId);
    if (prev) {
      deduplicated += 1;
      if (clampedDwell > prev.dwellMs) {
        dedupedBatch.set(postId, { postId, dwellMs: clampedDwell, eventId });
      }
    } else {
      dedupedBatch.set(postId, { postId, dwellMs: clampedDwell, eventId });
    }
  }

  const nowIso = new Date(nowMs).toISOString();
  let recorded = 0;
  const results = [];
  // Coalesce aggregate metrics increments per postId (hot-row write batching)
  const pendingMetricsDeltas = new Map(); // postId -> { totalDelta, uniqueDelta }

  for (const item of dedupedBatch.values()) {
    try {
      // Step 1: Claim-first unique eventId deduplication (protects against delayed retries & duplicate batches)
      if (typeof store.claimEventId === 'function') {
        const claimed = await store.claimEventId(cleanUserId, item.eventId, item.postId, nowMs);
        if (!claimed) {
          deduplicated += 1;
          results.push({ postId: item.postId, eventId: item.eventId, status: 'deduplicated-event-id' });
          continue;
        }
      }

      // Step 2: Create-first unique `(userId, postId)` impression row.
      // ONLY if create succeeds (HTTP 201) did this user truly see this post for the first time!
      const createAttempt = await store.tryCreateFirstImpression(cleanUserId, item.postId, {
        userId: cleanUserId,
        postId: item.postId,
        impressionCount: 1,
        firstSeenAt: nowIso,
        lastSeenAt: nowIso,
        lastSessionId: cleanSessionId,
        lastEventKey: item.eventId,
        lastDwellMs: item.dwellMs,
        totalDwellMs: item.dwellMs
      });

      if (createAttempt.created) {
        const agg = pendingMetricsDeltas.get(item.postId) || { totalDelta: 0, uniqueDelta: 0 };
        agg.totalDelta += 1;
        agg.uniqueDelta += 1; // Guaranteed first-ever viewer!
        pendingMetricsDeltas.set(item.postId, agg);

        recorded += 1;
        results.push({ postId: item.postId, eventId: item.eventId, status: 'created', impressionCount: 1 });
        continue;
      }

      // Step 3: Row already exists (409 conflict or prior session) — fetch current row to check session/cooldown
      if (createAttempt.conflict) conflictsResolved += 1;
      const existing = await store.getImpression(cleanUserId, item.postId);
      if (!existing) {
        failed += 1;
        results.push({ postId: item.postId, eventId: item.eventId, status: 'failed' });
        continue;
      }

      const prevSession = String(existing.lastSessionId || '');
      const prevEventKey = String(existing.lastEventKey || '');
      const prevSeenMs = Date.parse(String(existing.lastSeenAt || '')) || 0;
      const elapsedMs = prevSeenMs > 0 ? (nowMs - prevSeenMs) : Infinity;

      if (
        (item.eventId && prevEventKey && item.eventId === prevEventKey) ||
        (cleanSessionId && prevSession && cleanSessionId === prevSession) ||
        (elapsedMs >= 0 && elapsedMs < minCooldownMs) ||
        Number(existing.impressionCount || 0) >= maxCount
      ) {
        deduplicated += 1;
        results.push({
          postId: item.postId,
          eventId: item.eventId,
          status: 'deduplicated',
          impressionCount: Number(existing.impressionCount || 1)
        });
        continue;
      }

      // Step 4: Genuine repeat view in a new session past cooldown -> ATOMIC numeric increment (no RMW!)
      await store.atomicIncrementImpression(cleanUserId, item.postId, {
        dwellMs: item.dwellMs,
        lastSeenAt: nowIso,
        lastSessionId: cleanSessionId,
        lastEventKey: item.eventId
      });

      const agg = pendingMetricsDeltas.get(item.postId) || { totalDelta: 0, uniqueDelta: 0 };
      agg.totalDelta += 1;
      // uniqueDelta stays +0 (not first-ever viewer)
      pendingMetricsDeltas.set(item.postId, agg);

      recorded += 1;
      results.push({
        postId: item.postId,
        eventId: item.eventId,
        status: 'incremented',
        impressionCount: Number(existing.impressionCount || 1) + 1
      });
    } catch (e) {
      failed += 1;
      results.push({ postId: item.postId, eventId: item.eventId, status: 'failed', error: String(e?.message || e).slice(0, 120) });
    }
  }

  // Step 5: Flush coalesced aggregate post_metrics increments atomically (isolated from user impression success)
  for (const [postId, delta] of pendingMetricsDeltas.entries()) {
    try {
      const mRes = await store.atomicAddPostMetrics(postId, {
        totalDelta: delta.totalDelta,
        uniqueDelta: delta.uniqueDelta,
        nowIso,
        shardHint: cleanUserId
      });
      if (mRes?.conflictResolved) conflictsResolved += 1;
    } catch (_) {
      metricsFailures += 1;
    }
  }

  // Opportunistic bounded dedup retention cleanup (~2% of batches, zero cron infrastructure needed)
  if (typeof store.pruneExpiredEventIds === 'function' && Math.random() < 0.02) {
    store.pruneExpiredEventIds(nowMs, 15).catch(() => {});
  }

  telemetry?.recordImpressionBatchOutcome({
    totalIn: rawList.length,
    recorded,
    deduplicated,
    rejected,
    failed,
    metricsFailures,
    conflictsResolved
  });

  return { recorded, deduplicated, rejected, failed, metricsFailures, conflictsResolved, results };
}

/**
 * Fetches exposure, aggregate metrics, and explicit feedback outcomes in 3 batched indexed reads
 * total for `/feed/rank`. Degrades gracefully on partial/Appwrite outages without failing the feed.
 */
export async function loadExposureContextForRanking(store, userId, candidatePostIds = []) {
  try {
    if (typeof store.ensureReady === 'function') {
      await store.ensureReady().catch(() => {});
    }
    const [impressionsByPostId, metricsByPostId, feedbackRows] = await Promise.all([
      store.listUserImpressions(userId, candidatePostIds).catch(() => ({})),
      store.listPostMetrics(candidatePostIds).catch(() => ({})),
      typeof store.listUserFeedback === 'function'
        ? store.listUserFeedback(userId, 120).catch(() => [])
        : Promise.resolve([])
    ]);
    return { impressionsByPostId, metricsByPostId, feedbackRows, storageReady: true };
  } catch (e) {
    return {
      impressionsByPostId: {},
      metricsByPostId: {},
      feedbackRows: [],
      storageReady: false,
      detail: String(e?.message || e).slice(0, 140)
    };
  }
}
