import test from 'node:test';
import assert from 'node:assert/strict';
import handler from '../appwrite/bridge-function/index.js';
import {
  rankFeed,
  createFeedRanker,
  inferPostCategory
} from '../appwrite/bridge-function/feed-ranking-engine.js';
import {
  buildImpressionRowId,
  buildEventDedupRowId,
  buildMetricsRowId,
  recordImpressionBatch
} from '../appwrite/bridge-function/feed-impressions.js';
import { createFeedTelemetry } from '../appwrite/bridge-function/feed-telemetry.js';

const NOW = Date.parse('2026-12-05T14:00:00.000Z');
const hoursAgo = (h) => NOW - h * 3600 * 1000;
const minsAgo = (m) => NOW - m * 60 * 1000;

function makePost(id, overrides = {}) {
  return {
    id,
    authorId: `author_${id}`,
    content: `Campus update for ${id}`,
    createdAt: hoursAgo(4),
    likesCount: 2,
    reactionsCount: 2,
    commentsCount: 0,
    moduleTags: [],
    hashTags: [],
    visibility: 'public',
    ...overrides
  };
}

function makeMemoryImpressionStore({ shardCount = 1, simulateAsync = false } = {}) {
  const impressions = new Map();
  const metricShards = new Map(); // rowId -> row
  const claimedEvents = new Map(); // rowId -> { userId, eventId, postId, expiresAtMs }
  const feedback = [];

  const maybeYield = async () => {
    if (simulateAsync) await Promise.resolve();
  };

  const pickShard = (postId, hint) => {
    if (shardCount <= 1) return 0;
    let sum = 0;
    const s = `${postId}:${hint || ''}`;
    for (let i = 0; i < s.length; i++) sum = (sum * 31 + s.charCodeAt(i)) >>> 0;
    return sum % shardCount;
  };

  const aggregateMetricsForPost = (postId) => {
    let found = false;
    let totalImpressions = 0;
    let uniqueViewers = 0;
    let lastImpressionAt = '';
    let activeShards = 0;
    for (const row of metricShards.values()) {
      if (row.postId !== postId) continue;
      found = true;
      activeShards += 1;
      totalImpressions += Number(row.totalImpressions || 0);
      uniqueViewers += Number(row.uniqueViewers || 0);
      if (!lastImpressionAt || String(row.lastImpressionAt || '') > lastImpressionAt) {
        lastImpressionAt = row.lastImpressionAt || lastImpressionAt;
      }
    }
    return found ? { postId, totalImpressions, uniqueViewers, lastImpressionAt, activeShards } : null;
  };

  return {
    impressions,
    metricShards,
    claimedEvents,
    feedback,
    async ensureReady() { return { ok: true }; },
    async claimEventId(userId, eventId, postId, nowMs) {
      const key = buildEventDedupRowId(userId, eventId);
      const existing = claimedEvents.get(key);
      if (existing && existing.expiresAtMs > nowMs) return false;
      // Atomic synchronous claim before yielding (mirrors Appwrite unique $id createDocument 201 vs 409)
      claimedEvents.set(key, { userId, eventId, postId, expiresAtMs: nowMs + 72 * 3600 * 1000 });
      await maybeYield();
      return true;
    },
    async getImpression(userId, postId) {
      await maybeYield();
      const row = impressions.get(buildImpressionRowId(userId, postId));
      return row ? { ...row } : null;
    },
    async tryCreateFirstImpression(userId, postId, data) {
      const key = buildImpressionRowId(userId, postId);
      if (impressions.has(key)) {
        await maybeYield();
        return { created: false, conflict: true };
      }
      // Atomic synchronous insert before yielding (mirrors Appwrite unique $id HTTP 201 vs 409)
      impressions.set(key, { $id: key, ...data });
      await maybeYield();
      return { created: true, row: { ...impressions.get(key) } };
    },
    async atomicIncrementImpression(userId, postId, { dwellMs = 0, lastSeenAt, lastSessionId, lastEventKey }) {
      await maybeYield();
      const key = buildImpressionRowId(userId, postId);
      const row = impressions.get(key);
      if (!row) throw Object.assign(new Error('not found'), { code: 404 });
      row.impressionCount = Number(row.impressionCount || 0) + 1;
      row.totalDwellMs = Number(row.totalDwellMs || 0) + Number(dwellMs || 0);
      row.lastDwellMs = Number(dwellMs || 0);
      row.lastSeenAt = lastSeenAt;
      row.lastSessionId = lastSessionId;
      row.lastEventKey = lastEventKey;
      return { ...row };
    },
    async listUserImpressions(userId) {
      await maybeYield();
      const out = {};
      for (const row of impressions.values()) {
        if (row.userId === userId) out[row.postId] = { ...row };
      }
      return out;
    },
    async atomicAddPostMetrics(postId, { totalDelta = 0, uniqueDelta = 0, nowIso, shardHint = '' }) {
      const shardIndex = pickShard(postId, shardHint);
      const rowId = buildMetricsRowId(postId, shardIndex);
      await maybeYield();
      // Atomic server-side increment or create-on-first-write (zero read-modify-write loss)
      const prev = metricShards.get(rowId);
      if (!prev) {
        metricShards.set(rowId, {
          $id: rowId,
          postId,
          shardIndex,
          totalImpressions: Number(totalDelta || 0),
          uniqueViewers: Number(uniqueDelta || 0),
          lastImpressionAt: nowIso
        });
        return { ok: true, mode: 'created', shardIndex };
      }
      prev.totalImpressions += Number(totalDelta || 0);
      prev.uniqueViewers += Number(uniqueDelta || 0);
      prev.lastImpressionAt = nowIso;
      return { ok: true, mode: 'atomic-increment', shardIndex };
    },
    async getMetrics(postId) {
      await maybeYield();
      return aggregateMetricsForPost(postId);
    },
    async listPostMetrics(postIds) {
      await maybeYield();
      const out = {};
      for (const id of postIds) {
        const agg = aggregateMetricsForPost(id);
        if (agg) out[id] = agg;
      }
      return out;
    },
    async recordFeedbackOutcome(payload) {
      await maybeYield();
      feedback.push({ ...payload });
      return { recorded: true, row: payload };
    },
    async listUserFeedback(userId) {
      await maybeYield();
      return feedback.filter(f => f.userId === userId);
    }
  };
}

// ─── Scenario 1: Unseen post X outranks post Y seen 5 times ───
test('Scenario 1: Unseen Post X ranks ahead of Post Y seen 5 times', () => {
  const postX = makePost('post_x', { createdAt: hoursAgo(8), likesCount: 2 });
  const postY = makePost('post_y', { createdAt: hoursAgo(4), likesCount: 15, commentsCount: 4 });

  const result = rankFeed('user_a', [postY, postX], {
    nowMs: NOW,
    sessionId: 'sess_1',
    impressionsByPostId: {
      post_y: { userId: 'user_a', postId: 'post_y', impressionCount: 5, lastSeenAt: new Date(minsAgo(20)).toISOString() }
    },
    isAdmin: true,
    includeDiagnostics: true
  });

  assert.equal(result.orderedIds[0], 'post_x');
  assert.equal(result.orderedIds[1], 'post_y');
  assert.ok(result.diagnostics[0].exposurePenalty > 0);
  assert.ok(result.diagnostics[1].exposurePenalty < 0);
});

// ─── Scenario 2: Brand-new post receives freshness advantage ───
test('Scenario 2: Brand-new post receives clear freshness advantage over older unseen post', () => {
  const freshPost = makePost('post_fresh', { createdAt: minsAgo(8), likesCount: 1 });
  const olderPost = makePost('post_old', { createdAt: hoursAgo(48), likesCount: 3 });

  const result = rankFeed('user_a', [olderPost, freshPost], {
    nowMs: NOW,
    sessionId: 'sess_2',
    isAdmin: true,
    includeDiagnostics: true
  });

  assert.equal(result.orderedIds[0], 'post_fresh');
  const freshDiag = result.diagnostics.find(d => d.postId === 'post_fresh');
  const oldDiag = result.diagnostics.find(d => d.postId === 'post_old');
  assert.ok(freshDiag.freshness > oldDiag.freshness + 30);
});

// ─── Scenario 3: Liked post / liked topic receives personal relevance boost ───
test('Scenario 3: Post liked by user and posts matching user liked topics receive interest boost', () => {
  const likedRefPost = makePost('post_liked_ref', {
    authorId: 'author_cs',
    moduleTags: ['CMPG211'],
    hashTags: ['coding'],
    likes: ['user_a'],
    createdAt: hoursAgo(20)
  });
  const matchingTopicPost = makePost('post_topic_match', {
    authorId: 'author_other1',
    moduleTags: ['CMPG211'],
    hashTags: ['coding'],
    createdAt: hoursAgo(6)
  });
  const unrelatedPost = makePost('post_unrelated', {
    authorId: 'author_other2',
    moduleTags: ['LAW111'],
    hashTags: ['moot'],
    createdAt: hoursAgo(6)
  });

  const result = rankFeed('user_a', [unrelatedPost, matchingTopicPost, likedRefPost], {
    nowMs: NOW,
    sessionId: 'sess_3',
    isAdmin: true,
    includeDiagnostics: true
  });

  const matchDiag = result.diagnostics.find(d => d.postId === 'post_topic_match');
  const unrelDiag = result.diagnostics.find(d => d.postId === 'post_unrelated');
  const likedDiag = result.diagnostics.find(d => d.postId === 'post_liked_ref');
  assert.ok(matchDiag.interest > unrelDiag.interest, 'Matching liked topic/module must outscore unrelated post on interest');
  assert.equal(likedDiag.likedByUser, true);
  assert.ok(likedDiag.interest > unrelDiag.interest, 'Directly liked post must receive personal interest boost');
});

// ─── Scenario 4: Globally popular post does NOT automatically beat every unseen post ───
test('Scenario 4: Viral post already seen multiple times does not bury fresh unseen post', () => {
  const viralSeenPost = makePost('post_viral', {
    createdAt: hoursAgo(10),
    likesCount: 450,
    reactionsCount: 520,
    commentsCount: 140
  });
  const unseenNormalPost = makePost('post_unseen', {
    createdAt: hoursAgo(2),
    likesCount: 2,
    commentsCount: 1
  });

  const result = rankFeed('user_a', [viralSeenPost, unseenNormalPost], {
    nowMs: NOW,
    sessionId: 'sess_4',
    impressionsByPostId: {
      post_viral: { userId: 'user_a', postId: 'post_viral', impressionCount: 2, lastSeenAt: new Date(hoursAgo(1)).toISOString() }
    },
    isAdmin: true,
    includeDiagnostics: true
  });

  assert.equal(result.orderedIds[0], 'post_unseen');
  const viralDiag = result.diagnostics.find(d => d.postId === 'post_viral');
  assert.ok(viralDiag.engagement <= 24, 'Engagement boost must be capped so viral posts cannot dominate');
});

// ─── Scenario 5: When only previously seen posts remain, feed still functions (adaptive relaxation) ───
test('Scenario 5: All-seen candidate pool returns full feed with relaxed exposure penalty (never empty)', () => {
  const posts = [
    makePost('p1', { createdAt: hoursAgo(12) }),
    makePost('p2', { createdAt: hoursAgo(14) }),
    makePost('p3', { createdAt: hoursAgo(16) })
  ];
  const impressions = {
    p1: { userId: 'user_a', postId: 'p1', impressionCount: 4, lastSeenAt: new Date(minsAgo(15)).toISOString() },
    p2: { userId: 'user_a', postId: 'p2', impressionCount: 2, lastSeenAt: new Date(hoursAgo(18)).toISOString() },
    p3: { userId: 'user_a', postId: 'p3', impressionCount: 1, lastSeenAt: new Date(hoursAgo(40)).toISOString() }
  };

  const result = rankFeed('user_a', posts, {
    nowMs: NOW,
    sessionId: 'sess_5',
    impressionsByPostId: impressions,
    isAdmin: true,
    includeDiagnostics: true
  });

  assert.equal(result.orderedIds.length, 3, 'Feed must never be artificially empty when only seen posts exist');
  assert.ok(result.poolStats.poolRelaxationFactor < 1.0, 'Small/zero unseen ratio must relax exposure penalty');
  assert.equal(result.orderedIds[0], 'p3', 'Least-seen & least-recently-seen post should surface first');
});

// ─── Scenario 6: Among repeated posts, fewer personal impressions rank higher ───
test('Scenario 6: Among repeated posts, lower personal impression count ranks higher', () => {
  const posts = [
    makePost('seen_6', { createdAt: hoursAgo(10) }),
    makePost('seen_1', { createdAt: hoursAgo(10) }),
    makePost('seen_3', { createdAt: hoursAgo(10) })
  ];
  const impressions = {
    seen_6: { userId: 'user_a', postId: 'seen_6', impressionCount: 6, lastSeenAt: new Date(hoursAgo(6)).toISOString() },
    seen_3: { userId: 'user_a', postId: 'seen_3', impressionCount: 3, lastSeenAt: new Date(hoursAgo(6)).toISOString() },
    seen_1: { userId: 'user_a', postId: 'seen_1', impressionCount: 1, lastSeenAt: new Date(hoursAgo(6)).toISOString() }
  };

  const result = rankFeed('user_a', posts, {
    nowMs: NOW,
    sessionId: 'sess_6',
    impressionsByPostId: impressions
  });

  assert.deepEqual(result.orderedIds, ['seen_1', 'seen_3', 'seen_6']);
});

// ─── Scenario 7: Repeated refreshes rotate sequence when alternative posts exist ───
test('Scenario 7: Consecutive refreshes do not continually return an identical top sequence', () => {
  const posts = Array.from({ length: 10 }, (_, i) =>
    makePost(`p_${i}`, { createdAt: hoursAgo(5), likesCount: 4 })
  );

  const first = rankFeed('user_a', posts, {
    nowMs: NOW,
    sessionId: 'refresh_1',
    isRefresh: false
  });
  const second = rankFeed('user_a', posts, {
    nowMs: NOW + 5000,
    sessionId: 'refresh_2',
    isRefresh: true,
    previousTopIds: first.orderedIds.slice(0, 4)
  });

  assert.notDeepEqual(second.orderedIds.slice(0, 4), first.orderedIds.slice(0, 4));
  assert.notEqual(second.orderedIds[0], first.orderedIds[0]);
});

// ─── Scenario 8: Pagination introduces zero duplicate posts across pages ───
test('Scenario 8: Cursor pagination via excludeIds produces zero overlapping duplicates', () => {
  const posts = Array.from({ length: 12 }, (_, i) =>
    makePost(`page_p_${i}`, { createdAt: hoursAgo(i + 1) })
  );

  const page1 = rankFeed('user_a', posts, { nowMs: NOW, sessionId: 'pag_s1', pageSize: 5 });
  const page2 = rankFeed('user_a', posts, {
    nowMs: NOW,
    sessionId: 'pag_s1',
    pageSize: 5,
    excludeIds: page1.nextExcludeIds
  });
  const page3 = rankFeed('user_a', posts, {
    nowMs: NOW,
    sessionId: 'pag_s1',
    pageSize: 5,
    excludeIds: page2.nextExcludeIds
  });

  assert.equal(page1.orderedIds.length, 5);
  assert.equal(page1.hasMore, true);
  assert.equal(page2.orderedIds.length, 5);
  assert.equal(page2.hasMore, true);
  assert.equal(page3.orderedIds.length, 2);
  assert.equal(page3.hasMore, false);

  const all = [...page1.orderedIds, ...page2.orderedIds, ...page3.orderedIds];
  assert.equal(new Set(all).size, 12, 'No duplicates allowed across pages');
});

// ─── Scenario 9: Impression deduplication, technical retries, visibility gating & unique viewers ───
test('Scenario 9: Technical retries/sub-threshold views do not double-count; 5 real sessions => impressionCount=5 & uniqueViewers=1', async () => {
  const store = makeMemoryImpressionStore();

  // Sub-threshold visibility (<50%) and dwell (<800ms) must be rejected
  const badRes = await recordImpressionBatch(store, {
    userId: 'user_a',
    sessionId: 's_bad',
    nowMs: NOW,
    events: [
      { postId: 'post_456', visibleRatio: 0.2, visibleMs: 1200 },
      { postId: 'post_456', visibleRatio: 0.9, visibleMs: 300 }
    ]
  });
  assert.equal(badRes.recorded, 0);
  assert.equal(badRes.rejected, 2);

  // Simulate 5 genuine separate viewing sessions spaced 10 minutes apart, with duplicate retries inside each session
  for (let i = 1; i <= 5; i++) {
    const t = NOW + i * 10 * 60 * 1000;
    const r1 = await recordImpressionBatch(store, {
      userId: 'user_a',
      sessionId: `sess_${i}`,
      nowMs: t,
      events: [
        { postId: 'post_456', eventKey: `sess_${i}:post_456`, visibleRatio: 0.8, visibleMs: 1500 },
        // Duplicate inside same batch (DOM rebuild)
        { postId: 'post_456', eventKey: `sess_${i}:post_456`, visibleRatio: 0.8, visibleMs: 1500 }
      ]
    });
    assert.equal(r1.recorded, 1);
    assert.equal(r1.deduplicated, 1);

    // Network retry 2 seconds later with same sessionId / eventKey must be deduplicated
    const retry = await recordImpressionBatch(store, {
      userId: 'user_a',
      sessionId: `sess_${i}`,
      nowMs: t + 2000,
      events: [{ postId: 'post_456', eventKey: `sess_${i}:post_456`, visibleRatio: 0.8, visibleMs: 1500 }]
    });
    assert.equal(retry.recorded, 0);
    assert.equal(retry.deduplicated, 1);

    // Rapid cross-session replay spam 5 seconds later must be blocked by 60s cooldown
    const spam = await recordImpressionBatch(store, {
      userId: 'user_a',
      sessionId: `sess_${i}_spam`,
      nowMs: t + 5000,
      events: [{ postId: 'post_456', eventKey: `spam_${i}`, visibleRatio: 0.8, visibleMs: 1500 }]
    });
    assert.equal(spam.recorded, 0);
    assert.equal(spam.deduplicated, 1);
  }

  // Second distinct user views once -> uniqueViewers becomes 2, totalImpressions becomes 6
  await recordImpressionBatch(store, {
    userId: 'user_b',
    sessionId: 'sess_b1',
    nowMs: NOW + 60 * 60 * 1000,
    events: [{ postId: 'post_456', visibleRatio: 0.75, visibleMs: 1200 }]
  });

  const userARow = await store.getImpression('user_a', 'post_456');
  const postMetrics = await store.getMetrics('post_456');
  assert.equal(userARow.impressionCount, 5, 'User A seeing post 5 genuine times must have impressionCount=5');
  assert.equal(postMetrics.totalImpressions, 6, 'Total impressions must equal 5 (user A) + 1 (user B)');
  assert.equal(postMetrics.uniqueViewers, 2, 'Unique viewers must distinguish distinct users from repeat impressions');
  assert.equal(store.impressions.size, 2, 'Unique (userId, postId) key prevents duplicate rows');
});

// ─── Scenario 10: Different users receive personalized, different rankings ───
test('Scenario 10: Different users with distinct interests & exposure receive different rankings', () => {
  const posts = [
    makePost('p_cs', { moduleTags: ['CMPG211'], hashTags: ['python'], createdAt: hoursAgo(4) }),
    makePost('p_law', { moduleTags: ['IURI211'], hashTags: ['law'], createdAt: hoursAgo(4) }),
    makePost('p_acc', { moduleTags: ['ACCN211'], hashTags: ['accounting'], createdAt: hoursAgo(4) })
  ];

  const rankCS = rankFeed('user_cs', posts, {
    nowMs: NOW,
    sessionId: 'same_sess',
    userProfile: { modules: ['CMPG211'] },
    interactionProfile: { likedTopics: { python: 3 } }
  });
  const rankLaw = rankFeed('user_law', posts, {
    nowMs: NOW,
    sessionId: 'same_sess',
    userProfile: { modules: ['IURI211'] },
    interactionProfile: { likedTopics: { law: 3 } }
  });

  assert.equal(rankCS.orderedIds[0], 'p_cs');
  assert.equal(rankLaw.orderedIds[0], 'p_law');
  assert.notDeepEqual(rankCS.orderedIds, rankLaw.orderedIds);
});

// ─── Phase 5: Content Diversity prevents 5 consecutive accommodation / same-author posts ───
test('Phase 5: Diversity re-ranker spaces out consecutive accommodation and same-author posts', () => {
  const posts = [
    makePost('acc_1', { authorId: 'landlord_1', content: 'NSFAS accommodation room available #accommodation', createdAt: hoursAgo(1), likesCount: 8 }),
    makePost('acc_2', { authorId: 'landlord_1', content: 'Another residence room available #accommodation', createdAt: hoursAgo(1.1), likesCount: 8 }),
    makePost('acc_3', { authorId: 'landlord_2', content: 'Beds available near gate #accommodation', createdAt: hoursAgo(1.2), likesCount: 7 }),
    makePost('acc_4', { authorId: 'landlord_3', content: 'Private residence open #accommodation', createdAt: hoursAgo(1.3), likesCount: 7 }),
    makePost('acc_5', { authorId: 'landlord_4', content: 'Student accommodation Mahikeng #accommodation', createdAt: hoursAgo(1.4), likesCount: 7 }),
    makePost('study_1', { authorId: 'stu_1', moduleTags: ['CMPG121'], content: 'Study notes for CMPG121', createdAt: hoursAgo(1.5), likesCount: 6 }),
    makePost('event_1', { authorId: 'stu_2', hashTags: ['event'], content: 'Friday campus music event', createdAt: hoursAgo(1.6), likesCount: 6 })
  ];

  assert.equal(inferPostCategory(posts[0]), 'accommodation');

  const result = rankFeed('user_a', posts, {
    nowMs: NOW,
    sessionId: 'div_sess',
    isAdmin: true,
    includeDiagnostics: true
  });

  // Top 3 must NOT all be accommodation posts when study & event posts are available
  const top3Categories = result.orderedIds.slice(0, 3).map(id => inferPostCategory(posts.find(p => p.id === id)));
  assert.ok(!top3Categories.every(c => c === 'accommodation'), `Expected diverse top 3, got ${top3Categories.join(', ')}`);
  // Same author (landlord_1) should not occupy positions 0 and 1 back-to-back
  const top2Authors = result.orderedIds.slice(0, 2).map(id => posts.find(p => p.id === id).authorId);
  assert.notEqual(top2Authors[0], top2Authors[1]);
});

// ─── Phase 6 & 7: Privacy/deleted/blocked filtering & pluggable ML scorer contract ───
test('Phase 6 & 7: Enforces privacy/deleted/blocked filters and supports pluggable custom ML scorer', () => {
  const posts = [
    makePost('pub_ok', { visibility: 'public' }),
    makePost('friends_secret', { authorId: 'stranger', visibility: 'friends' }),
    makePost('friends_ok', { authorId: 'bestie', visibility: 'friends' }),
    makePost('blocked_post', { authorId: 'blocked_uid', visibility: 'public' }),
    makePost('deleted_post', { deleted: true }),
    makePost('shadow_post', { shadowHidden: true })
  ];

  const customMlScorer = {
    name: 'mock-ltr-neural-v2',
    scoreBatch(features) {
      return features.map(f => ({
        postId: f.postId,
        features: f,
        components: { freshness: 0, exposurePenalty: 0, interest: 0, engagement: 0, relevance: 0, diversityAdjustment: 0 },
        preDiversityScore: f.postId === 'friends_ok' ? 99 : 10,
        totalScore: f.postId === 'friends_ok' ? 99 : 10,
        poolRelaxationFactor: 1
      }));
    }
  };

  const customRanker = createFeedRanker({ scorer: customMlScorer });
  const result = customRanker.rankFeed('user_a', posts, {
    nowMs: NOW,
    userProfile: { friends: ['bestie'], blockedUsers: ['blocked_uid'] }
  });

  assert.deepEqual(result.orderedIds, ['friends_ok', 'pub_ok']);
  assert.equal(result.poolStats.algorithm, 'mock-ltr-neural-v2+sliding-window-v1');
});

// ─── Phase 8: Diagnostics strictly admin-only over HTTP /feed/rank route ───
test('Phase 8: Bridge /feed/rank returns diagnostics ONLY to admins and strips them for ordinary users', async () => {
  const origFetch = globalThis.fetch;
  const makeRes = () => {
    const out = { status: 0, headers: {}, body: null };
    return { out, send(body, status = 200, headers = {}) { out.status = status; out.headers = headers; out.body = body; return out; } };
  };

  const candidates = [makePost('c1', { createdAt: minsAgo(10) }), makePost('c2', { createdAt: hoursAgo(24) })];

  try {
    // 1. Ordinary student requesting includeDiagnostics: true -> must NOT receive diagnostics
    globalThis.fetch = async (url) => {
      if (String(url).includes('identitytoolkit.googleapis.com')) {
        return new Response(JSON.stringify({ users: [{ localId: 'stu_1', email: '12345678@mynwu.ac.za', emailVerified: true }] }), { status: 200 });
      }
      return new Response(JSON.stringify({ documents: [] }), { status: 200 });
    };
    const stuRes = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/feed/rank',
        headers: { authorization: 'Bearer stu-tok' },
        body: { candidates, includeDiagnostics: true }
      },
      res: stuRes,
      log: () => {},
      error: () => {}
    });
    assert.equal(stuRes.out.status, 200);
    const stuPayload = JSON.parse(stuRes.out.body);
    assert.deepEqual(stuPayload.result.orderedIds, ['c1', 'c2']);
    assert.equal(stuPayload.result.diagnostics, undefined, 'Ordinary users must NEVER receive internal ranking diagnostics');

    // 2. Admin requesting includeDiagnostics: true -> receives full per-post score breakdown
    globalThis.fetch = async (url) => {
      if (String(url).includes('identitytoolkit.googleapis.com')) {
        return new Response(JSON.stringify({ users: [{ localId: 'adm_1', email: 'admin@mynwu.ac.za', emailVerified: false }] }), { status: 200 });
      }
      return new Response(JSON.stringify({ documents: [] }), { status: 200 });
    };
    const admRes = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/feed/rank',
        headers: { authorization: 'Bearer adm-tok' },
        body: { candidates, includeDiagnostics: true }
      },
      res: admRes,
      log: () => {},
      error: () => {}
    });
    assert.equal(admRes.out.status, 200);
    const admPayload = JSON.parse(admRes.out.body);
    assert.ok(Array.isArray(admPayload.result.diagnostics) && admPayload.result.diagnostics.length === 2);
    const d0 = admPayload.result.diagnostics[0];
    for (const field of ['postId', 'totalScore', 'freshness', 'exposurePenalty', 'interest', 'engagement', 'diversityAdjustment', 'impressionCount', 'likedByUser']) {
      assert.ok(Object.prototype.hasOwnProperty.call(d0, field), `Missing diagnostic field ${field}`);
    }
  } finally {
    globalThis.fetch = origFetch;
  }
});

// ─── Production Hardening Req #1, #2, #3, #9: Concurrent impression submissions (same user, same post) ───
test('Req #9a: Concurrent duplicate impression batches for the same user & post never double-count', async () => {
  const store = makeMemoryImpressionStore({ simulateAsync: true });
  const telemetry = createFeedTelemetry();

  // Fire 5 simultaneous identical batches + 3 concurrent different-eventId batches inside same session
  const runs = await Promise.all([
    ...Array.from({ length: 5 }, () => recordImpressionBatch(store, {
      userId: 'user_race',
      sessionId: 'sess_race',
      nowMs: NOW,
      telemetry,
      events: [{ postId: 'post_race', eventId: 'ev_same_1', visibleRatio: 0.9, visibleMs: 1400 }]
    })),
    ...Array.from({ length: 3 }, (_, idx) => recordImpressionBatch(store, {
      userId: 'user_race',
      sessionId: 'sess_race',
      nowMs: NOW + 100,
      telemetry,
      events: [{ postId: 'post_race', eventId: `ev_other_${idx}`, visibleRatio: 0.9, visibleMs: 1400 }]
    }))
  ]);

  const totalRecorded = runs.reduce((acc, r) => acc + r.recorded, 0);
  assert.equal(totalRecorded, 1, 'Exactly ONE concurrent impression must be recorded for the same session');

  const row = await store.getImpression('user_race', 'post_race');
  const metrics = await store.getMetrics('post_race');
  assert.equal(row.impressionCount, 1);
  assert.equal(metrics.totalImpressions, 1);
  assert.equal(metrics.uniqueViewers, 1, 'uniqueViewers must be strictly 1 under concurrent races');
});

// ─── Production Hardening Req #2, #3, #4, #9: Simultaneous first-time viewers + sharded hot-row protection ───
test('Req #9b: Simultaneous first-time viewers increment uniqueViewers & totalImpressions with zero lost updates (including sharded hot-row mode)', async () => {
  const store = makeMemoryImpressionStore({ shardCount: 4, simulateAsync: true });
  const viewers = ['u1', 'u2', 'u3', 'u4', 'u5', 'u6', 'u7', 'u8'];

  await Promise.all(viewers.map((uid, i) =>
    recordImpressionBatch(store, {
      userId: uid,
      sessionId: `s_${uid}`,
      nowMs: NOW + i * 50,
      events: [{ postId: 'viral_post_1', eventId: `ev_${uid}_1`, visibleRatio: 0.85, visibleMs: 1200 }]
    })
  ));

  const metrics = await store.getMetrics('viral_post_1');
  assert.equal(metrics.uniqueViewers, 8, 'All 8 simultaneous first-time viewers must be counted');
  assert.equal(metrics.totalImpressions, 8, 'All 8 simultaneous impressions must be counted');
  assert.ok(metrics.activeShards >= 2, 'Sharded hot-row mode should distribute writes across multiple shards');

  // Now 3 of those users view again 15 minutes later -> totalImpressions = 11, uniqueViewers STILL 8
  await Promise.all(viewers.slice(0, 3).map(uid =>
    recordImpressionBatch(store, {
      userId: uid,
      sessionId: `s_${uid}_2`,
      nowMs: NOW + 15 * 60 * 1000,
      events: [{ postId: 'viral_post_1', eventId: `ev_${uid}_2`, visibleRatio: 0.85, visibleMs: 1200 }]
    })
  ));

  const afterMetrics = await store.getMetrics('viral_post_1');
  assert.equal(afterMetrics.uniqueViewers, 8, 'Repeat views must NEVER re-increment uniqueViewers');
  assert.equal(afterMetrics.totalImpressions, 11);
});

// ─── Production Hardening Req #1 & #9: Delayed event retries after newer sessions ───
test('Req #9c: Delayed retry of an old eventId 20 minutes later (after newer sessions overwrote lastEventKey) is STILL deduplicated', async () => {
  const store = makeMemoryImpressionStore({ simulateAsync: true });

  // Session 1: event ev_old_1
  const r1 = await recordImpressionBatch(store, {
    userId: 'user_retry',
    sessionId: 'sess_1',
    nowMs: NOW,
    events: [{ postId: 'post_retry', eventId: 'ev_old_1', visibleRatio: 0.8, visibleMs: 1500 }]
  });
  assert.equal(r1.recorded, 1);

  // Session 2 (10 minutes later): event ev_new_2 overwrites lastEventKey on post_impressions
  const r2 = await recordImpressionBatch(store, {
    userId: 'user_retry',
    sessionId: 'sess_2',
    nowMs: NOW + 10 * 60 * 1000,
    events: [{ postId: 'post_retry', eventId: 'ev_new_2', visibleRatio: 0.8, visibleMs: 1500 }]
  });
  assert.equal(r2.recorded, 1);

  // Delayed network retry of Session 1's ev_old_1 arrives 20 minutes later!
  // Because claimEventId persists unique eventIds for 72h, this MUST be deduplicated even though lastEventKey is now ev_new_2!
  const delayed = await recordImpressionBatch(store, {
    userId: 'user_retry',
    sessionId: 'sess_1',
    nowMs: NOW + 20 * 60 * 1000,
    events: [{ postId: 'post_retry', eventId: 'ev_old_1', visibleRatio: 0.8, visibleMs: 1500 }]
  });
  assert.equal(delayed.recorded, 0, 'Delayed event retry must NEVER double-count');
  assert.equal(delayed.deduplicated, 1);
  assert.equal(delayed.results[0].status, 'deduplicated-event-id');

  const row = await store.getImpression('user_retry', 'post_retry');
  assert.equal(row.impressionCount, 2);
});

// ─── Production Hardening Req #6 & #9: Cross-DB consistency with deleted Firestore posts ───
test('Req #9d: Orphaned Appwrite impressions/metrics for deleted Firestore posts never surface deleted posts or throw', () => {
  const activePost = makePost('live_1', { createdAt: hoursAgo(2) });
  const deletedPost = makePost('deleted_ghost', { deleted: true, createdAt: minsAgo(5) });

  // Appwrite still has impressions/metrics for deleted_ghost and another already-purged post_gone_404
  const result = rankFeed('user_a', [activePost, deletedPost], {
    nowMs: NOW,
    impressionsByPostId: {
      deleted_ghost: { userId: 'user_a', postId: 'deleted_ghost', impressionCount: 2, lastSeenAt: new Date(hoursAgo(1)).toISOString() },
      post_gone_404: { userId: 'user_a', postId: 'post_gone_404', impressionCount: 1, lastSeenAt: new Date(hoursAgo(1)).toISOString() }
    },
    metricsByPostId: {
      deleted_ghost: { postId: 'deleted_ghost', totalImpressions: 500, uniqueViewers: 300 },
      post_gone_404: { postId: 'post_gone_404', totalImpressions: 20, uniqueViewers: 10 }
    }
  });

  assert.deepEqual(result.orderedIds, ['live_1']);
});

// ─── Production Hardening Req #7: Explicit negative feedback (hide/dismiss) vs passive scroll-past ───
test('Req #7: Explicit hide removes post and penalizes topic/author significantly stronger than passive scroll-past', async () => {
  const store = makeMemoryImpressionStore();
  await store.recordFeedbackOutcome({
    userId: 'user_fb',
    postId: 'post_hidden',
    outcomeType: 'hide',
    authorId: 'author_spam',
    primaryTopic: 'crypto',
    category: 'general',
    nowIso: new Date(NOW).toISOString()
  });

  const feedbackRows = await store.listUserFeedback('user_fb');
  const posts = [
    makePost('post_hidden', { authorId: 'author_spam', hashTags: ['crypto'], createdAt: hoursAgo(1) }),
    makePost('post_same_hidden_topic', { authorId: 'author_spam', hashTags: ['crypto'], createdAt: hoursAgo(2) }),
    makePost('post_scroll_past_topic', { authorId: 'author_mild', hashTags: ['sports'], createdAt: hoursAgo(2) }),
    makePost('post_previously_scrolled', { authorId: 'author_mild', hashTags: ['sports'], createdAt: hoursAgo(10) })
  ];

  const result = rankFeed('user_fb', posts, {
    nowMs: NOW,
    feedbackRows,
    impressionsByPostId: {
      // Passively scrolled past sports post twice (no hide)
      post_previously_scrolled: { userId: 'user_fb', postId: 'post_previously_scrolled', impressionCount: 2, lastSeenAt: new Date(hoursAgo(4)).toISOString() }
    },
    isAdmin: true,
    includeDiagnostics: true
  });

  assert.ok(!result.orderedIds.includes('post_hidden'), 'Explicitly hidden post must be completely filtered out');
  const hiddenTopicDiag = result.diagnostics.find(d => d.postId === 'post_same_hidden_topic');
  const scrollTopicDiag = result.diagnostics.find(d => d.postId === 'post_scroll_past_topic');
  assert.ok(hiddenTopicDiag.interest < scrollTopicDiag.interest - 15, 'Explicit hide must penalize author/topic far stronger than passive scroll-past');
  assert.ok(result.orderedIds.indexOf('post_scroll_past_topic') < result.orderedIds.indexOf('post_same_hidden_topic'));
});

// ─── Production Hardening Req #5 & #8: Operational telemetry & /feed/feedback + /feed/diagnostics routes ───
test('Req #8: Bridge /feed/diagnostics exposes operational monitoring strictly to Admin and /feed/feedback validates outcomes', async () => {
  const origFetch = globalThis.fetch;
  const makeRes = () => {
    const out = { status: 0, headers: {}, body: null };
    return { out, send(body, status = 200, headers = {}) { out.status = status; out.headers = headers; out.body = body; return out; } };
  };

  try {
    // 1. Non-admin cannot access /feed/diagnostics (403)
    globalThis.fetch = async (url) => {
      if (String(url).includes('identitytoolkit.googleapis.com')) {
        return new Response(JSON.stringify({ users: [{ localId: 'stu_99', email: '87654321@mynwu.ac.za', emailVerified: true }] }), { status: 200 });
      }
      return new Response(JSON.stringify({ documents: [] }), { status: 200 });
    };
    const nonAdminDiag = makeRes();
    await handler({
      req: { method: 'GET', path: '/feed/diagnostics', headers: { authorization: 'Bearer stu-tok' } },
      res: nonAdminDiag,
      log: () => {},
      error: () => {}
    });
    assert.equal(nonAdminDiag.out.status, 403);

    // 2. Invalid feedback outcomeType returns 400
    const badFb = makeRes();
    await handler({
      req: {
        method: 'POST',
        path: '/feed/feedback',
        headers: { authorization: 'Bearer stu-tok' },
        body: { postId: 'p1', outcomeType: 'invalid_action' }
      },
      res: badFb,
      log: () => {},
      error: () => {}
    });
    assert.equal(badFb.out.status, 400);

    // 3. Admin GET /feed/diagnostics returns operational telemetry (latency, duplicateRate, dbConsumption, scoreDistribution)
    globalThis.fetch = async (url) => {
      if (String(url).includes('identitytoolkit.googleapis.com')) {
        return new Response(JSON.stringify({ users: [{ localId: 'adm_1', email: 'admin@mynwu.ac.za', emailVerified: false }] }), { status: 200 });
      }
      return new Response(JSON.stringify({ documents: [] }), { status: 200 });
    };
    const adminDiag = makeRes();
    await handler({
      req: { method: 'GET', path: '/feed/diagnostics', headers: { authorization: 'Bearer adm-tok' } },
      res: adminDiag,
      log: () => {},
      error: () => {}
    });
    assert.equal(adminDiag.out.status, 200);
    const body = JSON.parse(adminDiag.out.body);
    assert.ok(body.telemetry && body.telemetry.impressions && body.telemetry.ranking && body.telemetry.dbConsumption);
    assert.ok(typeof body.telemetry.impressions.duplicateRate === 'number');
    assert.ok(typeof body.telemetry.ranking.latencyMs.p95 === 'number');
    assert.ok(typeof body.telemetry.dbConsumption.atomicIncrements === 'number');
  } finally {
    globalThis.fetch = origFetch;
  }
});
