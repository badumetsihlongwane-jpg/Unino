# Unibo — Intelligent Feed Ranking, Exposure Tracking & ML Extension Guide

## 1. Runtime Architecture

Unibo uses a **hybrid Firestore + Appwrite TablesDB** architecture to deliver server-side personalised feed ranking without migrating or disrupting existing real-time posts, likes, reactions, comments, or privacy rules:

- **Firebase Firestore (Authoritative Content & Social Graph):** Stores `posts`, `likes[]`, `reactions{}`, `comments`, `users`, `friends`, `blockedUsers`, `visibility`, and `shadowHidden`.
- **Appwrite Production TablesDB (`6b1403310038964263a0`):** Stores claim-first event deduplication (`impression_events`), per-user exposure history (`post_impressions`), atomic aggregate metrics with optional hot-row sharding (`post_metrics`), and explicit recommendation outcomes (`feed_feedback`).
- **Appwrite Bridge Function (`appwrite/bridge-function/`):**
  - `feed-ranking-config.js` — Externalized weights, decay half-lives, repeat-relaxation thresholds, explicit negative vs scroll-past weights, diversity penalties, and impression validation rules (overridable via `FEED_RANKING_CONFIG_JSON` env var).
  - `feed-ranking-engine.js` — Stateless, framework-independent `rankFeed(userId, candidatePosts, context)` and `createFeedRanker({ scorer, diversifier, config })`.
  - `feed-impressions.js` — Claim-first idempotent `eventId` deduplication, create-first unique-viewer accounting, native Appwrite TablesDB atomic numeric increments (`PATCH /v1/tablesdb/{dbId}/tables/{tableId}/rows/{rowId}/{column}/increment`), coalesced hot-row writes, and explicit feedback persistence.
  - `feed-telemetry.js` — Lightweight in-memory operational monitoring (impression write failures, duplicate/rejection rates, ranking latency p50/p95, DB consumption, score distribution).
  - `index.js` — Exposes authenticated `POST /feed/rank`, `POST /feed/impressions`, `POST /feed/feedback`, and admin-only `GET /feed/diagnostics`.

---

## 2. Appwrite TablesDB Schema (`6b1403310038964263a0`)

The Bridge lazily auto-provisions both tables and indexes on first use (when `APPWRITE_API_KEY` has schema scopes). If your API key is row-only, create these two tables in Appwrite Console under Database **`6b1403310038964263a0`**:

### Table: `impression_events` (Bounded Idempotent Event Deduplication)
- **Deterministic Row ID (`$id`):** `ev_<sha1('ev:' + userId + ':' + eventId).slice(0, 28)>`
- **Columns:** `userId` (`string(64)`), `eventId` (`string(96)`), `postId` (`string(80)`), `createdAt` (`datetime`), `expiresAt` (`datetime`, 72h TTL opportunistically pruned).
- **Indexes:** `uniq_user_event` — **Unique** (`userId`, `eventId`), `idx_expires_at` — **Key** (`expiresAt` ASC).

### Table: `post_impressions`
- **Deterministic Row ID (`$id`):** `imp_<sha1(userId + ':' + postId).slice(0, 28)>` (create-first HTTP 201 vs 409 guarantees exact `uniqueViewers` accounting under concurrent traffic).
- **Columns:** `userId`, `postId`, `impressionCount` (incremented via atomic TablesDB operator), `firstSeenAt`, `lastSeenAt`, `lastSessionId`, `lastEventKey`, `lastDwellMs`, `totalDwellMs`.
- **Indexes:** `uniq_user_post` (**Unique**), `idx_user_last_seen` (**Key**), `idx_post_id` (**Key**).

### Table: `post_metrics` (Atomic Counters + Optional Hot-Row Sharding)
- **Deterministic Row ID (`$id`):** `pm_<sha1('post:' + postId + (shardIndex > 0 ? ':s' + shardIndex : '')).slice(0, 28)>`
- **Columns:** `postId` (`string(80)`), `shardIndex` (`integer`, default `0`), `totalImpressions` (`integer`, atomic increment), `uniqueViewers` (`integer`, atomic increment), `lastImpressionAt` (`datetime`).
- **Indexes:** `uniq_post_shard` (**Unique** `postId`, `shardIndex`), `idx_metrics_post_id` (**Key** `postId`).
- **Sharding:** Defaults to `FEED_METRICS_SHARDS=1`; raise to `2–16` via env var if viral post write contention grows. Reads automatically sum across shards.

### Table: `feed_feedback` (Future ML Training Labels & Explicit Signals)
- **Deterministic Row ID (`$id`):** `fb_<sha1('fb:' + userId + ':' + postId + ':' + outcomeType + ':' + sessionId).slice(0, 28)>`
- **Columns:** `userId`, `postId`, `outcomeType` (`click|like|comment|hide|dismiss|report`), `authorId`, `primaryTopic`, `category`, `sessionId`, `rankPosition`, `createdAt`.
- **Indexes:** `idx_fb_user_created` (**Key** `userId`, `createdAt` DESC), `idx_fb_post_outcome` (**Key** `postId`, `outcomeType`).

### Production Hardening Guarantees
- **Idempotent events:** Claim-first unique `eventId` in `impression_events` (72h bounded TTL) rejects delayed retries even after newer sessions overwrite `lastEventKey`.
- **Atomic counters (zero read-modify-write):** `post_impressions` and `post_metrics` numeric counters increment exclusively via Appwrite TablesDB `PATCH /v1/tablesdb/{dbId}/tables/{tableId}/rows/{rowId}/{column}/increment`.
- **Exact unique viewers:** `uniqueViewers` increments ONLY when `tryCreateFirstImpression` returns HTTP 201 (first-ever `(userId, postId)` creation); concurrent HTTP 409 conflicts never double-increment `uniqueViewers`.
- **Explicit negative vs scroll-past:** `hide`/`dismiss`/`report` filter the post and strongly penalize its author/topics (`-14`/`-18`), distinct from mild passive scroll-past (`-3`).
- **Operational monitoring:** Admin-only `GET /feed/diagnostics` exposes impression failure/duplicate/rejection rates, ranking latency (`avg`/`p50`/`p95`/`max`), DB read/write/atomic-increment consumption, and score distribution quantiles.

---

## 3. Before & After Ranking Example

Suppose Student A (enrolled in `CMPG211`, likes `#python`) opens their feed with 4 candidates:
- **Post A (Viral, seen 5×, 10h old):** 450 likes, 140 comments, same-major friend, seen 20m ago.
- **Post B (Unseen, brand-new, 8m old):** 2 likes, `#CMPG211` `#python`.
- **Post C (Unseen, 4h old):** 1 like, general campus post.
- **Post D (Seen 1× yesterday, 18h old):** 6 likes, `#event`.

| Rank | **Before (`curateAndRankFeedPosts` client-only)** | **After (`rankFeed` server-side v1)** |
|---|---|---|
| **#1** | **Post A** (viral engagement + friend + major `>+200` crushed `-36` capped seen penalty) | **Post B** (`+48` unseen + `+64` freshness + `+20` interest + `+7` eng = **`~139`**) |
| **#2** | **Post B** (only beat Post A for the first 10 minutes, then fell below again) | **Post C** (`+48` unseen + `+36` freshness + `+4` eng = **`~88`**) |
| **#3** | **Post D** | **Post D** (only seen 1× yesterday: mild penalty `-19` + staleness recovery = **`~24`**) |
| **#4** | **Post C** | **Post A** (seen 5× & 20m ago: `-114` exposure penalty, capped `+24` engagement = **`~-60`**) |

When **all** candidates have been seen (`unseenRatio = 0`), adaptive relaxation scales the exposure penalty by `0.45×` and adds staleness recovery so **Post D** (seen 1× yesterday) surfaces cleanly ahead of **Post A** (seen 5× 20 minutes ago) — never leaving an empty feed.

---

## 4. Plugging In a Future ML / Neural Ranking Model

`appwrite/bridge-function/feed-ranking-engine.js` cleanly separates:
1. **Eligibility & privacy filtering** (`isCandidateEligibleForUser`)
2. **Feature extraction** (`extractCandidateFeatures` — produces a flat numeric/categorical feature vector per candidate)
3. **Scoring** (`scorer.scoreBatch(featureList, context)`)
4. **Diversity re-ranking** (`diversifier.rerank(scoredItems, context)`)

To plug in a future Learning-to-Rank (LightGBM / XGBoost), collaborative filtering, two-tower embedding, or neural reranker model:

```js
import { createFeedRanker, slidingWindowDiversifier } from './feed-ranking-engine.js';

const mlScorer = {
  name: 'unibo-ltr-v2',
  scoreBatch(featureList, context) {
    // 1. Send `featureList` (ageHours, impressionCount, hoursSinceLastSeen,
    //    likedTopicAffinity, likedAuthorAffinity, uniqueViewers, etc.)
    //    to an ONNX runtime, embedding dot-product, or external inference endpoint.
    // 2. Return the same scored shape expected by `slidingWindowDiversifier`.
    return featureList.map(f => ({
      postId: f.postId,
      features: f,
      components: { /* model SHAP/feature attributions for admin diagnostics */ },
      preDiversityScore: predictScore(f, context),
      totalScore: predictScore(f, context),
      poolRelaxationFactor: 1.0
    }));
  }
};

export const mlRanker = createFeedRanker({
  scorer: mlScorer,
  diversifier: slidingWindowDiversifier
});
```

**Nothing else changes:** Firestore storage, `post_impressions` / `post_metrics` in Appwrite TablesDB (`6b1403310038964263a0`), `/feed/rank`, `/feed/impressions`, pagination, and `js/app.js` stay 100% unchanged.
