# Unibo — Intelligent Feed Ranking, Exposure Tracking & ML Extension Guide

## 1. Runtime Architecture

Unibo uses a **hybrid Firestore + Appwrite TablesDB** architecture to deliver server-side personalised feed ranking without migrating or disrupting existing real-time posts, likes, reactions, comments, or privacy rules:

- **Firebase Firestore (Authoritative Content & Social Graph):** Stores `posts`, `likes[]`, `reactions{}`, `comments`, `users`, `friends`, `blockedUsers`, `visibility`, and `shadowHidden`.
- **Appwrite Production TablesDB (`6b1403310038964263a0`):** Stores per-user exposure history (`post_impressions`) and aggregate post impression/viewer metrics (`post_metrics`).
- **Appwrite Bridge Function (`appwrite/bridge-function/`):**
  - `feed-ranking-config.js` — Externalized weights, decay half-lives, repeat-relaxation thresholds, diversity penalties, and impression validation rules (overridable via `FEED_RANKING_CONFIG_JSON` env var).
  - `feed-ranking-engine.js` — Stateless, framework-independent `rankFeed(userId, candidatePosts, context)` and `createFeedRanker({ scorer, diversifier, config })`.
  - `feed-impressions.js` — Validated batched exposure persistence, anti-abuse deduplication, and 2-query ranking context loader.
  - `index.js` — Exposes authenticated `POST /feed/rank`, `POST /feed/impressions`, and admin-only `GET /feed/diagnostics`.

---

## 2. Appwrite TablesDB Schema (`6b1403310038964263a0`)

The Bridge lazily auto-provisions both tables and indexes on first use (when `APPWRITE_API_KEY` has schema scopes). If your API key is row-only, create these two tables in Appwrite Console under Database **`6b1403310038964263a0`**:

### Table: `post_impressions`
- **Deterministic Row ID (`$id`):** `imp_<sha1(userId + ':' + postId).slice(0, 28)>` (guarantees O(1) lookup and atomic duplicate prevention even under concurrent writes).
- **Columns:**
  - `userId` (`string`, size 64, required)
  - `postId` (`string`, size 80, required)
  - `impressionCount` (`integer`, required, min `0`, max `1000000`)
  - `firstSeenAt` (`datetime`, required)
  - `lastSeenAt` (`datetime`, required)
  - `lastSessionId` (`string`, size 64, optional, default `""`)
  - `lastEventKey` (`string`, size 80, optional, default `""`)
  - `lastDwellMs` (`integer`, optional, default `0`)
  - `totalDwellMs` (`integer`, optional, default `0`)
- **Indexes:**
  - `uniq_user_post` — **Unique** (`userId`, `postId`)
  - `idx_user_last_seen` — **Key** (`userId` ASC, `lastSeenAt` DESC)
  - `idx_post_id` — **Key** (`postId` ASC)

### Table: `post_metrics`
- **Deterministic Row ID (`$id`):** `pm_<sha1('post:' + postId).slice(0, 28)>`
- **Columns:**
  - `postId` (`string`, size 80, required)
  - `totalImpressions` (`integer`, required, min `0`, max `100000000`)
  - `uniqueViewers` (`integer`, required, min `0`, max `100000000`)
  - `lastImpressionAt` (`datetime`, required)
- **Indexes:**
  - `uniq_post_id` — **Unique** (`postId`)

### Counting & Anti-Abuse Guarantees
- **Genuine viewport visibility:** Client `IntersectionObserver` requires ≥50% card visibility for ≥850 ms continuously before queuing; server rejects `visibleRatio < 0.5` or `visibleMs < 800`.
- **Zero technical double-counting:** Same `sessionId` or `eventKey` is deduplicated server-side; cross-session replays inside the 60-second cooldown window are ignored.
- **Impressions vs. Unique Viewers:** Seeing a post across 5 genuine sessions increments `post_impressions.impressionCount` to `5` and `post_metrics.totalImpressions` by `5`, while `post_metrics.uniqueViewers` increments by `1` (only on first-ever view).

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
