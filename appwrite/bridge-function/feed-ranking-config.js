/**
 * Externalized, configurable weights & parameters for Unibo's server-side feed ranking engine.
 * Adjust weights here or override via `FEED_RANKING_CONFIG_JSON` environment variable (or per-call `context.config`)
 * without modifying ranking logic, storage, or frontend code.
 */

export const FEED_RANKING_VERSION = '2026-12-05-ranker-v1';

export const DEFAULT_RANKING_CONFIG = Object.freeze({
  version: FEED_RANKING_VERSION,

  // 1. Freshness & age decay
  freshness: {
    maxBaseScore: 42,
    halfLifeHours: 18,
    decayExponent: 1.25,
    brandNewWindowMinutes: 30,
    brandNewBoost: 24,
    recentWindowHours: 3,
    recentBoost: 12
  },

  // 2. Personal exposure & repeat handling
  exposure: {
    neverSeenBoost: 48,
    perImpressionLinearPenalty: 14,
    perImpressionLogPenalty: 10,
    recentSeenWindowMinutes: 45,
    recentSeenPenalty: 26,
    sameDaySeenWindowHours: 24,
    sameDaySeenMaxPenalty: 14,
    // Adaptive repeat relaxation when few unseen candidates remain (prevents empty/frozen feeds)
    relaxationThresholdUnseenRatio: 0.25,
    minRelaxationFactor: 0.45,
    // Slight bonus for older-seen posts when repeating so least-recently-seen posts cycle back first
    repeatStalenessRecoveryMax: 14,
    repeatStalenessRecoveryHours: 72
  },

  // 3. User interest & interaction affinity (built from existing likes/reactions + profile)
  interest: {
    enrolledModuleWeight: 11,
    likedModuleWeight: 9,
    likedTopicWeight: 7,
    likedAuthorWeight: 10,
    likedCategoryWeight: 6,
    directLikedPostBoost: 12,
    friendAuthorBoost: 12,
    sameMajorBoost: 7,
    nearbyMaxBoost: 8,
    // Gentle penalty for passive scroll-past vs strong penalty for explicit negative feedback (hide/dismiss/report)
    scrollPastPenaltyWeight: 3,
    explicitNegativeTopicWeight: 14,
    explicitNegativeAuthorWeight: 18,
    explicitPositiveOutcomeWeight: 5,
    maxInterestScore: 38
  },

  // 4. Engagement quality (strictly diminishing returns + hard cap so viral posts cannot dominate unseen posts)
  engagement: {
    likeWeight: 1.0,
    reactionWeight: 1.2,
    commentWeight: 2.2,
    logMultiplier: 6.2,
    velocityMultiplier: 2.2,
    velocityHalfLifeHours: 12,
    engagementRateMinViewers: 5,
    engagementRateMultiplier: 12,
    maxEngagementScore: 24
  },

  // 5. Lens / contextual relevance + controlled exploration (discovery outside user's bubble)
  relevance: {
    lensMatchBoost: 10,
    campusMatchBoost: 4,
    explorationPerturbation: 7,
    refreshExplorationPerturbation: 15,
    refreshPreviousTopDemotion: 24
  },

  // 6. Content diversity sliding-window penalties (Phase 5)
  diversity: {
    enabled: true,
    windowSize: 4,
    sameAuthorPenalty: 16,
    sameTopicPenalty: 11,
    sameCategoryPenalty: 8,
    sameLocationPenalty: 6,
    sameContentTypePenalty: 5,
    // Decay penalty by distance in window (adjacent = 1.0, 2 apart = 0.65, 3 apart = 0.4, 4 apart = 0.25)
    distanceDecay: [1.0, 0.65, 0.4, 0.25]
  },

  // 7. Impression validation & anti-abuse thresholds (Phase 2)
  impressions: {
    minVisibleRatio: 0.5,
    minDwellMs: 800,
    maxDwellMs: 120000,
    minReimpressionCooldownMs: 60 * 1000,
    maxBatchSize: 30,
    maxImpressionCount: 10000
  }
});

function isPlainObject(v) {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

export function mergeRankingConfig(base = DEFAULT_RANKING_CONFIG, overrides = null) {
  if (!isPlainObject(overrides)) return base;
  const out = { ...base };
  for (const [k, v] of Object.entries(overrides)) {
    if (isPlainObject(v) && isPlainObject(base[k])) {
      out[k] = mergeRankingConfig(base[k], v);
    } else if (v !== undefined) {
      out[k] = v;
    }
  }
  return out;
}

export function loadRankingConfig(overrides = null) {
  let envOverrides = null;
  const rawEnv = String(process.env.FEED_RANKING_CONFIG_JSON || '').trim();
  if (rawEnv) {
    try {
      const parsed = JSON.parse(rawEnv);
      if (isPlainObject(parsed)) envOverrides = parsed;
    } catch (_) {
      // Ignore malformed env JSON safely; fall back to defaults
    }
  }
  const withEnv = envOverrides ? mergeRankingConfig(DEFAULT_RANKING_CONFIG, envOverrides) : DEFAULT_RANKING_CONFIG;
  return overrides ? mergeRankingConfig(withEnv, overrides) : withEnv;
}
