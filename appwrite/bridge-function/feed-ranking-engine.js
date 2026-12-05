/**
 * Unibo Modular Server-Side Feed Ranking Engine (Phases 3, 4, 5, 6, 8)
 *
 * Independent of post creation, post storage, likes storage, impression persistence, and UI presentation.
 * Designed so future ML/LTR/collaborative-filtering/embedding scorers can plug into `createFeedRanker({ scorer })`
 * without rewriting API routes, storage, or client code.
 */

import crypto from 'node:crypto';
import { loadRankingConfig, FEED_RANKING_VERSION } from './feed-ranking-config.js';

function round2(n) {
  return Math.round((Number(n) || 0) * 100) / 100;
}

function toTimestampMs(raw) {
  if (!raw) return 0;
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return raw > 1e12 ? raw : raw * 1000;
  }
  if (typeof raw === 'object') {
    if (typeof raw.seconds === 'number') return raw.seconds * 1000;
    if (typeof raw._seconds === 'number') return raw._seconds * 1000;
    if (typeof raw.toDate === 'function') {
      const d = raw.toDate();
      return d ? d.getTime() : 0;
    }
  }
  const parsed = Date.parse(String(raw));
  return Number.isFinite(parsed) ? parsed : 0;
}

function normStr(v) {
  return String(v || '').trim().toLowerCase();
}

function normArray(arr, upper = false) {
  if (!Array.isArray(arr)) return [];
  const seen = new Set();
  const out = [];
  for (const item of arr) {
    const clean = String(item || '').trim();
    if (!clean) continue;
    const normalized = upper ? clean.toUpperCase() : clean.toLowerCase();
    if (!seen.has(normalized)) {
      seen.add(normalized);
      out.push(normalized);
    }
  }
  return out;
}

function extractHashTagsFromText(text = '') {
  const out = [];
  const seen = new Set();
  const re = /#([A-Za-z][A-Za-z0-9_]{1,23})\b/g;
  let m;
  while ((m = re.exec(String(text || '')))) {
    const tag = m[1].toLowerCase();
    if (!seen.has(tag)) {
      seen.add(tag);
      out.push(tag);
    }
  }
  return out.slice(0, 8);
}

export function inferPostContentType(post = {}) {
  if (post.contentType) return normStr(post.contentType);
  if (post.videoURL || post.mediaType === 'video') return 'video';
  if (post.poll && post.poll.question) return 'poll';
  if (post.isAnonymous) return 'anonymous';
  if (post.mediaType === 'collage' || (Array.isArray(post.imageURLs) && post.imageURLs.length > 1)) return 'collage';
  if (post.imageURL || (Array.isArray(post.imageURLs) && post.imageURLs.length === 1)) return 'image';
  if (post.repostOf) return 'repost';
  return 'text';
}

export function inferPostCategory(post = {}) {
  if (post.category) return normStr(post.category);
  const modules = normArray(post.moduleTags, true);
  const tags = normArray(post.hashTags).length ? normArray(post.hashTags) : extractHashTagsFromText(post.content);
  const text = normStr(post.content);
  if (modules.length || tags.some(t => /^(study|exam|test|notes|tutorial|assignment|timetable)$/.test(t))) return 'study';
  if (tags.some(t => /^(res|residence|accommodation|room|housing|rent|landlord)$/.test(t)) || /\b(accommodation|residence|landlord|nsfas\s+res|room\s+available|beds?\s+available)\b/i.test(text)) return 'accommodation';
  if (tags.some(t => /^(hustle|sell|market|buy|price|tutor|service)$/.test(t))) return 'marketplace';
  if (tags.some(t => /^(event|party|gig|concert|match|sports|club)$/.test(t))) return 'events';
  if (post.isAnonymous) return 'whisper';
  if (post.poll) return 'poll';
  if (post.videoURL || post.imageURL || (Array.isArray(post.imageURLs) && post.imageURLs.length)) return 'media';
  return 'campus';
}

export function inferPrimaryTopic(post = {}) {
  const modules = normArray(post.moduleTags, true);
  if (modules.length) return `mod:${modules[0]}`;
  const tags = normArray(post.hashTags).length ? normArray(post.hashTags) : extractHashTagsFromText(post.content);
  if (tags.length) return `tag:${tags[0]}`;
  return `cat:${inferPostCategory(post)}`;
}

/**
 * Deterministic uniform float in [0, 1) keyed by (userId, sessionId, postId).
 * Keeps pagination stable inside one session while rotating cleanly across refreshes.
 */
export function deterministicUnitHash(seedInput = '') {
  const digest = crypto.createHash('sha256').update(String(seedInput)).digest();
  const num = digest.readUInt32BE(0);
  return num / 0x100000000;
}

/**
 * Enforce privacy, moderation, blocked-user, deleted/hidden, and lens visibility rules server-side.
 */
export function isCandidateEligibleForUser(post, userId, context = {}) {
  if (!post || !post.id) return false;
  if (post.deleted === true || post.isDeleted === true) return false;
  if (post.hidden === true || post.unavailable === true) return false;

  const isAdmin = Boolean(context.isAdmin);
  const isOwn = Boolean(userId) && post.authorId === userId;

  if (post.shadowHidden && !isOwn && !isAdmin) return false;
  if (post.authorShadowMuted && !isOwn && !isAdmin) return false;

  const blockedSet = context.blockedUsersSet instanceof Set
    ? context.blockedUsersSet
    : new Set(Array.isArray(context.userProfile?.blockedUsers) ? context.userProfile.blockedUsers : []);
  if (!isOwn && post.authorId && blockedSet.has(post.authorId)) return false;

  const hiddenPostSet = context.hiddenPostIdsSet instanceof Set
    ? context.hiddenPostIdsSet
    : new Set(Array.isArray(context.hiddenPostIds) ? context.hiddenPostIds : []);
  if (hiddenPostSet.has(String(post.id))) return false;

  const friendsSet = context.friendsSet instanceof Set
    ? context.friendsSet
    : new Set(Array.isArray(context.userProfile?.friends) ? context.userProfile.friends : []);
  if (post.visibility === 'friends' && !isOwn && !isAdmin && !friendsSet.has(post.authorId)) {
    return false;
  }

  // Expired location ping posts should not appear
  if (post.locationPing?.enabled && post.locationPing?.expiresAt) {
    const expMs = toTimestampMs(post.locationPing.expiresAt);
    if (expMs > 0 && expMs <= (context.nowMs || Date.now())) return false;
  }

  return true;
}

/**
 * Derives user interest profile from existing likes/reactions on candidate posts + optional historical profile.
 * Never duplicates the likes system — consumes existing `post.likes` and `post.reactions` directly.
 */
export function buildUserInteractionProfile(userId, candidatePosts = [], context = {}) {
  const userProfile = context.userProfile || {};
  const external = context.interactionProfile || {};
  const impressionsByPostId = context.impressionsByPostId || {};

  const enrolledModules = new Set(normArray(userProfile.modules, true));
  const friends = new Set(Array.isArray(userProfile.friends) ? userProfile.friends : []);

  const likedModules = new Map();
  const likedTopics = new Map();
  const likedAuthors = new Map();
  const likedCategories = new Map();
  const scrolledPastTopics = new Map();
  const scrolledPastAuthors = new Map();
  const explicitNegativeTopics = new Map();
  const explicitNegativeAuthors = new Map();
  const explicitPositiveTopics = new Map();
  const hiddenPostIds = new Set(Array.isArray(external.hiddenPostIds) ? external.hiddenPostIds : []);
  const likedPostIds = new Set(Array.isArray(external.likedPostIds) ? external.likedPostIds : []);

  const bump = (map, key, amount = 1) => {
    if (!key) return;
    map.set(key, (map.get(key) || 0) + amount);
  };

  // Ingest persisted recommendation outcomes (explicit clicks/likes/comments vs explicit hides/dismissals)
  for (const fb of (Array.isArray(context.feedbackRows) ? context.feedbackRows : [])) {
    const outType = normStr(fb?.outcomeType);
    const topic = normStr(fb?.primaryTopic);
    const author = String(fb?.authorId || '').trim();
    const pid = String(fb?.postId || '').trim();
    if (outType === 'hide' || outType === 'dismiss' || outType === 'report') {
      if (pid) hiddenPostIds.add(pid);
      if (topic) bump(explicitNegativeTopics, topic, 1);
      if (author && author !== userId) bump(explicitNegativeAuthors, author, 1);
    } else if (outType === 'click' || outType === 'comment' || outType === 'like') {
      if (topic) bump(explicitPositiveTopics, topic, 1);
      if (author && author !== userId) bump(likedAuthors, author, 0.5);
    }
  }

  // Merge any persisted/passed historical affinities
  for (const [k, v] of Object.entries(external.likedModules || {})) bump(likedModules, String(k).toUpperCase(), Number(v) || 1);
  for (const [k, v] of Object.entries(external.likedTopics || {})) bump(likedTopics, String(k).toLowerCase(), Number(v) || 1);
  for (const [k, v] of Object.entries(external.likedAuthors || {})) bump(likedAuthors, String(k), Number(v) || 1);
  for (const [k, v] of Object.entries(external.likedCategories || {})) bump(likedCategories, String(k).toLowerCase(), Number(v) || 1);

  for (const post of candidatePosts) {
    if (!post?.id) continue;
    const likes = Array.isArray(post.likes) ? post.likes : [];
    const reactions = post.reactions && typeof post.reactions === 'object' ? post.reactions : {};
    const userLiked = Boolean(
      post.likedByUser ||
      (userId && (likes.includes(userId) || Boolean(reactions[userId])))
    );
    const modules = normArray(post.moduleTags, true);
    const tags = normArray(post.hashTags).length ? normArray(post.hashTags) : extractHashTagsFromText(post.content);
    const category = inferPostCategory(post);
    const primaryTopic = inferPrimaryTopic(post);

    if (userLiked) {
      likedPostIds.add(post.id);
      modules.forEach(m => bump(likedModules, m, 1));
      tags.forEach(t => bump(likedTopics, t, 1));
      bump(likedCategories, category, 1);
      if (post.authorId && post.authorId !== userId && !post.isAnonymous) {
        bump(likedAuthors, post.authorId, 1);
      }
    } else {
      // Distinguish engaged vs repeatedly scrolled past (seen >= 2 times with no like/reaction)
      const imp = impressionsByPostId[post.id];
      const impCount = Number(imp?.impressionCount || 0);
      if (impCount >= 2) {
        bump(scrolledPastTopics, primaryTopic, 1);
        if (post.authorId && !post.isAnonymous) bump(scrolledPastAuthors, post.authorId, 1);
      }
    }
  }

  return {
    userId,
    enrolledModules,
    friends,
    major: normStr(userProfile.major),
    campus: normStr(userProfile.campus || userProfile.university),
    likedModules,
    likedTopics,
    likedAuthors,
    likedCategories,
    scrolledPastTopics,
    scrolledPastAuthors,
    explicitNegativeTopics,
    explicitNegativeAuthors,
    explicitPositiveTopics,
    hiddenPostIds,
    likedPostIds
  };
}

/**
 * Pure feature extractor — produces a flat, serializable feature vector per candidate post.
 * A future ML / Learning-to-Rank / Neural model consumes these exact feature vectors directly.
 */
export function extractCandidateFeatures(post, interactionProfile, context = {}) {
  const nowMs = context.nowMs || Date.now();
  const impressionsByPostId = context.impressionsByPostId || {};
  const metricsByPostId = context.metricsByPostId || {};

  const impression = impressionsByPostId[post.id] || null;
  const metrics = metricsByPostId[post.id] || null;

  const createdMs = toTimestampMs(post.createdAt);
  const ageHours = createdMs > 0 ? Math.max(0, (nowMs - createdMs) / 3600000) : 720;
  const ageMinutes = ageHours * 60;

  const impressionCount = Math.max(0, Number(impression?.impressionCount || 0));
  const lastSeenMs = toTimestampMs(impression?.lastSeenAt);
  const hoursSinceLastSeen = lastSeenMs > 0 ? Math.max(0, (nowMs - lastSeenMs) / 3600000) : Infinity;
  const minutesSinceLastSeen = hoursSinceLastSeen * 60;

  const likesCount = typeof post.likesCount === 'number'
    ? post.likesCount
    : (Array.isArray(post.likes) ? post.likes.length : 0);
  const reactionsCount = typeof post.reactionsCount === 'number'
    ? post.reactionsCount
    : (post.reactions && typeof post.reactions === 'object' ? Object.keys(post.reactions).length : likesCount);
  const commentsCount = Math.max(0, Number(post.commentsCount || 0));

  const totalImpressions = Math.max(0, Number(metrics?.totalImpressions || post.totalImpressions || 0));
  const uniqueViewers = Math.max(0, Number(metrics?.uniqueViewers || post.uniqueViewers || 0));

  const modules = normArray(post.moduleTags, true);
  const tags = normArray(post.hashTags).length ? normArray(post.hashTags) : extractHashTagsFromText(post.content);
  const category = inferPostCategory(post);
  const contentType = inferPostContentType(post);
  const primaryTopic = inferPrimaryTopic(post);
  const locationKey = normStr(post.locationPing?.label || post.campus || post.authorCampus || '');
  const authorKey = post.isAnonymous ? `anon:${post.id}` : String(post.authorId || '');

  const likedByUser = interactionProfile.likedPostIds.has(post.id);
  const enrolledModuleMatches = modules.filter(m => interactionProfile.enrolledModules.has(m)).length;
  const likedModuleAffinity = modules.reduce((sum, m) => sum + Math.min(3, interactionProfile.likedModules.get(m) || 0), 0);
  const likedTopicAffinity = tags.reduce((sum, t) => sum + Math.min(3, interactionProfile.likedTopics.get(t) || 0), 0);
  const likedAuthorAffinity = (!post.isAnonymous && post.authorId) ? Math.min(3, interactionProfile.likedAuthors.get(post.authorId) || 0) : 0;
  const likedCategoryAffinity = Math.min(3, interactionProfile.likedCategories.get(category) || 0);
  const scrollPastTopicCount = interactionProfile.scrolledPastTopics.get(primaryTopic) || 0;
  const scrollPastAuthorCount = (!post.isAnonymous && post.authorId) ? (interactionProfile.scrolledPastAuthors.get(post.authorId) || 0) : 0;
  const explicitNegativeTopicCount = interactionProfile.explicitNegativeTopics?.get(primaryTopic) || 0;
  const explicitNegativeAuthorCount = (!post.isAnonymous && post.authorId) ? (interactionProfile.explicitNegativeAuthors?.get(post.authorId) || 0) : 0;
  const explicitPositiveTopicCount = interactionProfile.explicitPositiveTopics?.get(primaryTopic) || 0;

  const isFriendAuthor = !post.isAnonymous && Boolean(post.authorId) && interactionProfile.friends.has(post.authorId);
  const sameMajor = Boolean(interactionProfile.major && post.authorMajor && normStr(post.authorMajor) === interactionProfile.major);
  const nearbyScore = Math.max(0, Math.min(5, Number(post.nearbyScore || 0)));

  return {
    postId: post.id,
    authorId: post.authorId || '',
    authorKey,
    category,
    contentType,
    primaryTopic,
    locationKey,
    modules,
    tags,
    createdMs,
    ageHours,
    ageMinutes,
    impressionCount,
    neverSeen: impressionCount === 0,
    lastSeenAt: impression?.lastSeenAt || null,
    hoursSinceLastSeen,
    minutesSinceLastSeen,
    likesCount,
    reactionsCount,
    commentsCount,
    totalImpressions,
    uniqueViewers,
    likedByUser,
    enrolledModuleMatches,
    likedModuleAffinity,
    likedTopicAffinity,
    likedAuthorAffinity,
    likedCategoryAffinity,
    scrollPastTopicCount,
    scrollPastAuthorCount,
    explicitNegativeTopicCount,
    explicitNegativeAuthorCount,
    explicitPositiveTopicCount,
    isFriendAuthor,
    sameMajor,
    nearbyScore,
    isOwnPost: Boolean(interactionProfile.userId) && post.authorId === interactionProfile.userId
  };
}

/**
 * Default deterministic multi-signal scorer (Phase 4).
 * Implements the same `{ name, scoreBatch(featureList, context) }` interface a future ML model will implement.
 */
export const deterministicScorer = {
  name: 'deterministic-v1',

  scoreBatch(featureList, context = {}) {
    const cfg = context.config || loadRankingConfig();
    const lens = normStr(context.lens || 'all');
    const sessionId = String(context.sessionId || 'default');
    const userId = String(context.userId || '');
    const isRefresh = Boolean(context.isRefresh);
    const previousTopIds = context.previousTopIds instanceof Set
      ? context.previousTopIds
      : new Set(Array.isArray(context.previousTopIds) ? context.previousTopIds : []);

    // Adaptive repeat relaxation: when few unseen candidates exist, gently relax exposure penalty
    const totalCount = featureList.length || 1;
    const unseenCount = featureList.filter(f => f.neverSeen).length;
    const unseenRatio = unseenCount / totalCount;
    const threshold = cfg.exposure.relaxationThresholdUnseenRatio;
    const poolRelaxationFactor = unseenRatio >= threshold
      ? 1.0
      : cfg.exposure.minRelaxationFactor + (1 - cfg.exposure.minRelaxationFactor) * (unseenRatio / Math.max(0.01, threshold));

    return featureList.map(f => {
      // 1. Freshness component
      const decay = 1 / (1 + Math.pow(f.ageHours / Math.max(1, cfg.freshness.halfLifeHours), cfg.freshness.decayExponent));
      let freshness = decay * cfg.freshness.maxBaseScore;
      if (f.ageMinutes <= cfg.freshness.brandNewWindowMinutes) {
        freshness += cfg.freshness.brandNewBoost;
      } else if (f.ageHours <= cfg.freshness.recentWindowHours) {
        freshness += cfg.freshness.recentBoost * (1 - f.ageHours / cfg.freshness.recentWindowHours);
      }

      // 2. Personal exposure component (positive boost when never seen; progressive penalty when repeated)
      let exposurePenalty = 0;
      if (f.neverSeen) {
        exposurePenalty = cfg.exposure.neverSeenBoost;
      } else {
        const repeatPen = (
          f.impressionCount * cfg.exposure.perImpressionLinearPenalty +
          Math.log1p(f.impressionCount) * cfg.exposure.perImpressionLogPenalty
        );
        let recencyPen = 0;
        if (f.minutesSinceLastSeen <= cfg.exposure.recentSeenWindowMinutes) {
          recencyPen = cfg.exposure.recentSeenPenalty;
        } else if (f.hoursSinceLastSeen <= cfg.exposure.sameDaySeenWindowHours) {
          recencyPen = cfg.exposure.sameDaySeenMaxPenalty * (1 - f.hoursSinceLastSeen / cfg.exposure.sameDaySeenWindowHours);
        }
        // When repeating older-seen posts, reward posts not seen recently so older seen items cycle back naturally
        let stalenessRecovery = 0;
        if (Number.isFinite(f.hoursSinceLastSeen) && f.hoursSinceLastSeen > cfg.exposure.sameDaySeenWindowHours) {
          const ratio = Math.min(1, (f.hoursSinceLastSeen - cfg.exposure.sameDaySeenWindowHours) / Math.max(1, cfg.exposure.repeatStalenessRecoveryHours));
          stalenessRecovery = ratio * cfg.exposure.repeatStalenessRecoveryMax;
        }
        exposurePenalty = -((repeatPen + recencyPen) * poolRelaxationFactor) + stalenessRecovery;
      }

      // 3. User interest & interaction affinity (existing likes + profile + scroll-past signal)
      let rawInterest = 0;
      rawInterest += f.enrolledModuleMatches * cfg.interest.enrolledModuleWeight;
      rawInterest += Math.min(3, f.likedModuleAffinity) * cfg.interest.likedModuleWeight;
      rawInterest += Math.min(3, f.likedTopicAffinity) * cfg.interest.likedTopicWeight;
      rawInterest += f.likedAuthorAffinity * cfg.interest.likedAuthorWeight;
      rawInterest += Math.min(2, f.likedCategoryAffinity) * cfg.interest.likedCategoryWeight;
      if (f.likedByUser) rawInterest += cfg.interest.directLikedPostBoost;
      if (f.isFriendAuthor) rawInterest += cfg.interest.friendAuthorBoost;
      if (f.sameMajor) rawInterest += cfg.interest.sameMajorBoost;
      rawInterest += Math.min(cfg.interest.nearbyMaxBoost, f.nearbyScore * 1.6);

      // Gentle penalty for passive scroll-past vs strong penalty for explicit negative feedback (hide/dismiss/report)
      const scrollPastPen = Math.min(8, (Math.max(0, f.scrollPastTopicCount - 1) + Math.max(0, f.scrollPastAuthorCount - 1)) * cfg.interest.scrollPastPenaltyWeight);
      const explicitNegPen = Math.min(
        40,
        f.explicitNegativeTopicCount * (cfg.interest.explicitNegativeTopicWeight || 14) +
        f.explicitNegativeAuthorCount * (cfg.interest.explicitNegativeAuthorWeight || 18)
      );
      const explicitPosBoost = Math.min(12, f.explicitPositiveTopicCount * (cfg.interest.explicitPositiveOutcomeWeight || 5));
      const interest = Math.min(cfg.interest.maxInterestScore, Math.max(-40, rawInterest + explicitPosBoost - scrollPastPen - explicitNegPen));

      // 4. Engagement quality (strictly capped so viral posts never bury unseen posts)
      const weightedEng = (
        f.likesCount * cfg.engagement.likeWeight +
        Math.max(0, f.reactionsCount - f.likesCount) * cfg.engagement.reactionWeight +
        f.commentsCount * cfg.engagement.commentWeight
      );
      const logEng = Math.log1p(Math.max(0, weightedEng)) * cfg.engagement.logMultiplier;
      const velocity = (Math.log1p(Math.max(0, weightedEng)) / Math.sqrt(1 + f.ageHours / cfg.engagement.velocityHalfLifeHours)) * cfg.engagement.velocityMultiplier;
      let rateBoost = 0;
      if (f.uniqueViewers >= cfg.engagement.engagementRateMinViewers) {
        const rate = Math.min(1, weightedEng / Math.max(1, f.uniqueViewers));
        rateBoost = rate * cfg.engagement.engagementRateMultiplier;
      }
      const lensEngScale = lens === 'trending' ? 1.5 : 1.0;
      const engagement = Math.min(cfg.engagement.maxEngagementScore * lensEngScale, (logEng + velocity + rateBoost) * (lens === 'trending' ? 1.35 : 1.0));

      // 5. Relevance + controlled discovery perturbation (prevents filter bubbles & identical consecutive refreshes)
      let relevance = 0;
      if (lens === 'study' && f.category === 'study') relevance += cfg.relevance.lensMatchBoost;
      else if (lens === 'buzz' && (f.contentType === 'anonymous' || f.contentType === 'poll')) relevance += cfg.relevance.lensMatchBoost;
      else if (lens === 'media' && (f.contentType === 'image' || f.contentType === 'video' || f.contentType === 'collage')) relevance += cfg.relevance.lensMatchBoost;
      else if (lens === 'friends' && (f.isFriendAuthor || f.isOwnPost)) relevance += cfg.relevance.lensMatchBoost;

      const unitHash = deterministicUnitHash(`${userId}:${sessionId}:${f.postId}`);
      const perturbationScale = isRefresh ? cfg.relevance.refreshExplorationPerturbation : cfg.relevance.explorationPerturbation;
      // Give slightly more exploration wiggle room to unseen/low-exposure candidates
      const exploration = (unitHash - 0.35) * perturbationScale;
      relevance += exploration;

      if (isRefresh && previousTopIds.has(f.postId) && f.ageMinutes > cfg.freshness.brandNewWindowMinutes) {
        relevance -= cfg.relevance.refreshPreviousTopDemotion;
      }

      const preDiversityScore = freshness + exposurePenalty + interest + engagement + relevance;

      return {
        postId: f.postId,
        features: f,
        components: {
          freshness: round2(freshness),
          exposurePenalty: round2(exposurePenalty),
          interest: round2(interest),
          engagement: round2(engagement),
          relevance: round2(relevance),
          diversityAdjustment: 0
        },
        preDiversityScore,
        totalScore: preDiversityScore,
        poolRelaxationFactor: round2(poolRelaxationFactor)
      };
    });
  }
};

/**
 * Phase 5: Greedy sliding-window diversity re-ranker.
 * Spaces out consecutive same-author, same-topic, same-category, same-location, and same-content-type posts
 * softly without dropping items or overriding huge relevance gaps.
 */
export const slidingWindowDiversifier = {
  name: 'sliding-window-v1',

  rerank(scoredItems = [], context = {}) {
    const cfg = (context.config || loadRankingConfig()).diversity;
    if (!cfg?.enabled || scoredItems.length <= 2) {
      return [...scoredItems].sort((a, b) => b.totalScore - a.totalScore || b.features.createdMs - a.features.createdMs);
    }

    const remaining = [...scoredItems].sort((a, b) => b.totalScore - a.totalScore || b.features.createdMs - a.features.createdMs);
    const ordered = [];
    const windowSize = Math.max(1, Number(cfg.windowSize || 4));
    const decay = Array.isArray(cfg.distanceDecay) && cfg.distanceDecay.length ? cfg.distanceDecay : [1.0, 0.65, 0.4, 0.25];

    while (remaining.length > 0) {
      let bestIdx = 0;
      let bestAdjusted = -Infinity;
      let bestPenalty = 0;

      // Only inspect top K remaining candidates for O(N * K) speed on large pools
      const lookahead = Math.min(remaining.length, 24);
      const recentWindow = ordered.slice(-windowSize);

      for (let i = 0; i < lookahead; i++) {
        const cand = remaining[i];
        const f = cand.features;
        let penalty = 0;

        for (let w = 0; w < recentWindow.length; w++) {
          const prev = recentWindow[recentWindow.length - 1 - w].features;
          const mult = decay[Math.min(w, decay.length - 1)];

          if (f.authorKey && prev.authorKey && f.authorKey === prev.authorKey) {
            penalty += cfg.sameAuthorPenalty * mult;
          }
          if (f.primaryTopic && prev.primaryTopic && f.primaryTopic === prev.primaryTopic) {
            penalty += cfg.sameTopicPenalty * mult;
          }
          if (f.category && prev.category && f.category === prev.category && f.category !== 'campus') {
            penalty += cfg.sameCategoryPenalty * mult;
          }
          if (f.locationKey && prev.locationKey && f.locationKey === prev.locationKey) {
            penalty += cfg.sameLocationPenalty * mult;
          }
          if (f.contentType && prev.contentType && f.contentType === prev.contentType && w === 0) {
            penalty += cfg.sameContentTypePenalty * mult;
          }
        }

        const adjusted = cand.preDiversityScore - penalty;
        if (adjusted > bestAdjusted) {
          bestAdjusted = adjusted;
          bestIdx = i;
          bestPenalty = penalty;
        }
      }

      const [chosen] = remaining.splice(bestIdx, 1);
      chosen.components.diversityAdjustment = round2(-bestPenalty);
      chosen.totalScore = round2(bestAdjusted);
      ordered.push(chosen);
    }

    return ordered;
  }
};

/**
 * Factory for extensible ranking pipelines (Phase 6).
 * Swap `scorer` with an ML / LTR / Neural / Collaborative Filtering model without changing any caller.
 */
export function createFeedRanker({
  scorer = deterministicScorer,
  diversifier = slidingWindowDiversifier,
  config = null
} = {}) {
  return {
    scorerName: scorer?.name || 'custom',
    diversifierName: diversifier?.name || 'none',

    rankFeed(userId, candidatePosts = [], context = {}) {
      const mergedConfig = loadRankingConfig(config ? { ...config, ...(context.config || {}) } : (context.config || null));
      const nowMs = Number(context.nowMs || Date.now());
      const excludeSet = new Set(Array.isArray(context.excludeIds) ? context.excludeIds.map(String) : []);
      const friendsSet = new Set(Array.isArray(context.userProfile?.friends) ? context.userProfile.friends : []);
      const blockedUsersSet = new Set(Array.isArray(context.userProfile?.blockedUsers) ? context.userProfile.blockedUsers : []);
      const hiddenPostIdsSet = new Set(Array.isArray(context.hiddenPostIds) ? context.hiddenPostIds.map(String) : []);
      for (const fb of (Array.isArray(context.feedbackRows) ? context.feedbackRows : [])) {
        const t = normStr(fb?.outcomeType);
        if ((t === 'hide' || t === 'dismiss' || t === 'report') && fb?.postId) {
          hiddenPostIdsSet.add(String(fb.postId));
        }
      }

      // 1. Deduplicate candidate IDs, exclude already-paginated IDs, and enforce privacy/moderation/hide rules
      const seenCandidateIds = new Set();
      const eligible = [];
      for (const post of (Array.isArray(candidatePosts) ? candidatePosts : [])) {
        if (!post?.id) continue;
        const pid = String(post.id);
        if (seenCandidateIds.has(pid) || excludeSet.has(pid)) continue;
        seenCandidateIds.add(pid);
        if (!isCandidateEligibleForUser(post, userId, { ...context, nowMs, friendsSet, blockedUsersSet, hiddenPostIdsSet })) continue;
        eligible.push(post);
      }

      // 2. Apply lens filter if requested (while keeping ranking server-owned)
      const lens = normStr(context.lens || 'all');
      const lensFiltered = eligible.filter(p => {
        if (lens === 'buzz') return Boolean(p.isAnonymous || (p.poll && p.poll.question));
        if (lens === 'media') return Boolean(p.imageURL || (Array.isArray(p.imageURLs) && p.imageURLs.length) || p.videoURL || p.mediaType === 'video');
        if (lens === 'study') return inferPostCategory(p) === 'study';
        if (lens === 'friends') return p.authorId === userId || friendsSet.has(p.authorId);
        return true;
      });

      // 3. Build interaction affinity profile from existing likes/reactions + profile + scroll-past history
      const interactionProfile = buildUserInteractionProfile(userId, eligible, context);

      // 4. Extract normalized feature vectors
      const featureList = lensFiltered.map(post => extractCandidateFeatures(post, interactionProfile, { ...context, nowMs }));

      // 5. Score via pluggable scorer (deterministic now, ML/LTR/neural later)
      const scored = scorer.scoreBatch(featureList, {
        ...context,
        userId,
        lens,
        nowMs,
        config: mergedConfig
      });

      // 6. Apply sliding-window content diversity re-ranking
      const ranked = diversifier ? diversifier.rerank(scored, { ...context, config: mergedConfig }) : scored;

      // 7. Apply pagination slice cleanly (zero overlapping duplicates with excludeIds)
      const pageSize = Math.max(1, Math.min(100, Number(context.pageSize || ranked.length || 20)));
      const sliced = ranked.slice(0, pageSize);
      const hasMore = ranked.length > sliced.length;

      const byId = new Map(lensFiltered.map(p => [String(p.id), p]));
      const orderedPosts = sliced.map(item => byId.get(item.postId)).filter(Boolean);
      const orderedIds = sliced.map(item => item.postId);

      const unseenInPool = featureList.filter(f => f.neverSeen).length;
      const poolStats = {
        algorithm: `${scorer.name}+${diversifier ? diversifier.name : 'none'}`,
        configVersion: mergedConfig.version || FEED_RANKING_VERSION,
        eligibleCount: eligible.length,
        lensCount: lensFiltered.length,
        returnedCount: orderedIds.length,
        unseenInPool,
        seenInPool: Math.max(0, lensFiltered.length - unseenInPool),
        poolRelaxationFactor: sliced[0]?.poolRelaxationFactor ?? 1.0
      };

      const result = {
        orderedIds,
        posts: orderedPosts,
        hasMore,
        nextExcludeIds: [...excludeSet, ...orderedIds],
        poolStats,
        _scoredItems: sliced
      };

      // Phase 8: Development / Admin-only ranking diagnostics (NEVER included unless explicitly authorized)
      if (context.includeDiagnostics === true && context.isAdmin === true) {
        result.diagnostics = sliced.map((item, rankIndex) => ({
          rank: rankIndex + 1,
          postId: item.postId,
          totalScore: round2(item.totalScore),
          freshness: item.components.freshness,
          exposurePenalty: item.components.exposurePenalty,
          interest: item.components.interest,
          engagement: item.components.engagement,
          relevance: item.components.relevance,
          diversityAdjustment: item.components.diversityAdjustment,
          impressionCount: item.features.impressionCount,
          likedByUser: item.features.likedByUser,
          neverSeen: item.features.neverSeen,
          lastSeenAt: item.features.lastSeenAt,
          category: item.features.category,
          primaryTopic: item.features.primaryTopic,
          contentType: item.features.contentType,
          poolRelaxationFactor: item.poolRelaxationFactor
        }));
      }

      return result;
    }
  };
}

const defaultRanker = createFeedRanker();

/**
 * Clean public server-side interface:
 *   rankFeed(userId, candidatePosts, context)
 */
export function rankFeed(userId, candidatePosts = [], context = {}) {
  return defaultRanker.rankFeed(userId, candidatePosts, context);
}
