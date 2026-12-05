/**
 * Lightweight, zero-infrastructure operational monitoring for Unibo's Feed Ranking & Exposure pipeline.
 * Exposed strictly via Admin-only `GET /feed/diagnostics`.
 */

const MAX_LATENCY_SAMPLES = 200;
const MAX_SCORE_SAMPLES = 400;

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
  return Math.round(sorted[idx] * 100) / 100;
}

export function createFeedTelemetry() {
  const startedAt = new Date().toISOString();
  const state = {
    impressions: {
      batchesReceived: 0,
      eventsReceived: 0,
      eventsRecorded: 0,
      eventsDeduplicated: 0,
      eventsRejected: 0,
      writeFailures: 0,
      metricsFailures: 0,
      concurrentConflictsResolved: 0
    },
    ranking: {
      totalRequests: 0,
      degradedFallbackCount: 0,
      totalCandidatesIn: 0,
      totalUnseenRatioSum: 0,
      diversityAdjustedItems: 0,
      totalRankedItems: 0,
      latenciesMs: [],
      scores: []
    },
    dbConsumption: {
      reads: 0,
      writes: 0,
      atomicIncrements: 0,
      dedupClaims: 0,
      prunedDedupRows: 0
    },
    feedback: {
      click: 0,
      like: 0,
      comment: 0,
      hide: 0,
      dismiss: 0,
      report: 0,
      failures: 0
    }
  };

  return {
    recordDbOps({ reads = 0, writes = 0, atomicIncrements = 0, dedupClaims = 0, prunedDedupRows = 0 } = {}) {
      state.dbConsumption.reads += reads;
      state.dbConsumption.writes += writes;
      state.dbConsumption.atomicIncrements += atomicIncrements;
      state.dbConsumption.dedupClaims += dedupClaims;
      state.dbConsumption.prunedDedupRows += prunedDedupRows;
    },

    recordImpressionBatchOutcome(outcome = {}) {
      state.impressions.batchesReceived += 1;
      state.impressions.eventsReceived += Number(outcome.totalIn || 0);
      state.impressions.eventsRecorded += Number(outcome.recorded || 0);
      state.impressions.eventsDeduplicated += Number(outcome.deduplicated || 0);
      state.impressions.eventsRejected += Number(outcome.rejected || 0);
      state.impressions.writeFailures += Number(outcome.failed || 0);
      state.impressions.metricsFailures += Number(outcome.metricsFailures || 0);
      state.impressions.concurrentConflictsResolved += Number(outcome.conflictsResolved || 0);
    },

    recordRankingOutcome({ latencyMs = 0, candidatesIn = 0, unseenRatio = 0, degraded = false, scoredItems = [] } = {}) {
      state.ranking.totalRequests += 1;
      if (degraded) state.ranking.degradedFallbackCount += 1;
      state.ranking.totalCandidatesIn += Number(candidatesIn || 0);
      state.ranking.totalUnseenRatioSum += Number(unseenRatio || 0);

      state.ranking.latenciesMs.push(Math.max(0, Number(latencyMs || 0)));
      if (state.ranking.latenciesMs.length > MAX_LATENCY_SAMPLES) {
        state.ranking.latenciesMs.shift();
      }

      for (const item of (scoredItems || [])) {
        state.ranking.totalRankedItems += 1;
        if (item?.components?.diversityAdjustment && item.components.diversityAdjustment < 0) {
          state.ranking.diversityAdjustedItems += 1;
        }
        if (typeof item?.totalScore === 'number' && Number.isFinite(item.totalScore)) {
          state.ranking.scores.push(item.totalScore);
          if (state.ranking.scores.length > MAX_SCORE_SAMPLES) {
            state.ranking.scores.shift();
          }
        }
      }
    },

    recordFeedback(outcomeType = '', ok = true) {
      if (!ok) {
        state.feedback.failures += 1;
        return;
      }
      if (Object.prototype.hasOwnProperty.call(state.feedback, outcomeType)) {
        state.feedback[outcomeType] += 1;
      }
    },

    getSnapshot() {
      const sortedLat = [...state.ranking.latenciesMs].sort((a, b) => a - b);
      const sortedScores = [...state.ranking.scores].sort((a, b) => a - b);
      const avgLat = sortedLat.length
        ? Math.round((sortedLat.reduce((s, x) => s + x, 0) / sortedLat.length) * 100) / 100
        : 0;
      const totalImpEvents = state.impressions.eventsReceived || 0;
      const dupRate = totalImpEvents > 0
        ? Math.round((state.impressions.eventsDeduplicated / totalImpEvents) * 10000) / 10000
        : 0;
      const rejRate = totalImpEvents > 0
        ? Math.round((state.impressions.eventsRejected / totalImpEvents) * 10000) / 10000
        : 0;

      return {
        startedAt,
        impressions: {
          ...state.impressions,
          duplicateRate: dupRate,
          rejectionRate: rejRate
        },
        ranking: {
          totalRequests: state.ranking.totalRequests,
          degradedFallbackCount: state.ranking.degradedFallbackCount,
          avgCandidatesIn: state.ranking.totalRequests
            ? Math.round((state.ranking.totalCandidatesIn / state.ranking.totalRequests) * 10) / 10
            : 0,
          avgUnseenRatio: state.ranking.totalRequests
            ? Math.round((state.ranking.totalUnseenRatioSum / state.ranking.totalRequests) * 1000) / 1000
            : 0,
          diversityAdjustmentRate: state.ranking.totalRankedItems
            ? Math.round((state.ranking.diversityAdjustedItems / state.ranking.totalRankedItems) * 1000) / 1000
            : 0,
          latencyMs: {
            avg: avgLat,
            p50: percentile(sortedLat, 50),
            p95: percentile(sortedLat, 95),
            max: sortedLat.length ? Math.round(sortedLat[sortedLat.length - 1] * 100) / 100 : 0
          },
          scoreDistribution: sortedScores.length ? {
            min: Math.round(sortedScores[0] * 100) / 100,
            p25: percentile(sortedScores, 25),
            median: percentile(sortedScores, 50),
            p75: percentile(sortedScores, 75),
            max: Math.round(sortedScores[sortedScores.length - 1] * 100) / 100
          } : null
        },
        dbConsumption: { ...state.dbConsumption },
        feedback: { ...state.feedback }
      };
    }
  };
}

export const feedTelemetry = createFeedTelemetry();
