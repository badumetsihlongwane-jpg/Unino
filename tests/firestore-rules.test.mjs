import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const rules = readFileSync(new URL('../firestore.rules', import.meta.url), 'utf8');

function extractMatchBlock(source, header) {
  const idx = source.indexOf(header);
  assert.notEqual(idx, -1, `Expected rule block ${header} to exist`);
  const braceStart = source.indexOf('{', idx + header.length);
  let depth = 0;
  for (let i = braceStart; i < source.length; i++) {
    if (source[i] === '{') depth++;
    else if (source[i] === '}') {
      depth--;
      if (depth === 0) return source.slice(idx, i + 1);
    }
  }
  throw new Error(`Unclosed brace in ${header}`);
}

test('firestore.rules has balanced braces and rules_version 2', () => {
  assert.match(rules, /^rules_version\s*=\s*'2';/);
  let depth = 0;
  for (const ch of rules) {
    if (ch === '{') depth++;
    if (ch === '}') depth--;
    assert.ok(depth >= 0, 'Unexpected closing brace');
  }
  assert.equal(depth, 0, 'Unbalanced braces in firestore.rules');
});

test('No world-open `allow write: if true` exists anywhere in firestore.rules', () => {
  assert.doesNotMatch(rules, /allow\s+(?:write|create|update|delete)[^;]*:\s*if\s+true\s*;/);
});

test('isAdmin supports pre-provisioned admin account and isVerifiedUser supports manualVerified + suspension check', () => {
  assert.match(rules, /request\.auth\.token\.email\s*==\s*'admin@mynwu\.ac\.za'/);
  assert.match(rules, /isNotSuspended\(\)/);
  assert.match(rules, /manualVerified/);
  assert.match(rules, /isStudentEmail\(\)/);
  const notifBlk = extractMatchBlock(rules, 'match /notifications/{notifId}');
  assert.match(notifBlk, /allow create:\s*if isUser\(userId\)/, 'Users must be able to write self timetable/probe notifications');
});

test('users rule blocks privilege/verification forgery on BOTH create and update', () => {
  const usersBlock = extractMatchBlock(rules, 'match /users/{userId}');
  assert.match(usersBlock, /allow create:[\s\S]*!request\.resource\.data\.keys\(\)\.hasAny\(\['manualVerified', 'isVerified', 'isAdmin', 'suspended'\]\)/);
  assert.match(usersBlock, /allow update:[\s\S]*!request\.resource\.data\.diff\(resource\.data\)\.affectedKeys\(\)\.hasAny\(\['manualVerified', 'isVerified', 'isAdmin', 'suspended'\]\)/);
  assert.match(usersBlock, /isValidSelfRequestAdd/);
});

test('groups and assignmentGroups enforce owner checks and self-only membership transitions', () => {
  for (const col of ['groups', 'assignmentGroups']) {
    const blk = extractMatchBlock(rules, `match /${col}/{groupId}`);
    assert.match(blk, /isGroupOwner\(resource\.data\)/);
    assert.match(blk, /isSelfOnlyListChange/);
    assert.match(blk, /pendingRequests/);
    assert.match(blk, /memberNames/);
    assert.match(blk, /isValidPollVote/);
  }
});

test('conversations locks participants immutable and allows participant read receipts & reactions', () => {
  const blk = extractMatchBlock(rules, 'match /conversations/{convoId}');
  assert.match(blk, /request\.resource\.data\.participants == resource\.data\.participants/);
  assert.match(blk, /hasOnly\(\['status'\]\)\s*&&\s*request\.resource\.data\.status == 'read'/);
  assert.match(blk, /hasOnly\(\['reactions', 'likes'\]\)/);
  assert.match(blk, /isValidPollVote/);
});

test('posts, comments, listings, stories, events align with client features safely', () => {
  const postsBlk = extractMatchBlock(rules, 'match /posts/{postId}');
  assert.match(postsBlk, /isValidPollVote/);
  assert.match(postsBlk, /'likes', 'likesCount', 'reactions'/);

  const listingsBlk = extractMatchBlock(rules, 'match /listings/{listingId}');
  assert.match(listingsBlk, /userRatings/);
  assert.match(listingsBlk, /resource\.data\.sellerId != request\.auth\.uid/);

  const storiesBlk = extractMatchBlock(rules, 'match /stories/{storyId}');
  assert.match(storiesBlk, /'viewedBy'/);
  assert.match(storiesBlk, /allow create:\s*if isVerifiedUser\(\)/);

  const eventsBlk = extractMatchBlock(rules, 'match /events/{eventId}');
  assert.match(eventsBlk, /isEventOwner/);
  assert.match(eventsBlk, /'going'/);
});

test('liveStreams blocks non-host status termination and scopes signals/viewers/reactions', () => {
  const blk = extractMatchBlock(rules, 'match /liveStreams/{streamId}');
  const nonHostUpdate = blk.match(/hasOnly\(\[([^\]]+)\]\)/);
  assert.ok(nonHostUpdate, 'Expected non-host counter allowlist');
  assert.ok(!nonHostUpdate[1].includes('status'), 'Non-hosts must NOT be able to modify live stream status');
  assert.match(blk, /match \/viewers\/\{viewerId\}/);
  assert.match(blk, /match \/reactions\/\{reactionId\}/);
  assert.match(blk, /match \/signals\/\{signalId\}/);
  assert.doesNotMatch(blk, /match \/signals\/\{signalId\}\s*\{\s*allow read, write: if isAuthenticated\(\);/);
});

test('stats, appConfig, reports, and residence_media are properly protected', () => {
  assert.match(rules, /match \/appConfig\/\{docId\}/);
  const statsGeneric = extractMatchBlock(rules, 'match /stats/{doc}');
  assert.match(statsGeneric, /allow write:\s*if isAdmin\(\);/);

  const reportsBlk = extractMatchBlock(rules, 'match /reports/{reportId}');
  assert.match(reportsBlk, /request\.resource\.data\.reporterId == request\.auth\.uid/);

  const resBlk = extractMatchBlock(rules, 'match /residence_media/{resId}');
  assert.match(resBlk, /allow delete:\s*if isAdmin\(\);/);
  assert.match(resBlk, /isValidLandlordResidenceWrite\(\)/);
});
