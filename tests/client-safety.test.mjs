import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const appSrc = readFileSync(new URL('../js/app.js', import.meta.url), 'utf8');
const indexSrc = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const landlordSrc = readFileSync(new URL('../landlord.html', import.meta.url), 'utf8');

function extractFunction(src, name) {
  const start = src.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `Expected function ${name} in js/app.js`);
  const paramStart = src.indexOf('(', start);
  let pDepth = 0;
  let paramEnd = paramStart;
  for (let i = paramStart; i < src.length; i++) {
    if (src[i] === '(') pDepth++;
    else if (src[i] === ')') {
      pDepth--;
      if (pDepth === 0) { paramEnd = i; break; }
    }
  }
  const braceStart = src.indexOf('{', paramEnd);
  let depth = 0;
  for (let i = braceStart; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }
  }
  throw new Error(`Unclosed function ${name}`);
}

const sandbox = {};
vm.runInNewContext([
  extractFunction(appSrc, 'esc'),
  extractFunction(appSrc, 'escAttr'),
  extractFunction(appSrc, 'escJs'),
  extractFunction(appSrc, 'safeHttpUrl'),
  extractFunction(appSrc, 'initials'),
  extractFunction(appSrc, 'formatContent')
].join('\n\n'), sandbox);

test('esc() escapes all HTML special characters including double and single quotes', () => {
  assert.equal(sandbox.esc(`<img src="x" onerror='alert(1)'> &`), '&lt;img src=&quot;x&quot; onerror=&#39;alert(1)&#39;&gt; &amp;');
});

test('escJs() prevents HTML attribute breakout and JS string injection', () => {
  const payload = `');alert("xss");//<script>`;
  const encoded = sandbox.escJs(payload);
  assert.ok(!encoded.includes('"'), 'Must never contain raw double quote inside HTML onclick attribute');
  assert.ok(!encoded.includes('<'), 'Must never contain raw <');
  assert.ok(encoded.includes("\\'"), 'Single quotes must be escaped for JS string');
});

test('safeHttpUrl() blocks javascript: and data:text/html URLs while allowing safe HTTPS', () => {
  assert.equal(sandbox.safeHttpUrl('javascript:alert(1)'), '');
  assert.equal(sandbox.safeHttpUrl('data:text/html,<script>alert(1)</script>'), '');
  assert.equal(sandbox.safeHttpUrl('https://unibo.social/test'), 'https://unibo.social/test');
  assert.equal(sandbox.safeHttpUrl('data:image/jpeg;base64,AAAA', { allowMediaData: true }), 'data:image/jpeg;base64,AAAA');
});

test('formatContent() neutralizes Markdown link double-quote attribute injection (SEC-03)', () => {
  const evil = '[Click](https://example.com"onmouseover="alert(1))';
  const rendered = sandbox.formatContent(evil);
  const tags = rendered.match(/<[^>]+>/g) || [];
  for (const tag of tags) {
    assert.doesNotMatch(tag, /\bon\w+\s*=/i, `Tag must never contain injected event handler: ${tag}`);
  }
  const good = sandbox.formatContent('Visit [NWU](https://www.nwu.ac.za/page?a=1&b=2) and https://youtu.be/abc?v=1&t=30 #CMPG121');
  assert.match(good, /<a href="https:\/\/www\.nwu\.ac\.za\/page\?a=1&amp;b=2"[^>]*>NWU<\/a>/);
  assert.match(good, /<a href="https:\/\/youtu\.be\/abc\?v=1&amp;t=30"[^>]*>/);
  assert.match(good, /openModuleFeed\('CMPG121'\)/);
});

test('initials() strips HTML/quote injection characters', () => {
  assert.equal(sandbox.initials("'<script> Alex"), 'SA');
});

test('Stage 4 regressions: signup omits forbidden fields, chats stream latest 100 desc+reverse, core bugs fixed', () => {
  assert.doesNotMatch(appSrc, /manualVerified:\s*false/, 'Signup must not write manualVerified: false (rejected by firestore.rules)');
  assert.doesNotMatch(appSrc, /orderBy\('createdAt',\s*'asc'\)\.limit\(100\)/, 'Chats must not cap at oldest 100 messages');
  assert.doesNotMatch(appSrc, /openEditProfile\(\)/, 'Undefined openEditProfile() must be replaced with editProfile()');
  assert.doesNotMatch(appSrc, /loadDMList\(\)\.catch/, 'Synchronous loadDMList() must not have .catch() called on undefined');
  assert.match(appSrc, /isMe && _isAdmin \? `<div class="about-item backend-debug-card"/, 'Backend Diagnostics must be admin-only');
  assert.doesNotMatch(appSrc, /openAnonPostActions\('\$\{post\.authorId\}'/, 'Anonymous posts must not leak authorId in DOM onclick');
  assert.match(landlordSrc, /\/landlord\/residence-photo/, 'landlord.html must upload photos via Appwrite Bridge Azure route');
  assert.doesNotMatch(landlordSrc, /const R2_BASE\s*=/, 'landlord.html must not use broken unauthenticated R2_BASE PUT');
});

test('index.html, sw.js, and firebase-config.js satisfy Stage 5 APK, offline, perf, notification, and accessibility checks', () => {
  const swSrc = readFileSync(new URL('../sw.js', import.meta.url), 'utf8');
  const fbCfgSrc = readFileSync(new URL('../js/firebase-config.js', import.meta.url), 'utf8');

  assert.match(indexSrc, /js\/app\.js\?v=106/);
  assert.match(indexSrc, /js\/firebase-config\.js\?v=71/);
  assert.doesNotMatch(appSrc, /localStorage\.setItem\('unibo_campus_dock_dismissed'/, 'Quick dock must never auto-dismiss permanently in localStorage');
  assert.match(appSrc, /sessionStorage\.getItem\('unibo_campus_dock_dismissed_session'\)/, 'Quick dock dismissal must be session-scoped until next login');
  const refreshFn = extractFunction(appSrc, 'triggerFeedInstantRefresh');
  assert.doesNotMatch(refreshFn, /showFeedLoadscreen/, 'Feed refresh must not inject artificial blocking loadscreen delay');
  assert.match(appSrc, /function recordFeedOutcome\(/, 'Client must emit explicit feed outcome telemetry (like/comment/click/hide/report)');
  assert.match(appSrc, /function hideFeedPost\(/, 'Client must support explicit negative feedback (hide post)');
  assert.doesNotMatch(indexSrc, /lookerdywane\.workers\.dev/, 'APK links must not point to stale lookerdywane worker');
  assert.match(indexSrc, /https:\/\/69dd474c000ed9db9d03\.fra\.appwrite\.run\/download\/apk/, 'APK links must point to 1-click Azure redirect bridge');
  assert.doesNotMatch(indexSrc, /user-scalable=no/, 'Pinch-to-zoom must not be disabled (WCAG 1.4.4)');
  assert.match(indexSrc, /leaflet@1\.9\.4/, 'Leaflet must remain loaded for initLeafletMap in js/app.js');
  assert.doesNotMatch(indexSrc, /appwrite@14\.0\.1/, 'Unused Appwrite browser SDK must be removed from index.html');
  assert.match(indexSrc, /4th Year/, 'Signup must include 4th Year');
  assert.match(indexSrc, /Incoming 2027/, 'Signup must include Incoming 2027');
  assert.match(fbCfgSrc, /enablePersistence/, 'Firestore offline persistence must be enabled');
  assert.match(swSrc, /UNIBO_NOTIFICATION_OPEN/, 'sw.js notificationclick must forward deep-link payload');
  assert.doesNotMatch(appSrc, /mapRef\.on\('render',\s*syncRadarOverlayToUser\)/, '60fps MapLibre render reflow listener must be removed');
  const hintFn = extractFunction(appSrc, 'queueNativeFcmTokenHint');
  assert.doesNotMatch(hintFn, /_nativePushReady\s*=\s*true/, 'Must not set _nativePushReady=true before Appwrite /push-sync succeeds');
  assert.doesNotMatch(appSrc, /ch\.newIndex\s*>\s*lastDomIdx/, 'Reversed desc chat snapshots must compare reversed message index, not raw ch.newIndex');
});

test('Stage 6 CI workflows & Android native hardening checks', () => {
  const apkWf = readFileSync(new URL('../.github/workflows/android-apk.yml', import.meta.url), 'utf8');
  const hostWf = readFileSync(new URL('../.github/workflows/deploy-firebase-hosting.yml', import.meta.url), 'utf8');
  const fnWf = readFileSync(new URL('../.github/workflows/deploy-firebase-functions.yml', import.meta.url), 'utf8');
  const syncWf = readFileSync(new URL('../.github/workflows/sync-appwrite-azure-vars.yml', import.meta.url), 'utf8');
  const gradle = readFileSync(new URL('../android/app/build.gradle', import.meta.url), 'utf8');
  const manifest = readFileSync(new URL('../android/app/src/main/AndroidManifest.xml', import.meta.url), 'utf8');
  const strings = readFileSync(new URL('../android/app/src/main/res/values/strings.xml', import.meta.url), 'utf8');

  assert.match(apkWf, /assembleRelease/, 'android-apk.yml must support signed release builds');
  assert.match(apkWf, /apksigner/, 'android-apk.yml must verify APK signature');
  assert.match(apkWf, /ghReleaseStamp/, 'android-apk.yml must stamp Azure APK with exact GitHub asset.updated_at');
  assert.doesNotMatch(hostWf, /skipping Firebase Hosting deploy/i, 'Hosting workflow must fail loudly when FIREBASE_TOKEN is missing');
  assert.doesNotMatch(fnWf, /skipping Firebase Functions deploy/i, 'Functions workflow must fail loudly when FIREBASE_TOKEN is missing');
  assert.doesNotMatch(syncWf, /skipping automated Appwrite env sync/i, 'Appwrite var sync workflow must fail loudly when secrets are missing');
  assert.doesNotMatch(gradle, /io\.appwrite:sdk-for-android/, 'Dead Android Appwrite SDK must be removed');
  assert.match(gradle, /enableV2Signing true/, 'Release signing must enable APK Signature Scheme v2 for Android 11+');
  const fcmSvc = readFileSync(new URL('../android/app/src/main/java/com/unino/app/UninoFirebaseMessagingService.java', import.meta.url), 'utf8');
  assert.match(fcmSvc, /VISIBILITY_PUBLIC/, 'Notifications must remain visible on lockscreen');
  assert.match(fcmSvc, /HTTP_MOVED_TEMP/, 'Notification media fetch must follow trusted HTTPS redirects');
  assert.match(manifest, /android:allowBackup="false"/, 'Android allowBackup must be disabled');
  assert.match(manifest, /network_security_config/, 'AndroidManifest must reference network_security_config');
  assert.match(strings, /<string name="app_name">Unibo<\/string>/, 'Android app_name must be Unibo');
});
