# Unibo (`Unino`) — NWU Campus Super-App

**Unibo** (`unibo.social`) is an offline-first Progressive Web App (PWA) and native Capacitor Android application (`com.unino.app`) built for **North-West University (NWU) — Mahikeng Campus** students. It brings campus social life, curated personal timetables, accredited residences, 360° aerial campus navigation, real-time messaging, study squads, and student commerce together in one fast, mobile-first platform.

---

## Platform Features

### Campus Social & Messaging
- **Campus Feed & Lenses:** Real-time student feed with `For You`, `Trending`, `Buzz`, `Study`, `Media`, and `Friends` lenses, interactive polls, reposts, hashtag & module (`#CMPG121`) feeds, custom HTML5 video playback with viewport-aware lazy loading, and instant cached boot.
- **Stories, Clips & Live:** Ephemeral photo/video stories, vertical short-form clips, and campus live streams with live comments and viewer counters.
- **Direct, Anonymous & Group Messaging:** Real-time 1-on-1 DMs, anonymous Campus Whispers with mutual identity-reveal requests, voice notes, photo/video attachments, message reactions, module-linked study squads, and assignment groups.
- **Native Android Conversation Push Notifications:** High-priority data-only FCM push delivery via the Appwrite Bridge Function rendered natively in `UninoFirebaseMessagingService.java` using Android `MessagingStyle` + dynamic `ShortcutInfoCompat` conversation shortcuts — showing circular sender profile photos on the left and inline `FileProvider` previews strictly when an actual photo is sent.

### Academics & Campus Utility (Works Offline)
- **Curated Personal Timetable:** Automatically builds an instant (`<10ms`) per-user weekly schedule from each student's enrolled NWU modules (`data/nwu_timetable_weekly.json`), with stream/group selection, clash detection, custom edits, lecture reminders, academic calendar milestones, and admin-published exam timetables.
- **360° Aerial Campus Tour:** Hardware-accelerated WebGL equirectangular 360° viewer across 6 NWU Mahikeng scenes (`Library Aerial`, `Main Gate`, `North East`, `North West`, `East Overview`, `High Campus`) with calibrated rooftop building pins, on-demand HD streaming, admin pin editor, and walking route integration.
- **Block A Campus Buildings & Radar:** Searchable NWU Mahikeng Block A buildings (`NWUCAMP.geojson`) visible in the 360° tour, interactive MapLibre GL / Leaflet Campus Radar, and walking routes.
- **NWU Accredited Residences:** Directory and interactive map of 650+ Mahikeng campus and accredited student residences (`data/approved_residences.json`) plus a dedicated landlord portal (`landlord.html`).
- **Hustle Market:** Student-to-student marketplace for textbooks, tutoring, electronics, and campus services.

### Performance & Offline-First Architecture
- **Instant Cached Boot:** Returning signed-in users bypass network splash waits using cached profile, feed (`v2`), and curated module timetable snapshots, while Firebase Auth and Firestore sync silently in the background.
- **Service Worker (`sw.js`):** Precaches the app shell (`unibo-shell-v13`), Block A `NWUCAMP.geojson`, calibrated 360° default pins, preview panoramas, residences dataset, and weekly timetable dataset using Network-First for HTML navigations while bypassing HTTP byte-range requests for smooth HTML5 video streaming.
- **Smart Persistent Avatar Cache (`unibo-avatars-v1`):** Cache-First Service Worker + in-app `CacheStorage` LRU cache (180 entries) serves immutable versioned profile pictures in `0ms` across reloads without re-fetching unless a user uploads a new photo.
- **Optimistic Profile Editing:** 1-tap avatar quick-sheet and compact 3-tab Edit Profile modal (`Profile` · `Academics` · `Privacy`) update the UI immediately while syncing to Azure Blob Storage and Firestore in the background with safe rollback on failure.

---

## System Architecture

```mermaid
flowchart LR
    Client["Unibo Client\nPWA (unibo.social) & Android APK (Capacitor 7)"]
    SW["Service Worker (sw.js)\nShell, 360°, Timetable & Avatar Cache"]
    FBAuth["Firebase Auth\n@mynwu.ac.za verification"]
    Firestore["Cloud Firestore\nPosts, DMs, Profiles, 360° Config, Timetables"]
    Bridge["Appwrite Cloud Function\nappwrite/bridge-function (Frankfurt)"]
    Azure["Azure Blob Storage (profilesunibo)\nprofile-pictures & app-media containers"]
    FCM["Firebase Cloud Messaging\nHigh-priority data-only push"]

    Client <--> SW
    Client <--> FBAuth
    Client <--> Firestore
    Client -- "Bearer Firebase ID Token" --> Bridge
    Bridge -- "SharedKey + Write/Read SAS" --> Azure
    Client -- "Direct PUT (Write SAS) / Streaming GET (Read SAS)" --> Azure
    Bridge -- "Appwrite Messaging Push" --> FCM
    FCM --> Client
```

### Service Stack

| Layer | Technology | Role |
|---|---|---|
| **Web / PWA** | Vanilla JS (`js/app.js`), HTML5, CSS3, Service Worker | Zero-framework SPA packaged cleanly via `scripts/prepare-web.mjs` -> `dist/` (Vite is dev-only) |
| **Mobile App** | Capacitor 7 (`com.unino.app`), Android SDK 35, Java | Native Android shell, FCM `MessagingStyle` notifications, StatusBar, Share & Filesystem |
| **Auth & Database** | Firebase Auth + Cloud Firestore (`unino-b215f`) | `@mynwu.ac.za` student verification, real-time feed/chat/profiles, `firestore.rules` |
| **Server Bridge** | Appwrite Cloud Function (`Node.js`, `node-appwrite`) | Verifies Firebase ID tokens; issues short-lived Azure write-SAS URLs, proxies small uploads, deletes owned blobs & dispatches FCM pushes |
| **Cloud Media Storage** | Azure Blob Storage (`profilesunibo`: `profile-pictures` & `app-media`) | All profile pictures, voice notes, feed photos/videos, stories, chat attachments, events, listings, residences & 360° HD panoramas |
| **Maps & 360°** | WebGL custom equirectangular shader, MapLibre GL 5 (persistent parked instances), Leaflet 1.9 | 360° aerial viewer, zero-reload Campus Radar & Residences map |

---

## Repository Structure

```text
Unino/
├── index.html                        # Main Unibo SPA shell & modals
├── sw.js                             # Offline-first PWA Service Worker
├── manifest.json                     # Web App Manifest (PWA)
├── js/
│   ├── app.js                        # Core client application logic
│   └── firebase-config.js            # Public Firebase & Appwrite endpoints + offline SDK stub
├── css/
│   ├── styles.css                    # Base theme, layout & custom video player styles
│   └── unibo-redesign.css            # Modern Unibo design system & offline/profile UX
├── data/
│   ├── nwu_timetable_weekly.json     # NWU Mahikeng weekly module timetable dataset
│   ├── nwu_courses_quick_suggest.json# Degree-to-module curriculum suggestions
│   ├── approved_residences.json      # 650+ accredited NWU residences dataset
│   └── campus360_default_config.json # Calibrated 360° rooftop building pins baseline
├── assets/tour360/                   # Lightweight precached 360° WebP previews
├── NWUCAMP.geojson                   # NWU Mahikeng campus building polygons
├── android/                          # Capacitor Android project + UninoFirebaseMessagingService.java
├── appwrite/bridge-function/         # Node.js Appwrite Function (Azure Blob + FCM Push Bridge)
├── functions/                        # Firebase Cloud Functions (optional backend hooks)
├── worker/                           # Cloudflare R2 media worker
├── scripts/prepare-web.mjs           # Clean production bundle builder -> dist/
├── firestore.rules                   # Production Firestore security rules
├── firebase.json                     # Firebase Hosting headers, rewrites & rules config
├── capacitor.config.ts               # Capacitor Android app configuration
├── .github/workflows/                # CI/CD (Android APK, Firebase Hosting/Functions, Appwrite var sync)
└── .env.example                      # Environment variable template (no real secrets)
```

---

## Environment Variables & Secrets

> **Security Rule:** Never commit storage keys, connection strings, Appwrite API keys, or `google-services.json` to the repository. All secrets live in **Appwrite Function Environment Variables** and **GitHub Actions Repository Secrets**.

Copy `.env.example` for local reference.

### Appwrite Bridge Function Variables (`appwrite/bridge-function`)

| Variable | Required | Secret? | Description |
|---|---|---|---|
| `AZURE_STORAGE_CONNECTION_STRING` | Yes | **Yes** | Connection string for Azure Storage account `profilesunibo` |
| `AZURE_STORAGE_CONTAINER` | Yes | No | Target blob container name (`profile-pictures`) |
| `APPWRITE_ENDPOINT` | Yes | No | Appwrite API endpoint (`https://fra.cloud.appwrite.io/v1`) |
| `APPWRITE_PROJECT_ID` | Yes | No | Active Appwrite project ID |
| `APPWRITE_API_KEY` | Yes | **Yes** | Server API key with Users, Databases, Storage & Messaging scopes |
| `APPWRITE_PUSH_PROVIDER_ID` | Yes | No | Appwrite Messaging FCM provider ID |
| `FIREBASE_WEB_API_KEY` | Optional | No | Firebase Web API key used for `accounts:lookup` ID token verification |
| `APPWRITE_DB_ID` | Optional | No | Appwrite shadow database ID (`unibo_db`) |
| `APPWRITE_PUSH_TABLE_ID` | Optional | No | Push target registry collection/table ID |
| `APPWRITE_EVENTS_TABLE_ID` | Optional | No | Event log collection/table ID |

### GitHub Actions Repository Secrets

| Secret | Used By | Purpose |
|---|---|---|
| `ANDROID_GOOGLE_SERVICES_JSON` | `android-apk.yml` | Writes `android/app/google-services.json` at APK build time |
| `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD` | `android-apk.yml` | Release-signs `Unibo.apk` with a persistent keystore so returning Android users can update in-place |
| `APK_SYNC_SECRET` | `android-apk.yml`, `sync-appwrite-azure-vars.yml` | Authenticates CI `?sync=1` verification against Appwrite Bridge `/download/apk/status` |
| `LANDLORD_LINK_SECRET` | `sync-appwrite-azure-vars.yml` | Optional HMAC secret for signed landlord WhatsApp links (`?id=<resId>&t=<token>`) |
| `FIREBASE_TOKEN` | `deploy-firebase-hosting.yml`, `deploy-firebase-functions.yml` | Deploys `dist/` Hosting, `firestore.rules`, and Cloud Functions |
| `AZURE_STORAGE_CONNECTION_STRING` | `sync-appwrite-azure-vars.yml`, `android-apk.yml` | Syncs Azure Blob secret to Appwrite Bridge and uploads the verified GitHub Release `Unibo.apk` to Azure `app-media/releases/Unibo-latest.apk` |
| `AZURE_STORAGE_ACCOUNT_NAME` | `sync-appwrite-azure-vars.yml` | Azure Storage account identifier (`profilesunibo`) |
| `AZURE_STORAGE_ACCOUNT_KEY` | `sync-appwrite-azure-vars.yml` | Azure Storage account key (server-side only) |
| `AZURE_STORAGE_CONTAINER` | `sync-appwrite-azure-vars.yml` | Profile picture container (`profile-pictures`) |
| `APPWRITE_API_KEY` | `sync-appwrite-azure-vars.yml` | Authenticates GitHub Actions with Appwrite Frankfurt project |

### Azure Blob Storage CORS Configuration
Enable Blob Service CORS on account `profilesunibo` so client `CacheStorage` warming and `<img>` loads succeed from web and Android WebView origins:
- **Allowed Origins:** `*` (or `https://unibo.social`, `https://localhost`, `capacitor://localhost`)
- **Allowed Methods:** `GET, HEAD, OPTIONS`
- **Allowed Headers / Exposed Headers:** `*`
- **Max Age:** `86400`
- **Container Access Level:** Private (`AllowBlobPublicAccess = false`); access is granted strictly via server-generated 5-year read-only Blob SAS URLs (`sp=r`, `spr=https`).

---

## Local Development & Builds

### Prerequisites
- Node.js `>= 20` (CI uses Node 22)
- Java 21 (Temurin) & Android SDK 35 (only for local Android APK builds)
- Firebase CLI (`npm i -g firebase-tools`) for manual Firebase deploys

### Run Locally
```bash
npm install
npm run dev
# Opens local dev server at http://localhost:5173
```

### Build Production Web Bundle (`dist/`) & Run Automated Tests
```bash
npm run build:web
npm test
```
`scripts/prepare-web.mjs` copies strictly allowlisted production files (`index.html`, `verify.html`, `landlord.html`, `sw.js`, `manifest.json`, `js/`, `css/`, `assets/tour360/`, `NWUCAMP.geojson`, icons, and the 4 runtime JSON datasets in `data/`) into `dist/`. `npm test` validates syntax, bundle/PII hygiene, Appwrite Bridge security tests, Firestore rules tests, and client XSS/regression checks.

### Build Android APK
```bash
# Place google-services.json in android/app/google-services.json first (never commit it)
npm run apk:debug
# Release builds in CI require ANDROID_KEYSTORE_* secrets and output signed Unibo.apk -> GitHub Release `latest` -> Azure Blob Storage (`app-media/releases/Unibo-latest.apk`) for 1-click download via `/download/apk`.
```

### Deployments (CI/CD on `main`)
Pushing to `main` automatically runs:
1. **`Build Android APK`** (`.github/workflows/android-apk.yml`) — Syncs Capacitor assets and builds `unino-debug-apk`.
2. **`Deploy Firebase Hosting`** (`.github/workflows/deploy-firebase-hosting.yml`) — Builds `dist/` and deploys Hosting + `firestore.rules` to `unino-b215f`.
3. **`pages-build-deployment`** — Publishes the repository root to custom domain `https://unibo.social`.
4. **`Deploy Firebase Functions`** (`.github/workflows/deploy-firebase-functions.yml`) — Deploys `functions/` when modified.

### Appwrite Bridge Health Check
Verify the live bridge endpoint (`GET /`):
```bash
curl -s https://69dd474c000ed9db9d03.fra.appwrite.run/
```
Expected fields: `"ok": true`, `"azureProfilePicturesReady": true`, `"azureContainer": "profile-pictures"`.

---

## Security & Privacy Highlights

- **Student Email Verification:** Sign-ups require valid `@mynwu.ac.za` student emails verified via Firebase Auth before unlocking full posting/chat privileges (with controlled preview mode).
- **Strict Ownership on Profile Picture Operations:** Every upload/delete to `/profile-picture` or `/delete-profile-picture` verifies the caller's Firebase ID token server-side and restricts blob deletion strictly to `${auth.uid}/*` paths (preventing path traversal and cross-user deletion).
- **Zero Client Storage Secrets:** Azure Storage keys and Appwrite API keys never touch client code or browser storage.
- **Hardened Firestore Rules (`firestore.rules`):** Admin-only writes on `stats/campus360_config`, `stats/campus_announcement`, and `timetables/{id}`; participant-scoped read/write rules on DMs and notifications.
- See [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

---

## Troubleshooting

- **Stale PWA cache after a deploy:** Close and reopen the installed PWA once (or hard-refresh in the browser) so the bumped `SW_SHELL_CACHE` activates.
- **Push notifications missing sender profile photo:** Ensure you are running the latest APK and web bundle (`app.js?v=94+`) so `dispatchNotificationGateway` sends canonical HTTPS avatar URLs rather than local cached `blob:` URLs, and confirm the recipient device has registered its FCM token via `/push-sync`.
- **Timetable datasets regeneration:** Python helper scripts (`build_timetable.py`, `build_courses_dataset.py`, `scrape_all_timetable.py`) regenerate `data/nwu_timetable_weekly.json` and `data/nwu_courses_quick_suggest.json` from NWU CELCAT captures. See [TIMETABLE_INTEGRATION.md](TIMETABLE_INTEGRATION.md) for details.
