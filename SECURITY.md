# Security Policy — Unibo (`Unino`)

## Security Architecture Summary

- **Authentication:** All student sessions are authenticated via Firebase Authentication (`@mynwu.ac.za` student email verification). Server-side bridge endpoints (`appwrite/bridge-function`) verify the caller's Firebase ID token (`Authorization: Bearer <idToken>`) strictly against the server-pinned `unino-b215f` Firebase project (never accepting client-supplied API key overrides) and enforce `@mynwu.ac.za` / verified-admin checks plus sliding-window rate limits.
- **Profile Picture & Media Storage (Azure Blob Storage):**
  - The `profile-pictures` and `app-media` containers use private access (`AllowBlobPublicAccess = false`).
  - Uploads are validated server-side for MIME type, binary magic bytes, and size limits, with explicit CORS origin allowlists.
  - Deletions and replacements enforce strict `${auth.uid}/` path ownership and reject path traversal (`..`, `\`).
  - Clients receive read-only HTTPS Blob SAS URLs (`sp=r`, `spr=https`); account keys and connection strings are never exposed to the browser or mobile bundle.
- **Landlord Residence Portal (`landlord.html`):** Preserves zero-login WhatsApp-link updates while routing photo uploads through the rate-limited, magic-byte-validated `/landlord/residence-photo` Azure route (with optional HMAC link token validation via `LANDLORD_LINK_SECRET`), blocking unauthenticated deletes, and enforcing schema validation in `firestore.rules`.
- **Firestore Access Control:** Rules in `firestore.rules` enforce verified-student and suspension checks, strict self-only membership/reaction/poll/RSVP mutations, immutable DM `participants`, owner checks on groups/events/posts, and admin-only writes on `stats/*`, `appConfig/*`, and `timetables/*`.
- **HTTP Security Headers:** Firebase Hosting (`firebase.json`) enforces `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: strict-origin-when-cross-origin`.

## Credential Hygiene

Never commit the following files or values to version control:
- `.env` or `.env.local` files
- `AZURE_STORAGE_CONNECTION_STRING` or `AZURE_STORAGE_ACCOUNT_KEY`
- `APPWRITE_API_KEY` or `FIREBASE_TOKEN`
- `android/app/google-services.json`, Android signing keystores (`*.jks`, `*.keystore`), or Firebase service account JSON files

If a secret is ever exposed, rotate it immediately in Azure Portal, Appwrite Console, Firebase Console, and GitHub Repository Secrets.

## Reporting a Vulnerability

If you discover a security issue in Unibo (`unibo.social` or the Android app), please do **not** open a public issue with exploit details. Instead, contact the repository maintainer directly via GitHub private security advisory or email with:
1. Affected component (Web PWA, Android APK, Firestore rules, Appwrite Bridge, or R2 Worker)
2. Steps to reproduce
3. Potential impact and suggested remediation
