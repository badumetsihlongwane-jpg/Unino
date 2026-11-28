# Security Policy — Unibo (`Unino`)

## Security Architecture Summary

- **Authentication:** All user sessions are authenticated via Firebase Authentication (`@mynwu.ac.za` student email verification). Server-side bridge endpoints (`appwrite/bridge-function`) verify the caller's Firebase ID token (`Authorization: Bearer <idToken>`) via Firebase Identity Toolkit before performing privileged actions.
- **Profile Picture Storage (Azure Blob Storage):**
  - The `profile-pictures` container uses private access (`AllowBlobPublicAccess = false`).
  - Uploads are validated server-side for MIME type, JPEG/PNG/WebP magic bytes, and a 2 MB size cap.
  - Deletions and replacements enforce strict `${auth.uid}/` path ownership and reject path traversal (`..`, `\`).
  - Clients receive short-scope read-only HTTPS Blob SAS URLs (`sp=r`, `spr=https`); account keys and connection strings are never exposed to the browser or mobile bundle.
- **Firestore Access Control:** Rules in `firestore.rules` enforce user ownership on profiles, notifications, and conversations, and restrict `stats/campus360_config`, `stats/campus_announcement`, and `timetables/*` writes to verified administrators.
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
