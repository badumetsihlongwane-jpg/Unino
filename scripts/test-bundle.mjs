import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const rootDir = process.cwd();
const distDir = join(rootDir, 'dist');

if (!existsSync(distDir)) {
  console.error('FAIL: dist/ directory does not exist. Run `npm run build:web` first.');
  process.exit(1);
}

function walk(dir, out = []) {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) walk(full, out);
    else out.push({ path: relative(distDir, full).replace(/\\/g, '/'), size: st.size });
  }
  return out;
}

const files = walk(distDir);
const paths = new Set(files.map(f => f.path));
const failures = [];

// 1. Required production artifacts must exist
const required = [
  'index.html',
  'verify.html',
  'landlord.html',
  'manifest.json',
  'sw.js',
  'js/app.js',
  'js/firebase-config.js',
  'css/styles.css',
  'css/unibo-redesign.css',
  'NWUCAMP.geojson',
  'data/approved_residences.json',
  'data/nwu_timetable_weekly.json',
  'data/nwu_courses_quick_suggest.json',
  'data/campus360_default_config.json'
];
for (const req of required) {
  if (!paths.has(req)) failures.push(`Missing required production file in dist/: ${req}`);
}

// 2. Forbidden sensitive / internal / legacy files must NEVER be present in dist/
const forbiddenPatterns = [
  /backup/i,
  /\.csv$/i,
  /landlord_blast/i,
  /landlord_campaign/i,
  /whatsapp_chrome_profile/i,
  /landlord_sent_log/i,
  /google-services\.json$/i,
  /^worker\//i,
  /^unibo\.social\//i,
  /^design[1-3]\.html$/i,
  /^nwu-demo\.html$/i,
  /\.pdf$/i,
  /\.keystore$/i,
  /\.jks$/i,
  /\.env(\.|$)/i,
  /serviceAccount/i
];

for (const f of files) {
  for (const pat of forbiddenPatterns) {
    if (pat.test(f.path)) {
      failures.push(`Forbidden file found in dist/: ${f.path} (matched ${pat})`);
    }
  }
}

// 3. Ensure `data/` contains strictly the 4 allowlisted JSON files
const allowedDataFiles = new Set([
  'data/approved_residences.json',
  'data/campus360_default_config.json',
  'data/nwu_timetable_weekly.json',
  'data/nwu_courses_quick_suggest.json'
]);
for (const f of files) {
  if (f.path.startsWith('data/') && !allowedDataFiles.has(f.path)) {
    failures.push(`Unexpected file in dist/data/: ${f.path}`);
  }
}

// 4. Verify secret patterns do not appear in shipped HTML/JS
const secretPatterns = [
  /AccountKey=[A-Za-z0-9+/=]{20,}/,
  /-----BEGIN (?:RSA |EC )?PRIVATE KEY-----/,
  /APPWRITE_API_KEY\s*=\s*["']?[a-zA-Z0-9]{20,}/
];
for (const f of files) {
  if (!/\.(html|js|mjs|json|css)$/i.test(f.path)) continue;
  const content = readFileSync(join(distDir, f.path), 'utf8');
  for (const sp of secretPatterns) {
    if (sp.test(content)) {
      failures.push(`Potential secret leaked in dist/${f.path} (matched ${sp})`);
    }
  }
}

// 5. Verify total dist/ size budget (must stay well under 9 MB even before further minification)
const totalBytes = files.reduce((sum, f) => sum + f.size, 0);
if (totalBytes > 9.5 * 1024 * 1024) {
  failures.push(`dist/ bundle exceeds 9.5 MiB budget: ${(totalBytes / (1024 * 1024)).toFixed(2)} MiB`);
}

if (failures.length) {
  console.error('Bundle hygiene checks FAILED:');
  for (const msg of failures) console.error(`  - ${msg}`);
  process.exit(1);
}

console.log(`Bundle hygiene OK: ${files.length} files, ${(totalBytes / (1024 * 1024)).toFixed(2)} MiB total in dist/.`);
