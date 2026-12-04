import { cpSync, existsSync, mkdirSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';

const rootDir = process.cwd();
const distDir = join(rootDir, 'dist');

// Strictly whitelisted directories needed for production web and Capacitor assets.
// NEVER copy `data/` or `worker/` recursively (prevents leaking backups, campaign CSVs, Chrome profiles, or worker source).
const includeDirs = ['css', 'js', 'assets/tour360'];

// Explicitly allowlisted production files (including only runtime-required datasets in `data/`).
const includeFiles = [
  'index.html',
  'verify.html',
  'landlord.html',
  'manifest.json',
  'sw.js',
  'robots.txt',
  'favicon.png',
  'new_logo.png',
  'unino-icon.png',
  'NWUCAMP.geojson',
  'CNAME',
  'data/approved_residences.json',
  'data/campus360_default_config.json',
  'data/nwu_timetable_weekly.json',
  'data/nwu_courses_quick_suggest.json'
];

rmSync(distDir, { recursive: true, force: true });
mkdirSync(distDir, { recursive: true });

for (const dir of includeDirs) {
  const sourcePath = join(rootDir, dir);
  if (!existsSync(sourcePath)) continue;
  cpSync(sourcePath, join(distDir, dir), { recursive: true });
}

for (const file of includeFiles) {
  const sourcePath = join(rootDir, file);
  if (!existsSync(sourcePath)) {
    throw new Error(`Required production file missing: ${file}`);
  }
  const targetPath = join(distDir, file);
  mkdirSync(dirname(targetPath), { recursive: true });
  cpSync(sourcePath, targetPath);
}

console.log(`Successfully prepared clean web bundle in ${distDir} (${includeDirs.length} dirs, ${includeFiles.length} allowlisted files)`);
