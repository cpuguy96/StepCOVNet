/**
 * Copies the 3 offline starter tracks and credits.json from ../web/public/samples/
 * into mobile/public/samples/, and ../resources/icon.png into mobile/public/icon.png.
 * Both destinations are gitignored inside mobile/.gitignore.
 */
import fs from "node:fs";
import path from "node:path";

const mobileRoot = path.resolve(import.meta.dirname, "..");
const repoRoot = path.resolve(mobileRoot, "..");
const srcSamplesDir = path.join(repoRoot, "web", "public", "samples");
const dstSamplesDir = path.join(mobileRoot, "public", "samples");
const srcIcon = path.join(repoRoot, "resources", "icon.png");
const dstIcon = path.join(mobileRoot, "public", "icon.png");

const STARTER_IDS = [
  "aerobics-synthwave",
  "cyberpunk-moonlight",
  "fight-for-future",
];

const TRACK_SUFFIXES = [".mp3", ".sm", "-banner.png", "-bg.png"];
const OPTIONAL_TRACK_SUFFIXES = ["-jacket.png"];

function copyIfDifferent(src, dst) {
  if (!fs.existsSync(src)) {
    throw new Error(`Missing required source asset: ${src}`);
  }
  const srcBuf = fs.readFileSync(src);
  if (fs.existsSync(dst)) {
    const dstBuf = fs.readFileSync(dst);
    if (srcBuf.equals(dstBuf)) return false;
  }
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.writeFileSync(dst, srcBuf);
  return true;
}

fs.mkdirSync(dstSamplesDir, { recursive: true });

let copied = 0;
let jackets = 0;
if (copyIfDifferent(path.join(srcSamplesDir, "credits.json"), path.join(dstSamplesDir, "credits.json"))) {
  copied++;
}

for (const id of STARTER_IDS) {
  for (const suffix of TRACK_SUFFIXES) {
    const fileName = `${id}${suffix}`;
    if (copyIfDifferent(path.join(srcSamplesDir, fileName), path.join(dstSamplesDir, fileName))) {
      copied++;
    }
  }
  for (const suffix of OPTIONAL_TRACK_SUFFIXES) {
    const fileName = `${id}${suffix}`;
    const srcFile = path.join(srcSamplesDir, fileName);
    if (fs.existsSync(srcFile)) {
      jackets++;
      if (copyIfDifferent(srcFile, path.join(dstSamplesDir, fileName))) {
        copied++;
      }
    }
  }
}

if (copyIfDifferent(srcIcon, dstIcon)) {
  copied++;
}

console.log(
  `[sync-mobile-assets] Synced ${STARTER_IDS.length} starter tracks + ${jackets} jackets + credits.json + icon.png (${copied} updated).`,
);
