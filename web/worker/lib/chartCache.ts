import { MAX_AUDIO_BYTES } from "./rateLimit";

export const CHART_CACHE_TTL_SEC = 30 * 24 * 60 * 60; // 30 days
export const CACHED_JOB_TTL_SEC = 600; // 10 minutes
export const JOB_META_TTL_SEC = 1800; // 30 minutes
export const PRESET_META_TTL_SEC = 90 * 24 * 60 * 60; // 90 days
export const MAX_CACHED_SM_BYTES = 1_500_000;
/**
 * Cap in-memory audio hashing at 12 MB so Cloudflare Workers (128 MB isolate
 * limit) never OOM under concurrent uploads; files > 12 MB stream directly to
 * Modal without buffering.
 */
export const MAX_CACHEABLE_AUDIO_BYTES = 12 * 1024 * 1024;
export const CACHED_JOB_PREFIX = "cache_";

const CHART_KEY_PREFIX = "chart:v1:";
const AUDIUS_CHART_KEY_PREFIX = "audius:v1:";
const CACHED_JOB_TITLE_PREFIX = "cjobt:v1:";
const JOB_META_KEY_PREFIX = "jmeta:v1:";
const LATEST_PRESET_KEY = "meta:preset_version";
const SAFE_SHA256_RE = /^[0-9a-f]{64}$/;
export const SAFE_AUDIUS_TRACK_ID_RE = /^[A-Za-z0-9]{1,32}$/;
// 60 raw bytes (32B sha256 + 4B exp + 8B nonce + 16B HMAC-SHA256) -> 80 base64url chars
const STATELESS_TOKEN_B64_RE = /^[\w-]{80}$/;
const TOKEN_PAYLOAD_BYTES = 44;
const TOKEN_RAW_BYTES = 60;
const TOKEN_MAC_BYTES = 16;

const STRIP_HEADER_TAGS = new Set([
  "TITLE",
  "SUBTITLE",
  "ARTIST",
  "TITLETRANSLIT",
  "SUBTITLETRANSLIT",
  "ARTISTTRANSLIT",
  "BANNER",
  "BACKGROUND",
  "JACKET",
  "CDTITLE",
  "MUSIC",
]);

export interface ChartCacheEnv {
  CHART_CACHE_KV?: KVNamespace;
  CHART_CACHE_PRESET_VERSION?: string;
  MODAL_API_SECRET?: string;
}

export interface CachedChartEntry {
  sm_text: string;
  bpm: number;
  duration_sec: number;
  preset_version: string;
  cached_at: number;
}

export interface PendingJobMetaRecord {
  sha256?: string;
  audius_track_id?: string;
}

export type AudioHashReadResult =
  | {
      kind: "buffered";
      bytes: Uint8Array<ArrayBuffer>;
      sha256: string;
    }
  | {
      kind: "stream_passthrough";
      stream: ReadableStream<Uint8Array>;
    };

export async function runBackgroundOrAwait(
  ctx: ExecutionContext | undefined,
  task: Promise<unknown>,
  eventName: string,
): Promise<void> {
  const safe = task.catch((err) => {
    console.warn(
      JSON.stringify({
        event: eventName,
        message: err instanceof Error ? err.message : String(err),
      }),
    );
  });
  if (ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(safe);
    return;
  }
  await safe;
}

export function decodeRequestedTitle(
  songTitleHeader: string | null,
  filenameHeader: string | null,
): string {
  const tryDecode = (raw: string | null): string => {
    if (!raw) return "";
    try {
      return decodeURIComponent(raw).trim();
    } catch {
      return raw.trim();
    }
  };
  const explicit = tryDecode(songTitleHeader);
  if (explicit) return sanitizeSmTagValue(explicit);

  const rawFile = tryDecode(filenameHeader).replace(/\\/g, "/");
  const base = rawFile.split("/").pop() ?? "";
  const stem = base.replace(/\.[^.]+$/, "").trim();
  return sanitizeSmTagValue(stem || "Untitled Song");
}

export function sanitizeSmTagValue(raw: string): string {
  const cleaned = raw
    .replace(/[\r\n;\\]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 120);
  return cleaned || "Untitled Song";
}

/**
 * Strip uploader-identifying metadata tags from `.sm` header sections before
 * caching so zero filenames, titles, artists, or art paths leak across users.
 * Handles leading UTF-8 BOMs and backslash-escaped semicolons (`\;`).
 */
export function sanitizeSmForCache(smText: string): string {
  const withoutBom = smText.replace(/^\uFEFF/, "");
  const notesIdx = withoutBom.search(/^#NOTES\s*:/im);
  const header = notesIdx >= 0 ? withoutBom.slice(0, notesIdx) : withoutBom;
  const body = notesIdx >= 0 ? withoutBom.slice(notesIdx) : "";

  const sanitizedHeader = header.replace(
    /^#(\w+):(?:\\.|[^;\\])*;/gm,
    (fullMatch, rawTag: string) => {
      const upper = rawTag.toUpperCase();
      if (!STRIP_HEADER_TAGS.has(upper)) {
        return fullMatch;
      }
      return `#${upper}:;`;
    },
  );
  return sanitizedHeader + body;
}

/**
 * Inject the requesting user's sanitized song title into a cached `.sm` chart.
 * Uses a replacer function so `$'`, `$&`, and `` $` `` in song titles never expand.
 */
export function personalizeCachedSm(
  cachedSm: string,
  requestedTitle: string,
): string {
  const safeTitle = sanitizeSmTagValue(requestedTitle);
  const withoutBom = cachedSm.replace(/^\uFEFF/, "");
  const notesIdx = withoutBom.search(/^#NOTES\s*:/im);
  const header = notesIdx >= 0 ? withoutBom.slice(0, notesIdx) : withoutBom;
  const body = notesIdx >= 0 ? withoutBom.slice(notesIdx) : "";

  if (/^#TITLE:(?:\\.|[^;\\])*;/im.test(header)) {
    const updatedHeader = header.replace(
      /^#TITLE:(?:\\.|[^;\\])*;/im,
      () => `#TITLE:${safeTitle};`,
    );
    return updatedHeader + body;
  }
  return `#TITLE:${safeTitle};\n${withoutBom}`;
}

export function isCachedJobId(jobId: string): boolean {
  if (!jobId.startsWith(CACHED_JOB_PREFIX)) return false;
  return STATELESS_TOKEN_B64_RE.test(jobId.slice(CACHED_JOB_PREFIX.length));
}

function bytesToHex(bytes: Uint8Array): string {
  let hex = "";
  for (let i = 0; i < bytes.byteLength; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function hexToBytes(hex: string): Uint8Array<ArrayBuffer> {
  const buf = new ArrayBuffer(hex.length / 2);
  const out = new Uint8Array(buf);
  for (let i = 0; i < out.byteLength; i++) {
    out[i] = Number.parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToBytes(b64url: string): Uint8Array<ArrayBuffer> | null {
  try {
    const padded = b64url
      .replace(/-/g, "+")
      .replace(/_/g, "/")
      .padEnd(Math.ceil(b64url.length / 4) * 4, "=");
    const binary = atob(padded);
    const buf = new ArrayBuffer(binary.length);
    const out = new Uint8Array(buf);
    for (let i = 0; i < binary.length; i++) {
      out[i] = binary.charCodeAt(i);
    }
    return out;
  } catch {
    return null;
  }
}

async function computeTokenMac(
  secret: string,
  payloadBytes: Uint8Array<ArrayBuffer>,
): Promise<Uint8Array<ArrayBuffer>> {
  const encoder = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    encoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const domain = encoder.encode("stepcovnet:cjob:v1:");
  const msg = new Uint8Array(new ArrayBuffer(domain.byteLength + payloadBytes.byteLength));
  msg.set(domain, 0);
  msg.set(payloadBytes, domain.byteLength);
  const fullSig = new Uint8Array(await crypto.subtle.sign("HMAC", key, msg));
  const mac = new Uint8Array(new ArrayBuffer(TOKEN_MAC_BYTES));
  mac.set(fullSig.subarray(0, TOKEN_MAC_BYTES));
  return mac;
}

function constantTimeBytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  let diff = 0;
  for (let i = 0; i < a.byteLength; i++) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

/**
 * Read audio bytes for SHA-256 cache lookup up to `maxCacheBytes` (default 12 MB)
 * while respecting Cloudflare Workers' 128 MB isolate RAM limit:
 * - If `declaredContentLength > maxCacheBytes`, returns the stream untouched
 *   immediately (zero buffering).
 * - If `declaredContentLength` is known and `<= maxCacheBytes`, pre-allocates a
 *   single contiguous `Uint8Array` (1x RAM peak, zero copy).
 * - If chunked stream exceeds `maxCacheBytes`, switches transparently to a
 *   passthrough stream carrying already-read chunks + the remainder (still
 *   bounded at `maxAudioBytes = 25 MB` by the caller).
 */
export async function readAudioForCacheLookup(
  body: ReadableStream<Uint8Array>,
  declaredContentLength: number | null,
  maxCacheBytes = MAX_CACHEABLE_AUDIO_BYTES,
  maxAudioBytes = MAX_AUDIO_BYTES,
): Promise<AudioHashReadResult> {
  if (
    declaredContentLength !== null &&
    Number.isFinite(declaredContentLength) &&
    declaredContentLength > maxCacheBytes
  ) {
    return { kind: "stream_passthrough", stream: body };
  }

  const reader = body.getReader();
  const hasKnownLen =
    declaredContentLength !== null &&
    Number.isFinite(declaredContentLength) &&
    declaredContentLength > 0 &&
    declaredContentLength <= maxCacheBytes;

  let singleBuf: Uint8Array<ArrayBuffer> | null = hasKnownLen
    ? new Uint8Array(new ArrayBuffer(declaredContentLength))
    : null;
  let singleOffset = 0;
  const chunks: Uint8Array[] = [];
  let total = 0;

  while (true) {
    let step: ReadableStreamReadResult<Uint8Array>;
    try {
      step = await reader.read();
    } catch (err) {
      reader.releaseLock();
      throw err;
    }
    const { done, value } = step;
    if (done) {
      reader.releaseLock();
      break;
    }
    if (!value || value.byteLength === 0) continue;

    if (total + value.byteLength > maxAudioBytes) {
      try {
        await reader.cancel();
      } catch {
        // Ignore cancel error on hard cap breach
      }
      reader.releaseLock();
      throw new Error("PAYLOAD_TOO_LARGE");
    }

    if (total + value.byteLength > maxCacheBytes) {
      // Spill over cleanly into a passthrough stream without allocating > 12 MB
      const prefixChunks: Uint8Array[] = [];
      if (singleBuf && singleOffset > 0) {
        prefixChunks.push(singleBuf.subarray(0, singleOffset));
      } else if (chunks.length > 0) {
        prefixChunks.push(...chunks);
      }
      prefixChunks.push(value);
      let prefixIdx = 0;
      const passthrough = new ReadableStream<Uint8Array>({
        async pull(controller) {
          if (prefixIdx < prefixChunks.length) {
            controller.enqueue(prefixChunks[prefixIdx++]);
            return;
          }
          while (true) {
            let next: ReadableStreamReadResult<Uint8Array>;
            try {
              next = await reader.read();
            } catch (err) {
              reader.releaseLock();
              throw err;
            }
            if (next.done) {
              reader.releaseLock();
              controller.close();
              return;
            }
            if (next.value && next.value.byteLength > 0) {
              controller.enqueue(next.value);
              return;
            }
          }
        },
        async cancel(reason) {
          try {
            await reader.cancel(reason);
          } finally {
            reader.releaseLock();
          }
        },
      });
      return { kind: "stream_passthrough", stream: passthrough };
    }

    if (singleBuf) {
      if (singleOffset + value.byteLength <= singleBuf.byteLength) {
        singleBuf.set(value, singleOffset);
        singleOffset += value.byteLength;
      } else {
        // Actual body exceeded declared Content-Length (still <= maxCacheBytes):
        // move prefix to chunk list and release singleBuf.
        if (singleOffset > 0) {
          chunks.push(singleBuf.slice(0, singleOffset));
        }
        singleBuf = null;
        chunks.push(value);
      }
    } else {
      chunks.push(value);
    }
    total += value.byteLength;
  }

  let finalBytes: Uint8Array<ArrayBuffer>;
  if (singleBuf) {
    finalBytes =
      singleOffset === singleBuf.byteLength
        ? singleBuf
        : singleBuf.slice(0, singleOffset);
  } else {
    finalBytes = new Uint8Array(new ArrayBuffer(total));
    let offset = 0;
    for (const chunk of chunks) {
      finalBytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  }

  const digest = await crypto.subtle.digest("SHA-256", finalBytes);
  return {
    kind: "buffered",
    bytes: finalBytes,
    sha256: bytesToHex(new Uint8Array(digest)),
  };
}

function extractDatePrefix(version: string): string {
  const match = version.trim().match(/^(\d{4}\.\d{2}\.\d{2})/);
  return match ? match[1] : "";
}

/**
 * Compare two preset versions chronologically when dated (`YYYY.MM.DD...`).
 * Returns `> 0` if `candidate` is strictly newer than `current`, `< 0` if older,
 * or `0` if equal or same-date/undated.
 */
export function comparePresetVersions(
  candidate: string,
  current: string,
): number {
  const a = candidate.trim();
  const b = current.trim();
  if (a === b) return 0;
  if (!a) return -1;
  if (!b) return 1;
  const aDate = extractDatePrefix(a);
  const bDate = extractDatePrefix(b);
  if (aDate && bDate && aDate !== bDate) {
    return aDate > bDate ? 1 : -1;
  }
  return 0;
}

/**
 * Choose the active expected preset version across Wrangler config and the
 * newest version observed from Modal's live GitHub Release overlay.
 */
export function resolveActivePresetVersion(
  configuredVersion: string | undefined,
  observedVersion: string | null,
): string {
  const cfg = (configuredVersion ?? "").trim();
  const obs = (observedVersion ?? "").trim();
  if (!cfg) return obs;
  if (!obs) return cfg;
  if (cfg === obs) return cfg;

  const cmp = comparePresetVersions(obs, cfg);
  if (cmp < 0) return cfg;
  // Observed is newer or same-date hotfix from live Modal
  return obs;
}

function parseValidCachedChartEntry(
  rawEntry: string | null,
  activeVersion: string,
): CachedChartEntry | null {
  if (!rawEntry) return null;
  try {
    const parsed = JSON.parse(rawEntry) as Partial<CachedChartEntry>;
    if (
      typeof parsed.sm_text !== "string" ||
      !parsed.sm_text.trim() ||
      typeof parsed.bpm !== "number" ||
      !Number.isFinite(parsed.bpm) ||
      typeof parsed.duration_sec !== "number" ||
      !Number.isFinite(parsed.duration_sec) ||
      typeof parsed.preset_version !== "string"
    ) {
      return null;
    }
    const entryVersion = parsed.preset_version.trim();
    if (activeVersion && entryVersion !== activeVersion) {
      return null;
    }
    return {
      sm_text: parsed.sm_text,
      bpm: parsed.bpm,
      duration_sec: parsed.duration_sec,
      preset_version: entryVersion,
      cached_at:
        typeof parsed.cached_at === "number" ? parsed.cached_at : Date.now(),
    };
  } catch {
    return null;
  }
}

export async function lookupCachedChart(
  env: ChartCacheEnv,
  sha256: string,
): Promise<CachedChartEntry | null> {
  const kv = env.CHART_CACHE_KV;
  if (!kv || !SAFE_SHA256_RE.test(sha256)) return null;

  try {
    const [rawEntry, observedPreset] = await Promise.all([
      kv.get(`${CHART_KEY_PREFIX}${sha256}`),
      kv.get(LATEST_PRESET_KEY),
    ]);
    const activeVersion = resolveActivePresetVersion(
      env.CHART_CACHE_PRESET_VERSION,
      observedPreset,
    );
    return parseValidCachedChartEntry(rawEntry, activeVersion);
  } catch {
    return null;
  }
}

export async function lookupCachedAudiusChart(
  env: ChartCacheEnv,
  trackId: string,
): Promise<CachedChartEntry | null> {
  const kv = env.CHART_CACHE_KV;
  if (!kv || !SAFE_AUDIUS_TRACK_ID_RE.test(trackId)) return null;

  try {
    const [rawEntry, observedPreset] = await Promise.all([
      kv.get(`${AUDIUS_CHART_KEY_PREFIX}${trackId}`),
      kv.get(LATEST_PRESET_KEY),
    ]);
    const activeVersion = resolveActivePresetVersion(
      env.CHART_CACHE_PRESET_VERSION,
      observedPreset,
    );
    return parseValidCachedChartEntry(rawEntry, activeVersion);
  } catch {
    return null;
  }
}

export async function lookupCachedAudiusTrackIds(
  env: ChartCacheEnv,
  trackIds: ReadonlyArray<string>,
): Promise<Set<string>> {
  const hits = new Set<string>();
  const kv = env.CHART_CACHE_KV;
  if (!kv || trackIds.length === 0) return hits;

  const uniqueIds = Array.from(
    new Set(trackIds.filter((id) => SAFE_AUDIUS_TRACK_ID_RE.test(id))),
  ).slice(0, 20);
  if (uniqueIds.length === 0) return hits;

  try {
    const [observedPreset, ...rawEntries] = await Promise.all([
      kv.get(LATEST_PRESET_KEY),
      ...uniqueIds.map((id) => kv.get(`${AUDIUS_CHART_KEY_PREFIX}${id}`)),
    ]);
    const activeVersion = resolveActivePresetVersion(
      env.CHART_CACHE_PRESET_VERSION,
      observedPreset,
    );
    for (let i = 0; i < uniqueIds.length; i++) {
      if (parseValidCachedChartEntry(rawEntries[i] ?? null, activeVersion)) {
        hits.add(uniqueIds[i]);
      }
    }
  } catch {
    // Best-effort badge lookup; degrade cleanly to uncached
  }
  return hits;
}

export async function putCachedAudiusChart(
  env: ChartCacheEnv,
  trackId: string,
  entry: CachedChartEntry,
): Promise<void> {
  const kv = env.CHART_CACHE_KV;
  if (!kv || !SAFE_AUDIUS_TRACK_ID_RE.test(trackId)) return;
  const sanitized: CachedChartEntry = {
    ...entry,
    sm_text: sanitizeSmForCache(entry.sm_text),
  };
  await kv.put(
    `${AUDIUS_CHART_KEY_PREFIX}${trackId}`,
    JSON.stringify(sanitized),
    { expirationTtl: CHART_CACHE_TTL_SEC },
  );
}

/**
 * Issue a stateless HMAC-SHA256-signed synthetic `cache_<70-char-b64url>` job ID
 * containing `(sha256, exp, mac)` so immediate `GET` polls never 404 across PoPs
 * due to KV write-then-read eventual consistency. Also stores the requested title
 * best-effort in KV (falling back gracefully if not yet globally replicated).
 */
export async function createCachedJobToken(
  env: ChartCacheEnv,
  sha256: string,
  requestedTitle: string,
  ctx?: ExecutionContext,
  nowMs = Date.now(),
): Promise<string | null> {
  const secret = env.MODAL_API_SECRET?.trim() || "";
  if (!env.CHART_CACHE_KV || !secret || !SAFE_SHA256_RE.test(sha256)) {
    return null;
  }

  const payload = new Uint8Array(new ArrayBuffer(TOKEN_PAYLOAD_BYTES));
  payload.set(hexToBytes(sha256), 0);
  const expSec = Math.floor(nowMs / 1000) + CACHED_JOB_TTL_SEC;
  new DataView(payload.buffer).setUint32(32, expSec >>> 0, false);
  // 8-byte per-request nonce ensures unique tokens & title keys even for same-second uploads
  const nonce = new Uint8Array(new ArrayBuffer(8));
  crypto.getRandomValues(nonce);
  payload.set(nonce, 36);

  const mac = await computeTokenMac(secret, payload);
  const full = new Uint8Array(new ArrayBuffer(TOKEN_RAW_BYTES));
  full.set(payload, 0);
  full.set(mac, TOKEN_PAYLOAD_BYTES);

  const token = bytesToBase64Url(full);
  const safeTitle = sanitizeSmTagValue(requestedTitle);
  const macHex = bytesToHex(mac);
  await runBackgroundOrAwait(
    ctx,
    env.CHART_CACHE_KV.put(`${CACHED_JOB_TITLE_PREFIX}${macHex}`, safeTitle, {
      expirationTtl: CACHED_JOB_TTL_SEC,
    }),
    "chart_cache_title_write_error",
  );
  return `${CACHED_JOB_PREFIX}${token}`;
}

export async function resolveCachedJobPoll(
  env: ChartCacheEnv,
  jobId: string,
  nowMs = Date.now(),
): Promise<Record<string, unknown> | null> {
  const kv = env.CHART_CACHE_KV;
  const secret = env.MODAL_API_SECRET?.trim() || "";
  if (!kv || !secret || !isCachedJobId(jobId)) return null;

  const decoded = base64UrlToBytes(jobId.slice(CACHED_JOB_PREFIX.length));
  if (!decoded || decoded.byteLength !== TOKEN_RAW_BYTES) return null;

  const payload = new Uint8Array(new ArrayBuffer(TOKEN_PAYLOAD_BYTES));
  payload.set(decoded.subarray(0, TOKEN_PAYLOAD_BYTES));
  const providedMac = decoded.subarray(TOKEN_PAYLOAD_BYTES, TOKEN_RAW_BYTES);

  const expSec = new DataView(payload.buffer).getUint32(32, false);
  if (expSec < Math.floor(nowMs / 1000)) {
    return null;
  }

  const expectedMac = await computeTokenMac(secret, payload);
  if (!constantTimeBytesEqual(providedMac, expectedMac)) {
    return null;
  }

  const sha256 = bytesToHex(payload.subarray(0, 32));
  const macHex = bytesToHex(expectedMac);
  const [rawChart, storedTitle] = await Promise.all([
    kv.get(`${CHART_KEY_PREFIX}${sha256}`),
    kv.get(`${CACHED_JOB_TITLE_PREFIX}${macHex}`),
  ]);
  if (!rawChart) return null;

  let chart: Partial<CachedChartEntry>;
  try {
    chart = JSON.parse(rawChart) as Partial<CachedChartEntry>;
  } catch {
    return null;
  }
  if (
    typeof chart.sm_text !== "string" ||
    !chart.sm_text.trim() ||
    typeof chart.bpm !== "number"
  ) {
    return null;
  }

  const hasStoredTitle = Boolean(storedTitle && storedTitle.trim());
  const smTitle = hasStoredTitle
    ? sanitizeSmTagValue(storedTitle!)
    : "Untitled Song";
  return {
    status: "completed",
    sm_text: personalizeCachedSm(chart.sm_text, smTitle),
    // Empty string lets Web/Desktop clients fall back to their local track title
    // cleanly if best-effort title KV hasn't replicated across PoPs yet.
    title: hasStoredTitle ? smTitle : "",
    bpm: chart.bpm,
    duration_sec:
      typeof chart.duration_sec === "number" ? chart.duration_sec : 0,
    preset_version:
      typeof chart.preset_version === "string" ? chart.preset_version : "",
    banner_b64: null,
    background_b64: null,
    jacket_b64: null,
    jacket_filename: null,
    cached: true,
  };
}

export async function recordPendingJobMeta(
  env: ChartCacheEnv,
  modalJobId: string,
  meta: PendingJobMetaRecord,
): Promise<void> {
  const kv = env.CHART_CACHE_KV;
  if (!kv || !modalJobId) return;
  const record: PendingJobMetaRecord = {};
  if (typeof meta.sha256 === "string" && SAFE_SHA256_RE.test(meta.sha256)) {
    record.sha256 = meta.sha256;
  }
  if (
    typeof meta.audius_track_id === "string" &&
    SAFE_AUDIUS_TRACK_ID_RE.test(meta.audius_track_id)
  ) {
    record.audius_track_id = meta.audius_track_id;
  }
  if (!record.sha256 && !record.audius_track_id) return;
  await kv.put(`${JOB_META_KEY_PREFIX}${modalJobId}`, JSON.stringify(record), {
    expirationTtl: JOB_META_TTL_SEC,
  });
}

export async function recordPendingJobHash(
  env: ChartCacheEnv,
  modalJobId: string,
  sha256: string,
): Promise<void> {
  await recordPendingJobMeta(env, modalJobId, { sha256 });
}

export async function cacheCompletedJobResult(
  env: ChartCacheEnv,
  modalJobId: string,
  payloadText: string,
): Promise<void> {
  const kv = env.CHART_CACHE_KV;
  if (!kv || !modalJobId) return;

  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(payloadText) as Record<string, unknown>;
  } catch {
    return;
  }
  if (parsed.status !== "completed") return;

  const rawSm = parsed.sm_text;
  const bpm = parsed.bpm;
  const durationSec = parsed.duration_sec;
  const presetVersion =
    typeof parsed.preset_version === "string"
      ? parsed.preset_version.trim()
      : "";
  if (
    typeof rawSm !== "string" ||
    !rawSm.trim() ||
    rawSm.length > MAX_CACHED_SM_BYTES ||
    typeof bpm !== "number" ||
    !Number.isFinite(bpm) ||
    bpm <= 0
  ) {
    return;
  }

  const metaKey = `${JOB_META_KEY_PREFIX}${modalJobId}`;
  const [rawMeta, existingObserved] = await Promise.all([
    kv.get(metaKey),
    kv.get(LATEST_PRESET_KEY),
  ]);
  if (!rawMeta) return;

  let meta: Partial<PendingJobMetaRecord>;
  try {
    meta = JSON.parse(rawMeta) as Partial<PendingJobMetaRecord>;
  } catch {
    return;
  }
  const validSha256 =
    typeof meta.sha256 === "string" && SAFE_SHA256_RE.test(meta.sha256)
      ? meta.sha256
      : null;
  const validAudiusId =
    typeof meta.audius_track_id === "string" &&
    SAFE_AUDIUS_TRACK_ID_RE.test(meta.audius_track_id)
      ? meta.audius_track_id
      : null;
  if (!validSha256 && !validAudiusId) return;

  const effectiveVersion =
    presetVersion || (env.CHART_CACHE_PRESET_VERSION ?? "").trim();
  const activeVersion = resolveActivePresetVersion(
    env.CHART_CACHE_PRESET_VERSION,
    existingObserved,
  );
  // Monotonic guard: never let an older warm container finishing mid-rollout
  // downgrade LATEST_PRESET_KEY or overwrite fresh entries with stale charts.
  if (
    activeVersion &&
    effectiveVersion &&
    comparePresetVersions(effectiveVersion, activeVersion) < 0
  ) {
    if (typeof kv.delete === "function") {
      await kv.delete(metaKey);
    }
    return;
  }

  const sanitizedSm = sanitizeSmForCache(rawSm);
  const entry: CachedChartEntry = {
    sm_text: sanitizedSm,
    bpm,
    duration_sec:
      typeof durationSec === "number" && Number.isFinite(durationSec)
        ? durationSec
        : 0,
    preset_version: effectiveVersion,
    cached_at: Date.now(),
  };

  const serializedEntry = JSON.stringify(entry);
  const writes: Promise<unknown>[] = [];
  if (validSha256) {
    writes.push(
      kv.put(`${CHART_KEY_PREFIX}${validSha256}`, serializedEntry, {
        expirationTtl: CHART_CACHE_TTL_SEC,
      }),
    );
  }
  if (validAudiusId) {
    writes.push(
      kv.put(`${AUDIUS_CHART_KEY_PREFIX}${validAudiusId}`, serializedEntry, {
        expirationTtl: CHART_CACHE_TTL_SEC,
      }),
    );
  }
  if (typeof kv.delete === "function") {
    writes.push(kv.delete(metaKey));
  }
  if (
    effectiveVersion &&
    effectiveVersion !== (existingObserved ?? "").trim() &&
    comparePresetVersions(effectiveVersion, existingObserved ?? "") >= 0
  ) {
    writes.push(
      kv.put(LATEST_PRESET_KEY, effectiveVersion, {
        expirationTtl: PRESET_META_TTL_SEC,
      }),
    );
  }
  await Promise.all(writes);
}
